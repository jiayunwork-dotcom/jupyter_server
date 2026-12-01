"""Path-bound trust registry for the local file contents managers.

When ``FileContentsManager.path_bound_trust`` is enabled, notebook trust is
bound to **both** the API path and the exact bytes stored at that path at the
moment ``trust_notebook`` is called.  This differs from the historical
HMAC-based :class:`nbformat.sign.NotebookNotary` model, which trusts any
notebook whose signed bytes match a global signature database:

* A trust record is keyed by API path (``/``-separated, relative to the
  contents ``root_dir``) and stores a digest of the approved disk bytes.
* ``FileContentsManager.get`` marks every code cell trusted only when the
  bytes it actually read hash to the digest stored for that path.
* Saving a notebook or restoring a checkpoint revokes the record of the
  destination path, even when the new bytes are identical to the old ones.
* Creating a checkpoint and copying a file leave the source record untouched;
  a copied path has no record of its own.
* Renaming a file or directory moves the matching records to the new path;
  deleting a file or directory removes the matching records (including every
  record below a deleted directory).

The registry is persisted as a small JSON document inside ``root_dir`` (hidden
by the leading dot), so completed operations survive a server restart and
several server processes serving the same root share the same state.  All
read-modify-write sequences are serialized with an ``flock`` on a dedicated
lock file (plus an in-process lock), and the JSON document is replaced
atomically via a temporary file and ``os.replace``.  A process killed in the
middle of a mutation can therefore never leave a partially written registry,
and the byte digest check makes a stale record fail closed if the on-disk
bytes changed without a matching revocation.

The feature is only defined for regular, non-symlink ``.ipynb`` files inside
the Linux local ``root_dir``, the directories that contain them, and the
default file checkpoints (``.ipynb_checkpoints``).
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import stat
import tempfile
import threading
import typing as t

try:
    import fcntl
except ImportError:  # pragma: no cover - fcntl is unavailable on Windows
    fcntl = None  # type: ignore[assignment]


TRUST_STATE_FILENAME = ".jupyter-path-trust.json"
TRUST_LOCK_FILENAME = ".jupyter-path-trust.lock"
TRUST_STATE_VERSION = 1
TRUST_DIGEST_ALGORITHM = "sha256"

PATH_BOUND_TRUST_HELP = """
Bind explicit notebook trust to the API path and the exact disk bytes that
were present when ``trust_notebook`` was called (path-bound trust).

When False (the default), notebook trust uses the standard global HMAC
signature database and ``cell.metadata.trusted`` is derived from signature
checks.

When True, ``trust_notebook(path)`` approves the current bytes of the regular,
non-symlink ``.ipynb`` file at *path* and records their digest in a persistent
registry stored as a hidden JSON file in ``root_dir``.  ``get(path)`` marks
code cells trusted only when the bytes it actually reads match the record for
that path; global signatures and ``trusted`` flags in save payloads are
ignored.  Saving a notebook or restoring its default checkpoint revokes the
record even if the bytes are unchanged; creating a checkpoint and copying a
file preserve the source record while copies have no record; renaming moves
the records and deleting removes them (including nested records in deleted
directories).  The registry is safe for concurrent processes sharing the same
``root_dir`` and survives restarts.
"""


def normalize_api_path(path: str) -> str:
    """Return the canonical API path key used in the registry.

    API paths are ``/``-separated and never have leading/trailing slashes.
    """
    return path.strip("/")


def digest_bytes(data: bytes, algorithm: str = TRUST_DIGEST_ALGORITHM) -> str:
    """Return the hex digest of *data* using *algorithm*."""
    return hashlib.new(algorithm, data).hexdigest()


def is_regular_non_symlink(os_path: str) -> bool:
    """Return True if *os_path* is a regular file that is not a symlink.

    ``lstat``/``S_ISREG`` is used so that a symlink itself (even one pointing
    at a regular ``.ipynb``) is outside the path-bound trust scope.
    """
    try:
        st = os.lstat(os_path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode)


class PathTrustStore:
    """Persistent, cross-process-safe mapping of API paths to approved bytes.

    The mapping is ``{api_path: {"algorithm": str, "digest": str}}``.
    """

    def __init__(
        self,
        root_dir: str | os.PathLike[str],
        *,
        state_path: str | os.PathLike[str] | None = None,
        log: t.Any = None,
    ) -> None:
        self.root_dir = os.path.abspath(os.fspath(root_dir))
        self.state_path = (
            os.fspath(state_path)
            if state_path is not None
            else os.path.join(self.root_dir, TRUST_STATE_FILENAME)
        )
        # The lock file is never atomically replaced, so an flock held on its
        # inode remains meaningful for the whole critical section.
        self.lock_path = os.path.join(self.root_dir, TRUST_LOCK_FILENAME)
        self._thread_lock = threading.RLock()
        self.log = log

    # ------------------------------------------------------------------
    # Persistence primitives
    # ------------------------------------------------------------------

    def _log_debug(self, message: str, *args: t.Any) -> None:
        if self.log is not None:
            with contextlib.suppress(Exception):
                self.log.debug(message, *args)

    @contextlib.contextmanager
    def _locked(self) -> t.Iterator[None]:
        """Serialize registry mutations within this process and across processes."""
        with self._thread_lock:
            lock_fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o644)
            try:
                if fcntl is not None:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX)
                yield
            finally:
                if fcntl is not None:
                    with contextlib.suppress(OSError):
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                os.close(lock_fd)

    def _load_records(self) -> dict[str, dict[str, str]]:
        """Load the records mapping.

        A missing registry yields an empty mapping.  A corrupt or unsupported
        document also yields an empty mapping (fail closed: nothing is trusted)
        until the next mutation rewrites the document atomically.
        """
        try:
            with open(self.state_path, encoding="utf-8") as f:
                document = json.load(f)
        except FileNotFoundError:
            return {}
        except (OSError, json.JSONDecodeError) as exc:
            self._log_debug("Path-bound trust registry unreadable, treating as empty: %s", exc)
            return {}

        if not isinstance(document, dict):
            return {}
        if document.get("version") != TRUST_STATE_VERSION:
            return {}
        records = document.get("records")
        if not isinstance(records, dict):
            return {}
        result: dict[str, dict[str, str]] = {}
        for key, record in records.items():
            if not isinstance(key, str) or not isinstance(record, dict):
                continue
            digest = record.get("digest")
            algorithm = record.get("algorithm", TRUST_DIGEST_ALGORITHM)
            if isinstance(digest, str) and isinstance(algorithm, str):
                result[key] = {"algorithm": algorithm, "digest": digest}
        return result

    def _write_records(self, records: dict[str, dict[str, str]]) -> None:
        """Atomically persist *records* via a temp file in the same directory."""
        directory = os.path.dirname(self.state_path) or self.root_dir
        os.makedirs(directory, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".~path-trust-", suffix=".tmp", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(
                    {"version": TRUST_STATE_VERSION, "records": records},
                    f,
                    indent=2,
                    sort_keys=True,
                )
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.state_path)
            # Best-effort directory fsync so the rename is durable after crash.
            with contextlib.suppress(OSError):
                dir_fd = os.open(directory, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
            raise

    # ------------------------------------------------------------------
    # Public operations
    # ------------------------------------------------------------------

    def approve(self, path: str, bytes_content: bytes) -> None:
        """Record that the exact *bytes_content* at API *path* were trusted."""
        key = normalize_api_path(path)
        record = {
            "algorithm": TRUST_DIGEST_ALGORITHM,
            "digest": digest_bytes(bytes_content),
        }
        with self._locked():
            records = self._load_records()
            records[key] = record
            self._write_records(records)
        self._log_debug("Path-bound trust approved for %s (%s)", key, record["digest"][:12])

    def is_authorized(self, path: str, bytes_content: bytes) -> bool:
        """Return True iff *path* has an approval for exactly *bytes_content*.

        The digest is computed over the very bytes read for the notebook model,
        so a stale record after an external or manager-side modification fails
        closed even when the new bytes happen to be identical elsewhere.
        """
        key = normalize_api_path(path)
        record = self._load_records().get(key)
        if record is None:
            return False
        algorithm = record["algorithm"]
        try:
            actual = digest_bytes(bytes_content, algorithm)
        except (ValueError, TypeError):
            return False
        return hmac.compare_digest(actual, record["digest"])

    def revoke(self, path: str) -> None:
        """Remove the authorization at exactly *path* (no-op if absent)."""
        key = normalize_api_path(path)
        if not os.path.exists(self.state_path):
            return
        with self._locked():
            records = self._load_records()
            if key not in records:
                return
            del records[key]
            self._write_records(records)
        self._log_debug("Path-bound trust revoked for %s", key)

    def delete_tree(self, path: str) -> None:
        """Remove authorization for *path* and every API path below it.

        Used when a file or directory is deleted.  Deleting a file removes its
        single key; deleting a directory removes the directory key itself plus
        all ``"<path>/"``-prefixed keys (nested notebooks).
        """
        key = normalize_api_path(path)
        if not key or not os.path.exists(self.state_path):
            return
        prefix = key + "/"
        with self._locked():
            records = self._load_records()
            remaining = {
                record_key: record
                for record_key, record in records.items()
                if record_key != key and not record_key.startswith(prefix)
            }
            if len(remaining) == len(records):
                return
            self._write_records(remaining)
        self._log_debug("Path-bound trust records deleted under %s", key)

    def rename_tree(self, old_path: str, new_path: str) -> None:
        """Move authorization keys from *old_path* to *new_path*.

        A file rename moves the exact key; a directory rename moves the exact
        directory key (if any) and every ``"<old>/"``-prefixed key to the
        corresponding ``"<new>/"`` location.
        """
        old_key = normalize_api_path(old_path)
        new_key = normalize_api_path(new_path)
        if not old_key or old_key == new_key or not os.path.exists(self.state_path):
            return

        old_prefix = old_key + "/"
        new_prefix = new_key + "/"
        with self._locked():
            records = self._load_records()
            moved: dict[str, dict[str, str]] = {}
            for record_key in list(records):
                if record_key == old_key:
                    moved[new_key] = records.pop(record_key)
                elif record_key.startswith(old_prefix):
                    suffix = record_key[len(old_prefix) :]
                    moved[new_prefix + suffix] = records.pop(record_key)
            if not moved:
                return
            # The moved tree is the current on-disk state at the destination;
            # its records take precedence over any pre-existing destination key.
            records.update(moved)
            self._write_records(records)
        self._log_debug(
            "Path-bound trust records renamed %s -> %s (%d)", old_key, new_key, len(moved)
        )
