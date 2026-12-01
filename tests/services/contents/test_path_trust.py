"""Tests for the opt-in path-bound notebook trust (``path_bound_trust``).

These tests exercise both :class:`FileContentsManager` and
:class:`AsyncFileContentsManager`, mirroring the parametrization used by
``tests/services/contents/test_manager.py`` (including both atomic and direct
writing modes).  The multi-process test drives real worker processes against
the same ``root_dir`` to validate the file-locked, persistent registry.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
from jupyter_core.utils import ensure_async
from nbformat import writes
from nbformat.sign import NotebookNotary
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
from tornado.httpclient import HTTPClientError
from tornado.web import HTTPError
from traitlets.config import Config

import jupyter_server
from jupyter_server.services.contents.filemanager import (
    AsyncFileContentsManager,
    FileContentsManager,
)

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

MANAGER_PARAMS = [
    (FileContentsManager, True),
    (FileContentsManager, False),
    (AsyncFileContentsManager, True),
    (AsyncFileContentsManager, False),
]


@pytest.fixture(params=MANAGER_PARAMS, ids=lambda param: f"{param[0].__name__}-atomic={param[1]}")
def pt_cm(request, tmp_path):
    """A path-bound-trust enabled contents manager (sync or async)."""
    cls, use_atomic_writing = request.param
    cm = cls(
        root_dir=str(tmp_path),
        path_bound_trust=True,
        use_atomic_writing=use_atomic_writing,
    )
    # Deterministic, immediate removal for delete/rename tests.
    cm.delete_to_trash = False
    cm.always_delete_dir = True
    return cm


def write_notebook(root: Path, rel_path: str, cells=None) -> Path:
    """Write a notebook (with one code cell by default) under *root*."""
    os_path = root / rel_path
    os_path.parent.mkdir(parents=True, exist_ok=True)
    if cells is None:
        cells = [new_code_cell("print('path-trust')")]
    nb = new_notebook(cells=cells)
    os_path.write_text(writes(nb, version=4), encoding="utf-8")
    return os_path


def code_cell_flags(model: dict) -> list:
    """Return ``metadata.trusted`` for every code cell of a notebook model."""
    return [
        cell["metadata"].get("trusted")
        for cell in model["content"]["cells"]
        if cell["cell_type"] == "code"
    ]


async def get_flags(cm, path: str) -> list:
    model = await ensure_async(cm.get(path))
    return code_cell_flags(model)


def registry_records(cm) -> dict:
    state_path = Path(cm.root_dir) / ".jupyter-path-trust.json"
    if not state_path.is_file():
        return {}
    return json.loads(state_path.read_text(encoding="utf-8"))["records"]


def make_manager(cls, tmp_path: Path, **kwargs):
    kwargs.setdefault("path_bound_trust", True)
    return cls(root_dir=str(tmp_path), **kwargs)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_path_bound_trust_defaults_to_false():
    assert FileContentsManager.class_traits()["path_bound_trust"].default_value is False
    assert AsyncFileContentsManager.class_traits()["path_bound_trust"].default_value is False


def test_path_bound_trust_config_propagates(tmp_path):
    cm = FileContentsManager(root_dir=str(tmp_path))
    assert cm.path_bound_trust is False
    cm.path_bound_trust = True
    assert cm.path_bound_trust is True

    # Config via the FileContentsManager section reaches the async subclass
    # (the server default contents manager is an AsyncFileContentsManager).
    async_cm = AsyncFileContentsManager(
        root_dir=str(tmp_path),
        config=Config({"FileContentsManager": {"path_bound_trust": True}}),
    )
    assert async_cm.path_bound_trust is True

    async_cm2 = AsyncFileContentsManager(
        root_dir=str(tmp_path),
        config=Config({"AsyncFileContentsManager": {"path_bound_trust": True}}),
    )
    assert async_cm2.path_bound_trust is True

    sync_cm = FileContentsManager(
        root_dir=str(tmp_path),
        config=Config({"AsyncFileContentsManager": {"path_bound_trust": True}}),
    )
    assert sync_cm.path_bound_trust is False


# ---------------------------------------------------------------------------
# trust_notebook / get semantics
# ---------------------------------------------------------------------------


async def test_trust_approves_current_bytes_and_get_marks_cells(pt_cm, tmp_path):
    nb_path = write_notebook(
        tmp_path,
        "foo/a.ipynb",
        cells=[new_markdown_cell("# Title"), new_code_cell("print(1)")],
    )

    assert await ensure_async(pt_cm.trust_notebook("foo/a.ipynb")) is None

    model = await ensure_async(pt_cm.get("foo/a.ipynb"))
    flags = code_cell_flags(model)
    assert flags == [True]

    # Only code cells carry the trusted marker; markdown cells are untouched.
    markdown_cells = [c for c in model["content"]["cells"] if c["cell_type"] == "markdown"]
    assert "trusted" not in markdown_cells[0].get("metadata", {})

    records = registry_records(pt_cm)
    assert set(records) == {"foo/a.ipynb"}
    assert records["foo/a.ipynb"]["algorithm"] == "sha256"
    assert records["foo/a.ipynb"]["digest"] == hashlib.sha256(nb_path.read_bytes()).hexdigest()


async def test_trust_persists_across_manager_restart(pt_cm, tmp_path):
    write_notebook(tmp_path, "persist.ipynb")
    await ensure_async(pt_cm.trust_notebook("persist.ipynb"))
    assert await get_flags(pt_cm, "persist.ipynb") == [True]

    # A brand-new manager instance (same root, as a server restart would be)
    # reads the persisted registry and still reports the notebook trusted.
    restarted = make_manager(type(pt_cm), tmp_path, use_atomic_writing=pt_cm.use_atomic_writing)
    assert await get_flags(restarted, "persist.ipynb") == [True]

    # With the option off, the path-bound registry is simply not consulted;
    # use an isolated in-memory global notary so no signature exists.
    legacy = make_manager(
        type(pt_cm),
        tmp_path,
        path_bound_trust=False,
        notary=NotebookNotary(db_file=":memory:", secret=b"p" * 64, data_dir=str(tmp_path)),
    )
    assert await get_flags(legacy, "persist.ipynb") == [False]


@pytest.mark.parametrize("cls", [FileContentsManager, AsyncFileContentsManager])
async def test_global_signature_is_not_an_authorization(tmp_path, cls):
    """A valid global HMAC signature must not grant path-bound trust."""
    write_notebook(tmp_path, "signed.ipynb")
    notary = NotebookNotary(db_file=":memory:", secret=b"s" * 64, data_dir=str(tmp_path))

    legacy = cls(root_dir=str(tmp_path), path_bound_trust=False, notary=notary)
    await ensure_async(legacy.trust_notebook("signed.ipynb"))
    # The legacy path really did establish a global signature...
    assert await get_flags(legacy, "signed.ipynb") == [True]

    # ...but a path-bound manager sharing that very notary ignores it.
    bound = cls(root_dir=str(tmp_path), path_bound_trust=True, notary=notary)
    assert await get_flags(bound, "signed.ipynb") == [False]


async def test_trust_error_statuses(pt_cm, tmp_path):
    write_notebook(tmp_path, "ok.ipynb")
    (tmp_path / "plain.txt").write_text("just text", encoding="utf-8")
    (tmp_path / "a_directory").mkdir()
    os.symlink(tmp_path / "ok.ipynb", tmp_path / "linked.ipynb")

    cases = [
        ("missing.ipynb", 404),
        ("plain.txt", 400),
        ("a_directory", 400),
        ("linked.ipynb", 400),
        ("../outside-root.ipynb", 404),
    ]
    for path, expected_status in cases:
        with pytest.raises(HTTPError) as exc_info:
            await ensure_async(pt_cm.trust_notebook(path))
        assert exc_info.value.status_code == expected_status, path

    # A symlinked notebook is out of scope and never marked trusted.
    assert await get_flags(pt_cm, "linked.ipynb") == [False]


async def test_external_byte_change_breaks_authorization(pt_cm, tmp_path):
    nb_path = write_notebook(tmp_path, "external.ipynb")
    await ensure_async(pt_cm.trust_notebook("external.ipynb"))
    assert await get_flags(pt_cm, "external.ipynb") == [True]

    # Modify the bytes behind the manager's back.
    nb_path.write_text(
        writes(new_notebook(cells=[new_code_cell("print('changed on disk')")]), version=4),
        encoding="utf-8",
    )
    assert await get_flags(pt_cm, "external.ipynb") == [False]

    # Re-approving the new bytes restores trust.
    await ensure_async(pt_cm.trust_notebook("external.ipynb"))
    assert await get_flags(pt_cm, "external.ipynb") == [True]


async def test_registry_files_are_hidden_from_listing(pt_cm, tmp_path):
    write_notebook(tmp_path, "visible.ipynb")
    await ensure_async(pt_cm.trust_notebook("visible.ipynb"))

    root_model = await ensure_async(pt_cm.get(""))
    names = {item["name"] for item in root_model["content"]}
    assert "visible.ipynb" in names
    assert ".jupyter-path-trust.json" not in names
    assert ".jupyter-path-trust.lock" not in names


# ---------------------------------------------------------------------------
# save
# ---------------------------------------------------------------------------


async def test_save_revokes_authorization_even_for_same_content(pt_cm, tmp_path):
    write_notebook(tmp_path, "saved.ipynb")
    await ensure_async(pt_cm.trust_notebook("saved.ipynb"))
    assert await get_flags(pt_cm, "saved.ipynb") == [True]

    model = await ensure_async(pt_cm.get("saved.ipynb"))
    # Save the exact loaded content back through the manager.
    await ensure_async(pt_cm.save({"type": "notebook", "content": model["content"]}, "saved.ipynb"))

    assert await get_flags(pt_cm, "saved.ipynb") == [False]
    assert "saved.ipynb" not in registry_records(pt_cm)


async def test_save_payload_trusted_flag_is_not_authority(pt_cm, tmp_path):
    nb = new_notebook(cells=[new_code_cell("print(1)")])
    nb.cells[0]["metadata"]["trusted"] = True
    await ensure_async(pt_cm.save({"type": "notebook", "content": nb}, "client-flag.ipynb"))
    assert await get_flags(pt_cm, "client-flag.ipynb") == [False]
    assert "client-flag.ipynb" not in registry_records(pt_cm)


async def test_failed_save_does_not_revoke_unchanged_authorization(pt_cm, tmp_path):
    write_notebook(tmp_path, "keep.ipynb")
    await ensure_async(pt_cm.trust_notebook("keep.ipynb"))

    # A notebook model without content is rejected before any write.
    with pytest.raises(HTTPError) as exc_info:
        await ensure_async(pt_cm.save({"type": "notebook"}, "keep.ipynb"))
    assert exc_info.value.status_code == 400

    assert await get_flags(pt_cm, "keep.ipynb") == [True]
    assert "keep.ipynb" in registry_records(pt_cm)


# ---------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------


async def test_create_checkpoint_preserves_trust_restore_revokes(pt_cm, tmp_path):
    write_notebook(tmp_path, "checkpointed.ipynb")
    await ensure_async(pt_cm.trust_notebook("checkpointed.ipynb"))

    checkpoint = await ensure_async(pt_cm.create_checkpoint("checkpointed.ipynb"))
    # The default FileCheckpoints implementation always uses id "checkpoint".
    assert checkpoint["id"] == "checkpoint"
    assert (tmp_path / ".ipynb_checkpoints" / "checkpointed-checkpoint.ipynb").is_file()

    # Creating the checkpoint must not touch the source authorization.
    assert await get_flags(pt_cm, "checkpointed.ipynb") == [True]

    # Restoring copies the checkpoint bytes back (identical here) and must
    # revoke anyway.
    await ensure_async(pt_cm.restore_checkpoint(checkpoint["id"], "checkpointed.ipynb"))
    assert await get_flags(pt_cm, "checkpointed.ipynb") == [False]
    assert "checkpointed.ipynb" not in registry_records(pt_cm)


async def test_restore_missing_checkpoint_keeps_trust(pt_cm, tmp_path):
    write_notebook(tmp_path, "cp-missing.ipynb")
    await ensure_async(pt_cm.trust_notebook("cp-missing.ipynb"))

    with pytest.raises(HTTPError) as exc_info:
        await ensure_async(pt_cm.restore_checkpoint("no-such-checkpoint", "cp-missing.ipynb"))
    assert exc_info.value.status_code == 404

    assert await get_flags(pt_cm, "cp-missing.ipynb") == [True]


# ---------------------------------------------------------------------------
# copy
# ---------------------------------------------------------------------------


async def test_copy_notebook_keeps_source_trust_but_copy_is_untrusted(pt_cm, tmp_path):
    write_notebook(tmp_path, "src/a.ipynb")
    await ensure_async(pt_cm.trust_notebook("src/a.ipynb"))

    await ensure_async(pt_cm.copy("src/a.ipynb", "src/explicit-copy.ipynb"))
    assert await get_flags(pt_cm, "src/a.ipynb") == [True]
    assert await get_flags(pt_cm, "src/explicit-copy.ipynb") == [False]

    # Default copy naming (``a-Copy1.ipynb``) likewise carries no trust.
    await ensure_async(pt_cm.copy("src/a.ipynb"))
    copy_names = sorted(p.name for p in (tmp_path / "src").glob("a-Copy*.ipynb"))
    assert copy_names
    auto_copy_path = f"src/{copy_names[0]}"
    assert await get_flags(pt_cm, auto_copy_path) == [False]
    assert await get_flags(pt_cm, "src/a.ipynb") == [True]

    records = registry_records(pt_cm)
    assert set(records) == {"src/a.ipynb"}


async def test_copy_directory_does_not_copy_authorization(pt_cm, tmp_path):
    write_notebook(tmp_path, "project/nb.ipynb")
    write_notebook(tmp_path, "project/sub/other.ipynb")
    await ensure_async(pt_cm.trust_notebook("project/nb.ipynb"))
    await ensure_async(pt_cm.trust_notebook("project/sub/other.ipynb"))

    await ensure_async(pt_cm.copy("project", "backup"))

    assert await get_flags(pt_cm, "project/nb.ipynb") == [True]
    assert await get_flags(pt_cm, "project/sub/other.ipynb") == [True]
    assert await get_flags(pt_cm, "backup/project/nb.ipynb") == [False]
    assert await get_flags(pt_cm, "backup/project/sub/other.ipynb") == [False]
    assert set(registry_records(pt_cm)) == {"project/nb.ipynb", "project/sub/other.ipynb"}


# ---------------------------------------------------------------------------
# rename
# ---------------------------------------------------------------------------


async def test_rename_notebook_migrates_authorization(pt_cm, tmp_path):
    write_notebook(tmp_path, "old-name.ipynb")
    await ensure_async(pt_cm.trust_notebook("old-name.ipynb"))

    await ensure_async(pt_cm.rename("old-name.ipynb", "new-name.ipynb"))

    assert await get_flags(pt_cm, "new-name.ipynb") == [True]
    with pytest.raises(HTTPError) as exc_info:
        await ensure_async(pt_cm.get("old-name.ipynb"))
    assert exc_info.value.status_code == 404
    assert list(registry_records(pt_cm)) == ["new-name.ipynb"]


async def test_rename_directory_migrates_nested_authorization(pt_cm, tmp_path):
    write_notebook(tmp_path, "folder/one.ipynb")
    write_notebook(tmp_path, "folder/deep/two.ipynb")
    await ensure_async(pt_cm.trust_notebook("folder/one.ipynb"))
    await ensure_async(pt_cm.trust_notebook("folder/deep/two.ipynb"))

    await ensure_async(pt_cm.rename("folder", "renamed-folder"))

    assert await get_flags(pt_cm, "renamed-folder/one.ipynb") == [True]
    assert await get_flags(pt_cm, "renamed-folder/deep/two.ipynb") == [True]
    assert set(registry_records(pt_cm)) == {
        "renamed-folder/one.ipynb",
        "renamed-folder/deep/two.ipynb",
    }


async def test_rename_conflict_errors_and_keeps_trust(pt_cm, tmp_path):
    write_notebook(tmp_path, "a.ipynb")
    write_notebook(tmp_path, "b.ipynb")
    await ensure_async(pt_cm.trust_notebook("a.ipynb"))

    with pytest.raises(HTTPError) as exc_info:
        await ensure_async(pt_cm.rename("a.ipynb", "b.ipynb"))
    assert exc_info.value.status_code == 409

    assert await get_flags(pt_cm, "a.ipynb") == [True]
    assert "a.ipynb" in registry_records(pt_cm)


# ---------------------------------------------------------------------------
# delete
# ---------------------------------------------------------------------------


async def test_delete_file_clears_trust_and_recreate_does_not_restore(pt_cm, tmp_path):
    nb_path = write_notebook(tmp_path, "delete-me.ipynb")
    original_bytes = nb_path.read_bytes()
    await ensure_async(pt_cm.trust_notebook("delete-me.ipynb"))

    await ensure_async(pt_cm.delete("delete-me.ipynb"))

    with pytest.raises(HTTPError) as exc_info:
        await ensure_async(pt_cm.get("delete-me.ipynb"))
    assert exc_info.value.status_code == 404
    assert "delete-me.ipynb" not in registry_records(pt_cm)

    # Recreate the very same name with the very same bytes.
    nb_path.write_bytes(original_bytes)
    assert await get_flags(pt_cm, "delete-me.ipynb") == [False]
    assert "delete-me.ipynb" not in registry_records(pt_cm)


async def test_delete_to_trash_clears_trust(tmp_path, monkeypatch):
    # The server default deletes via send2trash; point the trash at tmp_path.
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local" / "share"))

    for cls in (FileContentsManager, AsyncFileContentsManager):
        root = tmp_path / f"root-{cls.__name__}"
        root.mkdir()
        write_notebook(root, "trashed.ipynb")
        cm = cls(root_dir=str(root), path_bound_trust=True)  # delete_to_trash=True
        assert cm.delete_to_trash is True
        await ensure_async(cm.trust_notebook("trashed.ipynb"))
        assert await get_flags(cm, "trashed.ipynb") == [True]

        await ensure_async(cm.delete("trashed.ipynb"))

        assert not (root / "trashed.ipynb").exists()
        assert registry_records(cm) == {}
        with pytest.raises(HTTPError) as exc_info:
            await ensure_async(cm.get("trashed.ipynb"))
        assert exc_info.value.status_code == 404


async def test_delete_directory_clears_nested_authorization(pt_cm, tmp_path):
    write_notebook(tmp_path, "tree/a.ipynb")
    write_notebook(tmp_path, "tree/b.ipynb")
    await ensure_async(pt_cm.trust_notebook("tree/a.ipynb"))
    await ensure_async(pt_cm.trust_notebook("tree/b.ipynb"))

    await ensure_async(pt_cm.delete("tree"))

    assert registry_records(pt_cm) == {}
    for path in ("tree/a.ipynb", "tree/b.ipynb"):
        with pytest.raises(HTTPError) as exc_info:
            await ensure_async(pt_cm.get(path))
        assert exc_info.value.status_code == 404


async def test_delete_missing_path_keeps_other_authorization(pt_cm, tmp_path):
    write_notebook(tmp_path, "survivor.ipynb")
    await ensure_async(pt_cm.trust_notebook("survivor.ipynb"))

    with pytest.raises(HTTPError) as exc_info:
        await ensure_async(pt_cm.delete("ghost.ipynb"))
    assert exc_info.value.status_code == 404

    assert await get_flags(pt_cm, "survivor.ipynb") == [True]
    assert "survivor.ipynb" in registry_records(pt_cm)


@pytest.mark.parametrize("cls", [FileContentsManager, AsyncFileContentsManager])
async def test_delete_nonempty_directory_error_keeps_trust(tmp_path, cls):
    cm = cls(
        root_dir=str(tmp_path),
        path_bound_trust=True,
        delete_to_trash=False,
        always_delete_dir=False,
    )
    write_notebook(tmp_path, "stuck/a.ipynb")
    await ensure_async(cm.trust_notebook("stuck/a.ipynb"))

    with pytest.raises(HTTPError) as exc_info:
        await ensure_async(cm.delete("stuck"))
    assert exc_info.value.status_code == 400

    assert await get_flags(cm, "stuck/a.ipynb") == [True]


# ---------------------------------------------------------------------------
# Multi-process concurrency and restart persistence
# ---------------------------------------------------------------------------

WORKER_SCRIPT = """\
import json
import sys

from jupyter_server.services.contents.filemanager import FileContentsManager

root = sys.argv[1]
mode = sys.argv[2]
cm = FileContentsManager(root_dir=root, path_bound_trust=True)

if mode == "trustget":
    iterations = int(sys.argv[3])
    for _ in range(iterations):
        cm.trust_notebook("shared.ipynb")
        model = cm.get("shared.ipynb")
        flags = [
            cell["metadata"].get("trusted")
            for cell in model["content"]["cells"]
            if cell["cell_type"] == "code"
        ]
        assert flags == [True], flags
    print("trustget worker ok")
elif mode == "read":
    model = cm.get("shared.ipynb")
    flags = [
        cell["metadata"].get("trusted")
        for cell in model["content"]["cells"]
        if cell["cell_type"] == "code"
    ]
    print(json.dumps({"trusted": all(flags), "flags": flags}))
else:
    raise SystemExit(f"unknown worker mode: {mode}")
"""


def test_multiple_processes_share_registry_and_persist_trust(tmp_path):
    root = tmp_path / "shared-root"
    root.mkdir()
    write_notebook(root, "shared.ipynb")

    repo_root = Path(jupyter_server.__file__).resolve().parents[1]
    worker_path = tmp_path / "path_trust_worker.py"
    worker_path.write_text(WORKER_SCRIPT, encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root) + os.pathsep + env.get("PYTHONPATH", "")

    # Several processes concurrently trust and read the same notebook.
    workers = [
        subprocess.Popen(
            [sys.executable, str(worker_path), str(root), "trustget", "25"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for _ in range(4)
    ]
    for worker in workers:
        _stdout, stderr = worker.communicate(timeout=240)
        assert worker.returncode == 0, f"worker failed:\n{stderr.decode(errors='replace')}"

    # A brand-new process (restart-like) must observe the persisted trust.
    result = subprocess.run(
        [sys.executable, str(worker_path), str(root), "read"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload == {"trusted": True, "flags": [True]}

    state = json.loads((root / ".jupyter-path-trust.json").read_text(encoding="utf-8"))
    assert state["version"] == 1
    assert "shared.ipynb" in state["records"]


# ---------------------------------------------------------------------------
# HTTP API (server-level, config enabled)
# ---------------------------------------------------------------------------


@pytest.fixture
def jp_server_config():
    return Config({"FileContentsManager": {"path_bound_trust": True}})


@pytest.fixture(params=["FileContentsManager", "AsyncFileContentsManager"])
def jp_argv(request):
    return [
        "--ServerApp.contents_manager_class=jupyter_server.services.contents.filemanager."
        + request.param
    ]


@pytest.fixture(autouse=True)
def suppress_sync_manager_deprecation():
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The synchronous ContentsManager",
            category=DeprecationWarning,
        )
        yield


async def test_api_path_bound_trust_flow(jp_fetch, contents, jp_serverapp):
    assert jp_serverapp.contents_manager.path_bound_trust is True

    # Reuse the repository's content fixture notebook but give it a code cell.
    nb_relative = contents["notebooks"][0]
    nb_file = contents["contents_dir"] / nb_relative
    nb_file.write_text(
        writes(new_notebook(cells=[new_code_cell("print('api trust')")]), version=4),
        encoding="utf-8",
    )
    api_path = nb_relative.as_posix()

    response = await jp_fetch(
        "api",
        "contents",
        api_path,
        "trust",
        method="POST",
        allow_nonstandard_methods=True,
    )
    assert response.code == 201

    response = await jp_fetch("api", "contents", api_path, method="GET")
    model = json.loads(response.body.decode())
    assert model["content"]["cells"][0]["metadata"]["trusted"] is True

    # A PUT save replaces the bytes and revokes path-bound trust.
    save_body = json.dumps({"type": "notebook", "format": "json", "content": model["content"]})
    response = await jp_fetch("api", "contents", api_path, method="PUT", body=save_body)
    assert response.code == 200

    response = await jp_fetch("api", "contents", api_path, method="GET")
    model = json.loads(response.body.decode())
    assert model["content"]["cells"][0]["metadata"]["trusted"] is False


async def test_api_trust_error_codes(jp_fetch, contents):
    with pytest.raises(HTTPClientError) as exc_info:
        await jp_fetch(
            "api",
            "contents",
            "missing-notebook.ipynb",
            "trust",
            method="POST",
            allow_nonstandard_methods=True,
        )
    assert exc_info.value.code == 404

    text_relative = contents["textfiles"][0]
    with pytest.raises(HTTPClientError) as exc_info:
        await jp_fetch(
            "api",
            "contents",
            text_relative.as_posix(),
            "trust",
            method="POST",
            allow_nonstandard_methods=True,
        )
    assert exc_info.value.code == 400
