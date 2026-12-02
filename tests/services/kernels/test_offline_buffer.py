"""Tests for the offline message buffer quota (``offline_buffer_max_bytes``)."""

from __future__ import annotations

import asyncio
import typing as t
import weakref

import pytest
from traitlets import TraitError
from traitlets.config import Config

from jupyter_server.services.kernels.kernelmanager import (
    MappingKernelManager,
    OfflineBufferEntry,
)


class FakeSocket:
    """Stand-in for a zmq socket."""

    def __init__(self) -> None:
        self.closed = False


class FakeStream:
    """Minimal ZMQStream stand-in recording the registered recv callback."""

    def __init__(self) -> None:
        self.socket = FakeSocket()
        self.callback: t.Callable | None = None
        self._closed = False

    def on_recv(self, callback: t.Callable | None) -> None:
        self.callback = callback

    def close(self) -> None:
        self._closed = True
        self.socket.closed = True

    def closed(self) -> bool:
        """Mirror ZMQStream.closed(), which is a method."""
        return self._closed

    def send(self, msg_parts: list) -> None:
        """Deliver a complete ZMQ message to the buffering callback."""
        assert self.callback is not None
        self.callback(msg_parts)


class FakeKernel:
    """Kernel stand-in supporting the restart-callback registry."""

    kernel_name = "fake"

    def __init__(self) -> None:
        self.callbacks: dict[str, list[t.Callable]] = {"restart": [], "dead": []}

    def add_restart_callback(self, callback: t.Callable, event: str = "restart") -> None:
        self.callbacks[event].append(callback)

    def remove_restart_callback(self, callback: t.Callable, event: str = "restart") -> None:
        try:
            self.callbacks[event].remove(callback)
        except ValueError:
            pass


def make_manager(quota=None, kernel_ids=("k1", "k2"), **kwargs) -> MappingKernelManager:
    """Build a manager with fake kernels registered."""
    manager = MappingKernelManager(offline_buffer_max_bytes=quota, **kwargs)
    for kernel_id in kernel_ids:
        manager._kernels[kernel_id] = FakeKernel()
    return manager


def start_fake_buffer(manager, kernel_id, session_key=None):
    stream = FakeStream()
    manager.start_buffering(kernel_id, session_key or f"{kernel_id}:session", {kernel_id: stream})
    return stream


# ---------------------------------------------------------------------------
# Trait validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [True, False, -1, -100, 1.5, "10", object()])
def test_offline_buffer_max_bytes_rejects_invalid_values(value):
    with pytest.raises(TraitError):
        MappingKernelManager(offline_buffer_max_bytes=value)


@pytest.mark.parametrize("value", [None, 0, 1, 4096])
def test_offline_buffer_max_bytes_accepts_valid_values(value):
    manager = MappingKernelManager(offline_buffer_max_bytes=value)
    assert manager.offline_buffer_max_bytes == value
    assert manager.offline_buffer_bytes() == 0


def test_offline_buffer_max_bytes_default_is_none():
    manager = MappingKernelManager()
    assert manager.offline_buffer_max_bytes is None
    assert manager.offline_buffer_bytes() == 0


def test_offline_buffer_bytes_disabled_quota_always_zero():
    manager = make_manager(None, ("k",))
    stream = start_fake_buffer(manager, "k")
    stream.send([b"x" * 500])
    stream.send([b"y" * 500])
    assert manager.offline_buffer_bytes() == 0
    assert len(manager._kernel_buffers["k"]["buffer"]) == 2


# ---------------------------------------------------------------------------
# Accounting rules
# ---------------------------------------------------------------------------


def test_message_charged_sum_of_frames_with_minimum_one_byte():
    manager = make_manager(100, ("k",))
    stream = start_fake_buffer(manager, "k")

    stream.send([b"abc"])
    assert manager.offline_buffer_bytes() == 3

    stream.send([b"ab", b"cde"])
    assert manager.offline_buffer_bytes() == 3 + 5

    # an empty message is still charged one byte
    stream.send([])
    assert manager.offline_buffer_bytes() == 9

    stream.send([b"", b""])
    assert manager.offline_buffer_bytes() == 10


def test_entries_are_offline_buffer_entries_with_arrival_order():
    manager = make_manager(100, ("k",))
    stream = start_fake_buffer(manager, "k")
    stream.send([b"abc"])
    stream.send([b"defg"])
    entries = manager._kernel_buffers["k"]["buffer"]
    assert all(isinstance(entry, OfflineBufferEntry) for entry in entries)
    assert [entry.size for entry in entries] == [3, 4]
    assert [entry.msg_parts for entry in entries] == [[b"abc"], [b"defg"]]


def test_quota_is_inclusive_exactly_fitting_message_is_accepted():
    manager = make_manager(10, ("k",))
    stream = start_fake_buffer(manager, "k")
    stream.send([b"abcdef"])  # 6
    stream.send([b"abcd"])  # 4 -> exactly 10
    assert manager.offline_buffer_bytes() == 10
    assert [entry.size for entry in manager._kernel_buffers["k"]["buffer"]] == [6, 4]


def test_oversized_single_message_is_dropped_without_touching_existing():
    manager = make_manager(10, ("k",))
    stream = start_fake_buffer(manager, "k")
    stream.send([b"abc"])  # 3
    stream.send([b"x" * 11])  # larger than the whole quota
    assert manager.offline_buffer_bytes() == 3
    assert [entry.size for entry in manager._kernel_buffers["k"]["buffer"]] == [3]


def test_zero_quota_drops_every_message():
    manager = make_manager(0, ("k",))
    stream = start_fake_buffer(manager, "k")
    for parts in ([b"a"], [], [b"abc", b"def"]):
        stream.send(parts)
    assert manager.offline_buffer_bytes() == 0
    assert manager._kernel_buffers["k"]["buffer"] == []


def test_eviction_drops_oldest_undelivered_messages_first():
    manager = make_manager(10, ("k",))
    stream = start_fake_buffer(manager, "k")
    stream.send([b"aaa"])  # 3
    stream.send([b"b"])  # 1 -> 4
    stream.send([b"ccccc"])  # 5 -> 9
    # need 4 more bytes with only 1 left: evict the 3-byte message (oldest)
    stream.send([b"dddd"])
    assert manager.offline_buffer_bytes() == 10
    assert [entry.size for entry in manager._kernel_buffers["k"]["buffer"]] == [1, 5, 4]


def test_quota_is_shared_across_kernels_and_channels():
    manager = make_manager(5, ("a", "b"))
    stream_a = FakeStream()
    manager.start_buffering("a", "a:session", {"iopub": stream_a, "shell": FakeStream()})
    stream_b = start_fake_buffer(manager, "b")

    stream_a.send([b"aaa"])  # 3 on kernel a
    stream_b.send([b"bb"])  # 2 on kernel b -> quota exactly full
    assert manager.offline_buffer_bytes() == 5

    # a message for kernel b evicts kernel a's older message
    stream_b.send([b"c"])
    assert manager.offline_buffer_bytes() == 3
    assert manager._kernel_buffers["a"]["buffer"] == []
    assert [entry.size for entry in manager._kernel_buffers["b"]["buffer"]] == [2, 1]

    # kernel a keeps buffering after its backlog was evicted
    stream_a.send([b"z"])
    assert [entry.size for entry in manager._kernel_buffers["a"]["buffer"]] == [1]
    assert manager.offline_buffer_bytes() == 4


def test_buffered_channels_keep_enqueuing_while_probe_runs():
    manager = make_manager(10, ("a", "b"))
    stream_a = start_fake_buffer(manager, "a")
    stream_b = start_fake_buffer(manager, "b")
    stream_a.send([b"aaaa"])  # 4
    manager.get_buffer("a", "a:session")  # kernel a enters the handoff/probe state

    # ordinary messages arriving on a's buffered channel during the probe
    # are still enqueued in arrival order and keep counting
    stream_a.send([b"zz"])
    assert manager.offline_buffer_bytes() == 6
    assert [entry.size for entry in manager._kernel_buffers["a"]["buffer"]] == [4, 2]

    # kernel b is unaffected by the probe
    stream_b.send([b"bbb"])
    assert manager.offline_buffer_bytes() == 9
    assert [entry.size for entry in manager._kernel_buffers["b"]["buffer"]] == [3]

    # eviction during the probe can still drop the oldest entries
    stream_b.send([b"q" * 4])
    assert manager.offline_buffer_bytes() <= 10
    # every still-held entry appears in the global arrival-order queue
    held = set(manager._kernel_buffers["a"]["buffer"] + manager._kernel_buffers["b"]["buffer"])
    assert all(entry in held for entry in manager._offline_buffer_entries)
    assert set(manager._offline_buffer_entries) == held


# ---------------------------------------------------------------------------
# Handoff (reconnect probe) semantics
# ---------------------------------------------------------------------------


def test_handoff_keeps_charging_quota_until_acknowledged():
    manager = make_manager(10, ("k",))
    stream = start_fake_buffer(manager, "k")
    stream.send([b"abcde"])
    manager.get_buffer("k", "k:session")
    assert manager.offline_buffer_bytes() == 5

    manager.ack_handoff_buffer("k")
    assert manager.offline_buffer_bytes() == 0
    assert "k" not in manager._kernel_buffers


def test_handoff_entries_can_still_be_evicted():
    manager = make_manager(10, ("k1", "k2"))
    stream_1 = start_fake_buffer(manager, "k1")
    stream_1.send([b"abcde"])  # 5
    info = manager.get_buffer("k1", "k1:session")
    assert info["state"] == "handoff"

    stream_2 = start_fake_buffer(manager, "k2")
    stream_2.send([b"y" * 6])  # needs 6 bytes -> evicts kernel k1's handoff entry
    assert manager.offline_buffer_bytes() == 6
    assert info["buffer"] == []

    # acknowledging an empty/evicted handoff must not drive the counter negative
    manager.ack_handoff_buffer("k1")
    assert manager.offline_buffer_bytes() == 6


def test_probe_time_messages_are_enqueued_and_late_callbacks_ignored():
    manager = make_manager(10, ("k",))
    stream = start_fake_buffer(manager, "k")
    stream.send([b"abc"])
    buffer_info = manager.get_buffer("k", "k:session")

    # ordinary messages on the buffered channel during the probe are enqueued
    stream.send([b"zz"])
    assert manager.offline_buffer_bytes() == 5
    assert [entry.size for entry in buffer_info["buffer"]] == [3, 2]

    # once the buffer has been acknowledged and unregistered, a late callback
    # from the old stream must not re-bill or recreate buffer state
    manager.ack_handoff_buffer("k")
    assert manager.offline_buffer_bytes() == 0
    stream.send([b"late"])
    assert manager.offline_buffer_bytes() == 0
    assert "k" not in manager._kernel_buffers


def test_discard_handoff_refunds_quota_but_keeps_probe_streams_open():
    manager = make_manager(10, ("k",))
    stream = start_fake_buffer(manager, "k")
    stream.send([b"abc"])
    manager.get_buffer("k", "k:session")
    manager.discard_handoff_buffer("k", "k:session")
    assert manager.offline_buffer_bytes() == 0
    assert "k" not in manager._kernel_buffers
    # the reconnecting connection owns the streams now
    assert not stream.closed()


def test_discard_handoff_ignores_other_session():
    manager = make_manager(10, ("k",))
    stream = start_fake_buffer(manager, "k")
    stream.send([b"abc"])
    manager.get_buffer("k", "k:session")
    manager.discard_handoff_buffer("k", "k:someone-else")
    assert manager.offline_buffer_bytes() == 3
    assert "k" in manager._kernel_buffers


def test_session_switch_discards_old_buffer_and_refunds_quota():
    manager = make_manager(10, ("k",))
    stream = start_fake_buffer(manager, "k", session_key="k:old")
    stream.send([b"abc"])
    assert manager.get_buffer("k", "k:new") is None
    assert manager.offline_buffer_bytes() == 0
    assert "k" not in manager._kernel_buffers
    assert stream.closed()


def test_stale_disconnect_does_not_cancel_newer_handoff():
    """A stale connection's disconnect must leave a handoff owned by a newer
    replacement connection untouched, including its quota and streams."""
    from unittest.mock import MagicMock

    from tornado.concurrent import Future

    from jupyter_server.services.kernels.connection.channels import (
        ZMQChannelsWebsocketConnection,
    )

    manager = make_manager(10, ("k",))
    stream = start_fake_buffer(manager, "k")
    stream.send([b"abc"])
    buffer_info = manager.get_buffer("k", "k:session")

    class StubConnection:
        """Bare object exposing only the attributes disconnect() reads."""

        _open_sockets: t.MutableSet = weakref.WeakSet()
        _open_sessions: dict = {}

        def __init__(self):
            self.session_key = "k:session"
            self._connect_future = Future()
            self.channels = {"iopub": stream}
            self.websocket_handler = MagicMock()
            self._close_future = Future()
            self.log = MagicMock()
            self.on_kernel_restarted = MagicMock()
            self.on_restart_failed = MagicMock()

        @property
        def kernel_id(self):
            return "k"

        @property
        def multi_kernel_manager(self):
            return manager

        def disconnect(self):
            # reuse the production implementation against this bare stub
            ZMQChannelsWebsocketConnection.disconnect(self)  # type: ignore[arg-type]

    old_conn = StubConnection()
    new_conn = StubConnection()
    StubConnection._open_sockets.update((old_conn, new_conn))

    # the new reconnect takes ownership of the handoff
    buffer_info["connection"] = new_conn
    manager._kernel_connections["k"] = 0

    # stale disconnect from the previous, superseded connection
    old_conn.disconnect()

    # new connection's probe and buffer survive intact
    assert not old_conn._connect_future.cancelled()
    assert manager.offline_buffer_bytes() == 3
    assert manager._kernel_buffers["k"].get("connection") is new_conn
    assert not stream.closed()
    assert new_conn in StubConnection._open_sockets

    # the owning new connection can still cancel its own probe
    new_conn.disconnect()
    assert new_conn._connect_future.cancelled()
    assert manager.offline_buffer_bytes() == 0


def test_ack_is_idempotent_and_safe_after_eviction():
    manager = make_manager(10, ("k",))
    stream = start_fake_buffer(manager, "k")
    stream.send([b"abc"])
    manager.get_buffer("k", "k:session")
    manager.ack_handoff_buffer("k")
    manager.ack_handoff_buffer("k")  # late callback must not double-refund
    assert manager.offline_buffer_bytes() == 0


def test_handoff_records_owning_connection_for_stale_disconnect_guard():
    """A stale disconnect must not cancel a handoff now owned by a newer
    replacement connection: only the connection stored on the buffer may
    discard it."""
    manager = make_manager(10, ("k",))
    stream = start_fake_buffer(manager, "k")
    stream.send([b"abc"])
    buffer_info = manager.get_buffer("k", "k:session")

    old_connection = object()
    new_connection = object()
    buffer_info["connection"] = old_connection
    buffer_info["connection"] = new_connection

    # same predicate the connection's disconnect() uses before cancelling
    handoff = manager._kernel_buffers.get("k")
    assert handoff is not None
    assert handoff.get("connection") is new_connection
    assert handoff.get("connection") is not old_connection

    # the old owner cannot discard through the session-keyed API either,
    # because discard only checks session/state; the ownership check lives in
    # the connection layer and is exercised by disconnect().
    assert handoff.get("state") == "handoff"
    assert manager.offline_buffer_bytes() == 3


# ---------------------------------------------------------------------------
# Restart / death / shutdown
# ---------------------------------------------------------------------------


def test_restart_callback_releases_buffered_and_handoff_quota():
    manager = make_manager(10, ("k",))
    stream = start_fake_buffer(manager, "k")
    stream.send([b"abc"])

    restart_callback = manager._kernels["k"].callbacks["restart"][0]
    dead_callback = manager._kernels["k"].callbacks["dead"][0]
    restart_callback()
    assert manager.offline_buffer_bytes() == 0
    assert "k" not in manager._kernel_buffers
    # callbacks unregister themselves
    assert manager._kernels["k"].callbacks["restart"] == []
    assert manager._kernels["k"].callbacks["dead"] == []

    # a late duplicate callback must not re-bill or clear a newer buffer
    dead_callback()
    assert manager.offline_buffer_bytes() == 0


def test_explicit_restart_releases_handoff_quota():
    manager = make_manager(10, ("k",))
    stream = start_fake_buffer(manager, "k")
    stream.send([b"abcdef"])
    manager.get_buffer("k", "k:session")  # already taken over by the probe
    assert manager.offline_buffer_bytes() == 6
    manager._release_kernel_buffer("k")
    assert manager.offline_buffer_bytes() == 0
    assert "k" not in manager._kernel_buffers


def test_stop_buffering_refunds_quota_and_closes_streams():
    manager = make_manager(10, ("k",))
    stream = start_fake_buffer(manager, "k")
    stream.send([b"abc"])
    manager.stop_buffering("k")
    assert manager.offline_buffer_bytes() == 0
    assert stream.closed()
    assert "k" not in manager._kernel_buffers


def test_remove_kernel_releases_leftover_quota():
    manager = make_manager(10, ("k",))
    stream = start_fake_buffer(manager, "k")
    stream.send([b"abc"])
    manager.remove_kernel("k")
    assert manager.offline_buffer_bytes() == 0
    assert "k" not in manager._kernel_buffers


# ---------------------------------------------------------------------------
# Legacy switch precedence
# ---------------------------------------------------------------------------


def test_buffer_offline_messages_disabled_takes_precedence():
    manager = make_manager(10, ("k",), buffer_offline_messages=False)
    stream = FakeStream()
    manager.start_buffering("k", "k:session", {"iopub": stream})
    assert stream.closed()
    assert "k" not in manager._kernel_buffers
    assert manager.offline_buffer_bytes() == 0


# ---------------------------------------------------------------------------
# Integration tests with a real kernel and real ZMQ streams
# ---------------------------------------------------------------------------


async def _emit_until_buffered(manager, kernel, code):
    """Trigger kernel output until the freshly connected iopub SUB socket
    has actually received something.

    New SUB sockets need a moment for the subscription to propagate to the
    kernel's PUB socket, so the first execute_request may otherwise be missed.
    """
    shell = kernel.connect_shell()
    try:
        for _ in range(20):
            kernel.session.send(
                shell,
                "execute_request",
                content={
                    "code": code,
                    "silent": False,
                    "store_history": False,
                    "user_expressions": {},
                    "allow_stdin": False,
                },
            )
            for _ in range(20):
                await asyncio.sleep(0.05)
                if manager.offline_buffer_bytes() > 0:
                    return shell
        raise AssertionError("kernel iopub output was never buffered")
    except BaseException:
        shell.close()
        raise


@pytest.fixture
def jp_server_config():
    return Config(
        {
            "ServerApp": {
                "MappingKernelManager": {
                    "offline_buffer_max_bytes": 1024,
                }
            }
        }
    )


async def test_real_kernel_buffering_accounts_and_releases_quota(jp_serverapp):
    """End-to-end accounting on a live kernel: buffered iopub traffic is
    billed while the frontend is disconnected, and fully refunded when the
    buffer is torn down."""
    manager = jp_serverapp.kernel_manager
    assert manager.offline_buffer_max_bytes == 1024

    kernel_id = await manager.start_kernel()
    try:
        kernel = manager.get_kernel(kernel_id)
        stream = kernel.connect_iopub()
        session_key = f"{kernel_id}:integration-session"
        manager.start_buffering(kernel_id, session_key, {"iopub": stream})

        shell = await _emit_until_buffered(manager, kernel, "print('buffered output ' + 'x' * 32)")
        billed = manager.offline_buffer_bytes()
        assert 0 < billed <= 1024
        buffered = manager._kernel_buffers[kernel_id]["buffer"]
        assert all(isinstance(entry, OfflineBufferEntry) for entry in buffered)
        assert sum(entry.size for entry in buffered) == billed

        # teardown refunds every byte
        manager.stop_buffering(kernel_id)
        assert manager.offline_buffer_bytes() == 0
        shell.close()
    finally:
        await manager.shutdown_kernel(kernel_id)


async def test_real_kernel_handoff_refunded_on_reconnect_abandon(jp_serverapp):
    """Messages already taken over by a reconnect probe still refund their
    quota when the handoff is abandoned instead of replayed."""
    manager = jp_serverapp.kernel_manager
    kernel_id = await manager.start_kernel()
    try:
        kernel = manager.get_kernel(kernel_id)
        stream = kernel.connect_iopub()
        session_key = f"{kernel_id}:handoff-session"
        manager.start_buffering(kernel_id, session_key, {"iopub": stream})

        shell = await _emit_until_buffered(manager, kernel, "print('handoff output')")
        try:
            # a matching session begins reconnecting: the buffer enters handoff
            buffer_info = manager.get_buffer(kernel_id, session_key)
            assert buffer_info is not None
            assert buffer_info["state"] == "handoff"
            assert manager.offline_buffer_bytes() > 0

            # abandoning the handoff refunds everything, including bytes that had
            # already been handed to the probe
            manager.discard_handoff_buffer(kernel_id, session_key)
            assert manager.offline_buffer_bytes() == 0
        finally:
            shell.close()
    finally:
        await manager.shutdown_kernel(kernel_id)
