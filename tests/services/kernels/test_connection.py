import asyncio
import json
from unittest.mock import MagicMock

import pytest
from jupyter_client.jsonutil import json_clean, json_default
from jupyter_client.session import Session
from tornado.httpserver import HTTPRequest
from traitlets.config import Config

from jupyter_server.serverapp import ServerApp
from jupyter_server.services.kernels.connection.channels import ZMQChannelsWebsocketConnection
from jupyter_server.services.kernels.websocket import KernelWebsocketHandler


@pytest.fixture
def jp_server_config():
    return Config({"ServerApp": {"MappingKernelManager": {"offline_buffer_max_bytes": 1 << 20}}})


async def _execute_until_buffered(manager, kernel, shell, code):
    """Keep executing until the freshly connected SUB socket has buffered output.

    A new ZMQ SUB socket needs a moment for its subscription to propagate to
    the kernel's PUB socket, so the first request(s) may not be received.
    """
    content = {
        "code": code,
        "silent": False,
        "store_history": False,
        "user_expressions": {},
        "allow_stdin": False,
    }
    for _ in range(20):
        kernel.session.send(shell, "execute_request", content=content)
        for _ in range(20):
            await asyncio.sleep(0.05)
            if manager.offline_buffer_bytes() > 0:
                return
    raise AssertionError("kernel iopub output was never buffered")


async def test_websocket_connection(jp_serverapp: ServerApp) -> None:
    app = jp_serverapp
    kernel_id = await app.kernel_manager.start_kernel()  # type:ignore[has-type]
    kernel = app.kernel_manager.get_kernel(kernel_id)
    request = HTTPRequest("foo", "GET")
    request.connection = MagicMock()
    handler = KernelWebsocketHandler(app.web_app, request)
    handler.ws_connection = MagicMock()
    handler.ws_connection.is_closing = lambda: False
    conn = ZMQChannelsWebsocketConnection(parent=kernel, websocket_handler=handler)
    handler.connection = conn
    await conn.prepare()
    conn.connect()
    await asyncio.wrap_future(conn.nudge())
    session: Session = kernel.session
    msg = session.msg("data_pub", content={"a": "b"})
    data = json.dumps(
        json_clean(msg),
        default=json_default,
        ensure_ascii=False,
        allow_nan=False,
    )
    conn.handle_incoming_message(data)
    conn.handle_outgoing_message("iopub", session.serialize(msg))
    assert (
        conn.websocket_handler.select_subprotocol(["v1.kernel.websocket.jupyter.org"])
        == "v1.kernel.websocket.jupyter.org"
    )
    conn.write_stderr("test", {})
    conn.on_kernel_restarted()
    conn.on_restart_failed()
    conn._on_error("shell", msg, session.serialize(msg))


async def test_nudge_transient_iopub_keeps_buffered_channel_billing(
    jp_serverapp: ServerApp,
) -> None:
    """A reconnect probe uses its own transient iopub socket; ordinary messages
    arriving on the buffered iopub channel during the probe stay buffered."""
    app = jp_serverapp
    manager = app.kernel_manager
    kernel_id = await manager.start_kernel()
    try:
        kernel = manager.get_kernel(kernel_id)
        buffered_iopub = kernel.connect_iopub()
        session_key = f"{kernel_id}:probe-session"
        manager.start_buffering(kernel_id, session_key, {"iopub": buffered_iopub})

        # produce some buffered output before the probe starts
        shell = kernel.connect_shell()
        await _execute_until_buffered(manager, kernel, shell, "print('before probe')")
        billed_before = manager.offline_buffer_bytes()
        assert billed_before > 0

        request = HTTPRequest("foo", "GET")
        request.connection = MagicMock()
        handler = KernelWebsocketHandler(app.web_app, request)
        handler.ws_connection = MagicMock()
        handler.ws_connection.is_closing = lambda: False
        conn = ZMQChannelsWebsocketConnection(parent=kernel, websocket_handler=handler)
        conn.session.session = "probe-session"
        # the websocket prepare() step syncs the session signing key
        conn.session.key = kernel.session.key
        # the probe's own iopub must be a different, transient socket
        future = conn.nudge(use_transient_iopub=True)
        await asyncio.wait_for(asyncio.wrap_future(future), timeout=30)

        # the buffered channel was never consumed by the probe
        assert not buffered_iopub.socket.closed
        # ordinary messages on the buffered channel during/after the probe
        # keep billing the quota instead of being treated as probe traffic
        await _execute_until_buffered(manager, kernel, shell, "print('after probe ' + 'y' * 16)")
        assert manager.offline_buffer_bytes() > billed_before
        buffered = manager._kernel_buffers[kernel_id]["buffer"]
        assert sum(entry.size for entry in buffered) == manager.offline_buffer_bytes()

        shell.close()
        manager.stop_buffering(kernel_id)
        assert manager.offline_buffer_bytes() == 0
    finally:
        await manager.shutdown_kernel(kernel_id)
