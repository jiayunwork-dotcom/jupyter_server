import pytest
from traitlets import TraitError
from traitlets.config import Config

from jupyter_server.services.kernels.kernelmanager import AsyncMappingKernelManager


@pytest.fixture
def jp_server_config():
    return Config(
        {
            "ServerApp": {
                "MappingKernelManager": {
                    "allowed_message_types": ["kernel_info_request"],
                    "offline_buffer_max_bytes": 4096,
                }
            }
        }
    )


def test_config(jp_serverapp):
    assert jp_serverapp.kernel_manager.allowed_message_types == ["kernel_info_request"]
    assert jp_serverapp.kernel_manager.offline_buffer_max_bytes == 4096
    # the quota starts unused
    assert jp_serverapp.kernel_manager.offline_buffer_bytes() == 0


@pytest.mark.parametrize("value", ["True", "False", "-1", "1.5"])
def test_offline_buffer_max_bytes_rejects_bad_config(jp_configurable_serverapp, value):
    # start from an empty config so the argv value is the one validated
    config = Config()
    argv = [f"--MappingKernelManager.offline_buffer_max_bytes={value}"]
    # the trait raises TraitError, which ServerApp surfaces as a config SystemExit
    with pytest.raises((TraitError, SystemExit)):
        jp_configurable_serverapp(config=config, argv=argv)


def test_async_kernel_manager(jp_configurable_serverapp):
    argv = [
        "--ServerApp.kernel_manager_class=jupyter_server.services.kernels.kernelmanager.AsyncMappingKernelManager"
    ]
    app = jp_configurable_serverapp(argv=argv)
    assert isinstance(app.kernel_manager, AsyncMappingKernelManager)


def test_not_server_kernel_manager(jp_configurable_serverapp):
    argv = [
        "--AsyncMappingKernelManager.kernel_manager_class=jupyter_client.ioloop.manager.AsyncIOLoopKernelManager"
    ]
    with pytest.warns(FutureWarning, match="is not a subclass of 'ServerKernelManager'"):
        jp_configurable_serverapp(argv=argv)
