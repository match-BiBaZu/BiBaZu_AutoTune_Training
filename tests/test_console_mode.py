"""Exercise the console-scoped QuickEdit guard without touching the actual terminal."""

from unittest.mock import Mock

import pytest

from bibazu_autotune_training import console_mode
from bibazu_autotune_training.console_mode import (
    ENABLE_EXTENDED_FLAGS,
    ENABLE_QUICK_EDIT_MODE,
    quickedit_disabled,
)


@pytest.fixture
def console(monkeypatch):
    kernel = Mock()
    mode = [ENABLE_EXTENDED_FLAGS | ENABLE_QUICK_EDIT_MODE | 0x0001 | 0x0002]

    def get_mode(_handle, pointer):
        pointer._obj.value = mode[0]
        return True

    def set_mode(_handle, value):
        mode[0] = value
        return True

    kernel.GetStdHandle.return_value = 10
    kernel.GetConsoleMode.side_effect = get_mode
    kernel.SetConsoleMode.side_effect = set_mode
    monkeypatch.setattr(console_mode.sys, "platform", "win32")
    monkeypatch.setattr(
        console_mode.ctypes, "WinDLL", lambda *_args, **_kwargs: kernel, raising=False
    )
    return kernel, mode


def test_quickedit_is_disabled_and_restored(console):
    kernel, mode = console
    original = mode[0]
    with quickedit_disabled():
        assert mode[0] == original & ~ENABLE_QUICK_EDIT_MODE
        mode[0] |= 0x0008  # An unrelated input mode changes during the session.
    assert mode[0] == original | 0x0008
    assert kernel.SetConsoleMode.call_count == 2


def test_quickedit_is_restored_on_exit_error(console):
    _, mode = console
    original = mode[0]
    with pytest.raises(RuntimeError, match="startup failed"), quickedit_disabled():
        assert not mode[0] & ENABLE_QUICK_EDIT_MODE
        raise RuntimeError("startup failed")
    assert mode[0] == original


def test_redirected_console_input_is_ignored(console):
    kernel, _ = console
    kernel.GetConsoleMode.side_effect = None
    kernel.GetConsoleMode.return_value = False
    with quickedit_disabled():
        pass
    kernel.SetConsoleMode.assert_not_called()


def test_already_disabled_quickedit_stays_disabled(console):
    kernel, mode = console
    mode[0] &= ~ENABLE_QUICK_EDIT_MODE
    with quickedit_disabled():
        pass
    kernel.SetConsoleMode.assert_not_called()


def test_other_operating_systems_are_ignored(console, monkeypatch):
    kernel, _ = console
    monkeypatch.setattr(console_mode.sys, "platform", "linux")
    with quickedit_disabled():
        pass
    kernel.GetStdHandle.assert_not_called()
