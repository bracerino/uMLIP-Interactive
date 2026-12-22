"""Let SevenNet import on Windows.

SevenNet imports the Unix-only module ``fcntl`` unconditionally, but uses it only
to lock files while precompiling its optional LunaTP kernels, which are not used
on Windows. Without fcntl every SevenNet model fails with "No module named
'fcntl'". When fcntl is missing, a stand-in with harmless locks is registered.
Does nothing where fcntl exists (Linux, macOS).
"""
import sys
import types


def install_fcntl_stand_in_if_missing():
    try:
        import fcntl  # noqa: F401
        return False
    except ImportError:
        pass
    m = types.ModuleType("fcntl")
    m.LOCK_SH, m.LOCK_EX, m.LOCK_NB, m.LOCK_UN = 1, 2, 4, 8
    m.flock = lambda fd, operation: None
    m.lockf = lambda fd, cmd, len=0, start=0, whence=0: None
    sys.modules["fcntl"] = m
    return True


FCNTL_IS_STAND_IN = install_fcntl_stand_in_if_missing()
