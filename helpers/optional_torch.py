"""Let the app start without torch (a NEP-only environment).

NEP models are evaluated by GPUMD, an external program, so an environment set
up only for NEP (requirements/requirements-nep.txt) has no torch. The app
still has torch housekeeping calls (torch.set_num_threads, default dtype,
cuda.is_available) in shared code. When torch is NOT installed, a do-nothing
stand-in is registered under the name ``torch`` so those calls are no-ops;
no model is ever evaluated with it. When torch is installed nothing changes.
"""
import importlib.util
import sys
import types


class _NoTorch:
    def __call__(self, *args, **kwargs):
        return self

    def __getattr__(self, name):
        return self

    def __bool__(self):
        return False

    def __iter__(self):
        return iter(())

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _NoTorchModule(types.ModuleType):
    float32 = "float32"
    float64 = "float64"
    __version__ = "0 (not installed)"
    IS_STUB = True

    # Real (empty) classes for the names other libraries test with issubclass /
    # isinstance: scipy, through array-api-compat, asks issubclass(x, torch.Tensor)
    # whenever "torch" is in sys.modules, and a non-class there raises TypeError
    # (GRACE, a TensorFlow model, failed with it in an environment without torch).
    class Tensor: pass
    class dtype: pass
    class device: pass
    class Size(tuple): pass
    class Generator: pass

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _NoTorch()


def install_torch_stub_if_missing():
    """Register the stand-in when torch cannot be found. Returns True if it did."""
    if "torch" in sys.modules or importlib.util.find_spec("torch") is not None:
        return False
    sys.modules["torch"] = _NoTorchModule("torch")
    return True


TORCH_IS_STUB = install_torch_stub_if_missing()
