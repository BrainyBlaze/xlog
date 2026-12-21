import ctypes
from typing import Any

from pyxlog._kernel_paths import configure_kernel_search_path
from pyxlog.autograd import (
    SemiringAnnealingSchedule,
    SemiringCircuitLayer,
    parse_semiring_spec,
)

configure_kernel_search_path()

try:
    import pyxlog._native as _native
    from pyxlog._native import *  # noqa: F403
except ModuleNotFoundError as exc:
    if exc.name != "pyxlog._native":
        raise
    _native = None

_NATIVE_AVAILABLE = _native is not None
if _native is not None:
    __doc__ = _native.__doc__
    __all__ = list(_native.__all__)
else:
    __doc__ = "pyxlog pure-Python helpers"
    __all__ = ["RelationEvidence", "RelationMetadataError"]

    class RelationMetadataError(ValueError):
        """Relation metadata error type retained for source-only imports."""

    class RelationEvidence:
        """Opaque native evidence type retained for source-only imports."""

        def __new__(cls, *_args: Any, **_kwargs: Any) -> "RelationEvidence":
            raise RuntimeError("pyxlog._native is not available")

    class _NativeUnavailableIlpProgramFactory:
        @staticmethod
        def compile(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("pyxlog._native is not available")

    IlpProgramFactory = _NativeUnavailableIlpProgramFactory


_DLPACK_CAPSULE_NAME = b"dltensor"
_K_DLCUDA = 2


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    _fields_ = [
        ("dl_tensor", _DLTensor),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    ]


_pycapsule_is_valid = ctypes.pythonapi.PyCapsule_IsValid
_pycapsule_is_valid.argtypes = [ctypes.py_object, ctypes.c_char_p]
_pycapsule_is_valid.restype = ctypes.c_int
_pycapsule_get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
_pycapsule_get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_pycapsule_get_pointer.restype = ctypes.c_void_p


def _dlpack_is_cuda_fallback(capsule: Any) -> bool:
    if _pycapsule_is_valid(capsule, _DLPACK_CAPSULE_NAME) == 0:
        raise ValueError("Expected a DLPack capsule (dltensor)")
    ptr = _pycapsule_get_pointer(capsule, _DLPACK_CAPSULE_NAME)
    if ptr is None:
        raise RuntimeError("Failed to get DLPack pointer")
    managed = ctypes.cast(ptr, ctypes.POINTER(_DLManagedTensor)).contents
    return int(managed.dl_tensor.device.device_type) == _K_DLCUDA


if not _NATIVE_AVAILABLE:
    dlpack_is_cuda = _dlpack_is_cuda_fallback
    __all__.append("dlpack_is_cuda")


__all__ += ["SemiringAnnealingSchedule", "SemiringCircuitLayer", "parse_semiring_spec"]
