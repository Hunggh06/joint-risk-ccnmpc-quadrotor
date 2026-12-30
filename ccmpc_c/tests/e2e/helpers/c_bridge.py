"""Isolated ctypes bridge to C controller shared library across Windows, Linux, and macOS."""
from __future__ import annotations

import _ctypes
import ctypes
import gc
import importlib.util
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .oracles import K_SLOTS, N_CLR, N_OBS, NX
from .paths import BUILD_DIR, INCLUDE_DIR, SCRIPTS_DIR, ensure_project_root_on_sys_path, resolve_shared_lib


def _import_view_module():
    ensure_project_root_on_sys_path()
    view_path = SCRIPTS_DIR / "view_c_mujoco_3d.py"
    spec = importlib.util.spec_from_file_location("ccmpc_view_c_mujoco_3d", str(view_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {view_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_VIEW_MOD = _import_view_module()
CcmpcStepOutput = _VIEW_MOD.CcmpcStepOutput


def get_slot_deltas(out: Any) -> np.ndarray:
    """Compatibility getter for slot_delta / slot_delta_crit."""
    arr = getattr(out, "slot_delta", None)
    if arr is None:
        arr = getattr(out, "slot_delta_crit")
    return np.array([float(arr[i]) for i in range(K_SLOTS)], dtype=np.float64)


def get_n_voxels(out: Any) -> int:
    """Compatibility getter for n_voxels / n_voxels_confirmed."""
    if hasattr(out, "n_voxels"):
        return int(getattr(out, "n_voxels"))
    return int(getattr(out, "n_voxels_confirmed"))


def get_risk_mode(out: Any, fallback: int = 0) -> int:
    """Compatibility getter for risk_mode on CcmpcStepOutput."""
    if hasattr(out, "risk_mode"):
        return int(getattr(out, "risk_mode"))
    return int(fallback)


def get_slot_actual_risk(out: Any) -> np.ndarray | None:
    """Return slot_actual_risk[10] if exported by CcmpcStepOutput, else None."""
    if hasattr(out, "slot_actual_risk"):
        arr = getattr(out, "slot_actual_risk")
        return np.array([float(arr[i]) for i in range(K_SLOTS)], dtype=np.float64)
    return None


def get_min_clearance_field(out: Any) -> float | None:
    """Return min_clearance_m if exported directly on CcmpcStepOutput, else None."""
    if hasattr(out, "min_clearance_m"):
        return float(getattr(out, "min_clearance_m"))
    return None


def detect_ccmpc_api_contract(header_path: Path | None = None) -> dict[str, Any]:
    """Inspect ccmpc_api.h to detect ccmpc_step arity (4 vs 5 args) and optional symbols."""
    hdr = header_path or (INCLUDE_DIR / "ccmpc_api.h")
    text = hdr.read_text(encoding="utf-8")
    # Strip C comments
    text_no_cmt = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text_no_cmt = re.sub(r"//.*", "", text_no_cmt)

    step_arity = 4
    m_step = re.search(r"ccmpc_step\s*\(([^;]*?)\)\s*;", text_no_cmt, flags=re.S)
    if m_step:
        params = [p.strip() for p in m_step.group(1).split(",") if p.strip()]
        if len(params) >= 5 or "dt_plant" in m_step.group(1):
            step_arity = 5
        else:
            step_arity = len(params)

    has_get_goal = bool(re.search(r"\bccmpc_get_goal\s*\(", text_no_cmt))
    return {
        "step_arity": step_arity,
        "has_get_goal": has_get_goal,
    }


def _c_double_ptr(arr: np.ndarray | None):
    if arr is None:
        return None
    buf = np.ascontiguousarray(arr, dtype=np.float64)
    return buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), buf


class CcmpcDll:
    """Isolated ctypes wrapper copying the compiled shared library into a temp dir.

    Prevents Windows file-locking on the build artifact and unloads cleanly on close.
    """

    def __init__(self, dll_path: Path | None = None):
        src_dll = dll_path or resolve_shared_lib(BUILD_DIR)
        if not src_dll.exists():
            raise FileNotFoundError(f"Missing shared library: {src_dll}")
        self.source_dll = src_dll
        self.contract = detect_ccmpc_api_contract()
        self.step_arity: int = int(self.contract["step_arity"])

        self._temp_dir = tempfile.TemporaryDirectory(prefix="ccmpc_dll_")
        self.copied_dll = Path(self._temp_dir.name) / src_dll.name
        shutil.copy2(src_dll, self.copied_dll)

        self.lib: ctypes.CDLL | None = ctypes.CDLL(str(self.copied_dll))
        self._handle: int = int(self.lib._handle)
        self._bind_signatures(self.lib)

    def _bind_signatures(self, lib: ctypes.CDLL) -> None:
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        lib.ccmpc_now_ms.restype = ctypes.c_double
        lib.ccmpc_now_ms.argtypes = []

        lib.ccmpc_create.restype = ctypes.c_void_p
        lib.ccmpc_create.argtypes = []

        lib.ccmpc_destroy.restype = None
        lib.ccmpc_destroy.argtypes = [ctypes.c_void_p]

        lib.ccmpc_set_risk_mode.restype = None
        lib.ccmpc_set_risk_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]

        lib.ccmpc_get_risk_mode.restype = ctypes.c_int
        lib.ccmpc_get_risk_mode.argtypes = [ctypes.c_void_p]

        lib.ccmpc_reset.restype = None
        lib.ccmpc_reset.argtypes = [ctypes.c_void_p, c_dbl_p, c_dbl_p]

        lib.ccmpc_step.restype = None
        if self.step_arity == 5:
            lib.ccmpc_step.argtypes = [
                ctypes.c_void_p,
                c_dbl_p,
                c_dbl_p,
                ctypes.c_double,
                ctypes.POINTER(CcmpcStepOutput),
            ]
        else:
            lib.ccmpc_step.argtypes = [
                ctypes.c_void_p,
                c_dbl_p,
                c_dbl_p,
                ctypes.POINTER(CcmpcStepOutput),
            ]

        lib.ccmpc_get_obs_pos.restype = None
        lib.ccmpc_get_obs_pos.argtypes = [ctypes.c_double, c_dbl_p]

        lib.ccmpc_get_obs_specs.restype = None
        lib.ccmpc_get_obs_specs.argtypes = [c_dbl_p, c_dbl_p]

        lib.ccmpc_get_clearance.restype = None
        lib.ccmpc_get_clearance.argtypes = [c_dbl_p, ctypes.c_double, c_dbl_p, c_dbl_p]

        if hasattr(lib, "ccmpc_get_goal"):
            lib.ccmpc_get_goal.restype = None
            lib.ccmpc_get_goal.argtypes = [c_dbl_p]

    def __enter__(self) -> "CcmpcDll":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self.lib is not None:
            handle = self._handle
            self.lib = None
            gc.collect()
            if os.name == "nt" and hasattr(_ctypes, "FreeLibrary"):
                try:
                    _ctypes.FreeLibrary(handle)
                except OSError:
                    pass
        if self._temp_dir is not None:
            try:
                self._temp_dir.cleanup()
            except OSError:
                pass
            self._temp_dir = None

    # Public API wrappers
    def now_ms(self) -> float:
        assert self.lib is not None
        return float(self.lib.ccmpc_now_ms())

    def create(self) -> int | None:
        assert self.lib is not None
        return self.lib.ccmpc_create()

    def destroy(self, ctrl: int | None) -> None:
        assert self.lib is not None
        self.lib.ccmpc_destroy(ctrl)

    def set_risk_mode(self, ctrl: int | None, risk_mode: int) -> None:
        assert self.lib is not None
        self.lib.ccmpc_set_risk_mode(ctrl, int(risk_mode))

    def get_risk_mode(self, ctrl: int | None) -> int:
        assert self.lib is not None
        return int(self.lib.ccmpc_get_risk_mode(ctrl))

    def reset(
        self,
        ctrl: int | None,
        x0_13: np.ndarray | None,
        obs0_20x3: np.ndarray | None,
    ) -> None:
        assert self.lib is not None
        if x0_13 is not None:
            x_buf = np.ascontiguousarray(x0_13, dtype=np.float64).reshape(NX)
            x_ptr = x_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        else:
            x_buf, x_ptr = None, None
        if obs0_20x3 is not None:
            o_buf = np.ascontiguousarray(obs0_20x3, dtype=np.float64).reshape(N_OBS, 3)
            o_ptr = o_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        else:
            o_buf, o_ptr = None, None
        self.lib.ccmpc_reset(ctrl, x_ptr, o_ptr)

    def step(
        self,
        ctrl: int | None,
        x_true_13: np.ndarray | None,
        obs_pos_true_20x3: np.ndarray | None,
        out: CcmpcStepOutput | None = None,
        dt_plant: float = 0.05,
    ) -> CcmpcStepOutput:
        assert self.lib is not None
        out_obj = out if out is not None else CcmpcStepOutput()
        self.step_raw(ctrl, x_true_13, obs_pos_true_20x3, ctypes.byref(out_obj), dt_plant=dt_plant)
        return out_obj

    def step_raw(
        self,
        ctrl: int | None,
        x_true_13: np.ndarray | None,
        obs_pos_true_20x3: np.ndarray | None,
        out_ptr: Any,
        dt_plant: float = 0.05,
    ) -> None:
        assert self.lib is not None
        if x_true_13 is not None:
            x_buf = np.ascontiguousarray(x_true_13, dtype=np.float64).reshape(NX)
            x_ptr = x_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        else:
            x_buf, x_ptr = None, None
        if obs_pos_true_20x3 is not None:
            o_buf = np.ascontiguousarray(obs_pos_true_20x3, dtype=np.float64).reshape(N_OBS, 3)
            o_ptr = o_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        else:
            o_buf, o_ptr = None, None

        if self.step_arity == 5:
            self.lib.ccmpc_step(ctrl, x_ptr, o_ptr, float(dt_plant), out_ptr)
        else:
            self.lib.ccmpc_step(ctrl, x_ptr, o_ptr, out_ptr)

    def get_obs_pos(self, t: float) -> np.ndarray:
        assert self.lib is not None
        buf = np.zeros((N_OBS, 3), dtype=np.float64)
        self.lib.ccmpc_get_obs_pos(
            float(t),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return buf

    def get_obs_pos_raw(self, t: float, buf_or_none: np.ndarray | None) -> None:
        assert self.lib is not None
        ptr = (
            np.ascontiguousarray(buf_or_none, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if buf_or_none is not None
            else None
        )
        self.lib.ccmpc_get_obs_pos(float(t), ptr)

    def get_obs_specs(self) -> tuple[np.ndarray, np.ndarray]:
        assert self.lib is not None
        sz = np.zeros((N_OBS, 3), dtype=np.float64)
        yaw = np.zeros(N_OBS, dtype=np.float64)
        self.lib.ccmpc_get_obs_specs(
            sz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            yaw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return sz, yaw

    def get_obs_specs_raw(
        self,
        sz_or_none: np.ndarray | None,
        yaw_or_none: np.ndarray | None,
    ) -> None:
        assert self.lib is not None
        sz_ptr = (
            sz_or_none.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if sz_or_none is not None
            else None
        )
        yaw_ptr = (
            yaw_or_none.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if yaw_or_none is not None
            else None
        )
        self.lib.ccmpc_get_obs_specs(sz_ptr, yaw_ptr)

    def get_clearance(self, pos_3: np.ndarray, t: float) -> tuple[np.ndarray, float]:
        assert self.lib is not None
        p_buf = np.ascontiguousarray(pos_3, dtype=np.float64).reshape(3)
        c_vec = np.zeros(N_CLR, dtype=np.float64)
        min_clr = ctypes.c_double(0.0)
        self.lib.ccmpc_get_clearance(
            p_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(t),
            c_vec.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(min_clr),
        )
        return c_vec, float(min_clr.value)

    def get_clearance_raw(
        self,
        pos_or_none: np.ndarray | None,
        t: float,
        c_vec_or_none: np.ndarray | None,
        min_clr_or_none: ctypes.c_double | None,
    ) -> None:
        assert self.lib is not None
        p_ptr = (
            np.ascontiguousarray(pos_or_none, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if pos_or_none is not None
            else None
        )
        c_ptr = (
            c_vec_or_none.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if c_vec_or_none is not None
            else None
        )
        m_ptr = ctypes.byref(min_clr_or_none) if min_clr_or_none is not None else None
        self.lib.ccmpc_get_clearance(p_ptr, float(t), c_ptr, m_ptr)

    def get_goal(self) -> np.ndarray | None:
        assert self.lib is not None
        if not hasattr(self.lib, "ccmpc_get_goal"):
            return None
        buf = np.zeros(7, dtype=np.float64)
        self.lib.ccmpc_get_goal(buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return buf
