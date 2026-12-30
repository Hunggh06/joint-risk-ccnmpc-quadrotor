"""Workspace paths and cross-platform binary/launcher resolution for E2E tests."""
from __future__ import annotations

import os
import sys
from pathlib import Path

E2E_ROOT: Path = Path(__file__).resolve().parents[1]
C_ROOT: Path = E2E_ROOT.parents[1]
PROJECT_ROOT: Path = C_ROOT.parent


def _detect_venv_python() -> Path:
    candidates = (
        [PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"]
        if os.name == "nt"
        else [PROJECT_ROOT / ".venv" / "bin" / "python", PROJECT_ROOT / ".venv" / "bin" / "python3"]
    )
    for cand in candidates:
        if cand.exists():
            return cand
    return Path(sys.executable)


VENV_PYTHON: Path = _detect_venv_python()

BUILD_DIR: Path = C_ROOT / "build"
INCLUDE_DIR: Path = C_ROOT / "include"
OUTPUTS_DIR: Path = C_ROOT / "outputs"
PUBLISHED_DATA_DIR: Path = PROJECT_ROOT / "benchmarks" / "published_v1.0.0"
SCRIPTS_DIR: Path = C_ROOT / "scripts"
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config" / "scenarios" / "fov_corridor_20obs_ira_smc.yaml"


def resolve_shared_lib(build_dir: Path = BUILD_DIR) -> Path:
    """Resolve compiled controller shared library across Windows, Linux, and macOS."""
    if sys.platform == "win32":
        names = ("ccmpc_controller.dll", "libccmpc_controller.dll")
    elif sys.platform == "darwin":
        names = ("libccmpc_controller.dylib", "ccmpc_controller.dylib", "libccmpc_controller.so", "ccmpc_controller.so")
    else:
        names = ("libccmpc_controller.so", "ccmpc_controller.so", "libccmpc_controller.dylib", "ccmpc_controller.dll")
    for sub in (build_dir, build_dir / "Release"):
        for name in names:
            cand = sub / name
            if cand.exists():
                return cand
    return build_dir / names[0]


def resolve_sim_exe(name_or_stem: str, build_dir: Path = BUILD_DIR) -> Path:
    """Resolve Pure-C simulator binary across Windows (.exe) and POSIX (no suffix)."""
    stem = name_or_stem[:-4] if name_or_stem.lower().endswith(".exe") else name_or_stem
    names = (f"{stem}.exe", stem) if os.name == "nt" else (stem, f"{stem}.exe")
    for sub in (build_dir, build_dir / "Release"):
        for name in names:
            cand = sub / name
            if cand.exists():
                return cand
    return build_dir / names[0]


def resolve_launcher_script(name_or_stem: str, c_root: Path = C_ROOT) -> Path:
    """Resolve platform launcher script (.bat on Windows, .sh on POSIX)."""
    stem = name_or_stem
    for ext in (".bat", ".sh"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    ext = ".bat" if os.name == "nt" else ".sh"
    return c_root / f"{stem}{ext}"


def ensure_project_root_on_sys_path() -> None:
    """Ensure PROJECT_ROOT is importable when tests run from ccmpc_c/ or repo root."""
    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


_TIER_ALIASES: dict[str, set[str]] = {
    "t0": {"t0", "tier0", "0", "oracle", "oracles"},
    "t1": {"t1", "tier1", "1", "features"},
    "t2": {"t2", "tier2", "2", "boundaries"},
    "t3": {"t3", "tier3", "3", "combinations"},
    "t4": {"t4", "tier4", "4", "scenarios"},
}


def tier_enabled(tier_name: str) -> bool:
    """Return True if the requested tier is enabled by CCMPC_E2E_TIERS (default: all)."""
    raw = os.environ.get("CCMPC_E2E_TIERS", "all").strip().lower()
    if not raw or raw in {"all", "*"}:
        return True
    tokens = {tok.strip().lower() for tok in raw.replace(";", ",").split(",") if tok.strip()}
    key = tier_name.strip().lower()
    aliases = _TIER_ALIASES.get(key, {key})
    return bool(tokens & aliases)


def skip_build_enabled() -> bool:
    """Return True if CCMPC_E2E_SKIP_BUILD=1 (skips running build step in T1-F7-01 only)."""
    return os.environ.get("CCMPC_E2E_SKIP_BUILD", "").strip() == "1"
