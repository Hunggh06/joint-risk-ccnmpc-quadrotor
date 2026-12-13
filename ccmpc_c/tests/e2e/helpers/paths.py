"""Workspace paths and environment-based tier/build toggles for E2E tests."""
from __future__ import annotations

import os
import sys
from pathlib import Path

E2E_ROOT: Path = Path(__file__).resolve().parents[1]
C_ROOT: Path = E2E_ROOT.parents[1]
PROJECT_ROOT: Path = C_ROOT.parent

_CANDIDATE_VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
VENV_PYTHON: Path = _CANDIDATE_VENV_PYTHON if _CANDIDATE_VENV_PYTHON.exists() else Path(sys.executable)

BUILD_DIR: Path = C_ROOT / "build"
INCLUDE_DIR: Path = C_ROOT / "include"
OUTPUTS_DIR: Path = C_ROOT / "outputs"
SCRIPTS_DIR: Path = C_ROOT / "scripts"
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config" / "scenarios" / "fov_corridor_20obs_ira_smc.yaml"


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
    """Return True if CCMPC_E2E_SKIP_BUILD=1 (skips running build.bat in T1-F7-01 only)."""
    return os.environ.get("CCMPC_E2E_SKIP_BUILD", "").strip() == "1"
