"""Subprocess runners for build.bat, Pure-C executables, .bat launchers, and MuJoCo bridge."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import subprocess

from .paths import BUILD_DIR, C_ROOT, OUTPUTS_DIR, PROJECT_ROOT, SCRIPTS_DIR, VENV_PYTHON


@dataclass
class CliResult:
    returncode: int
    stdout: str
    stderr: str
    cmd: list[str]
    csv_paths: dict[str, Path] = field(default_factory=dict)


def snapshot_outputs_state() -> dict[str, tuple[int, int]]:
    """Capture {filename: (mtime_ns, size)} for ccmpc_c/outputs/."""
    if not OUTPUTS_DIR.exists():
        return {}
    snap: dict[str, tuple[int, int]] = {}
    for p in sorted(OUTPUTS_DIR.iterdir()):
        if p.is_file():
            st = p.stat()
            snap[p.name] = (st.st_mtime_ns, st.st_size)
    return snap


def _run_subprocess(
    cmd: list[str],
    cwd: Path,
    timeout_s: float,
    extra_env: dict[str, str] | None = None,
    csv_paths: dict[str, Path] | None = None,
) -> CliResult:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
    )
    return CliResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        cmd=cmd,
        csv_paths=csv_paths or {},
    )


def run_build_bat(timeout_s: float = 120.0) -> CliResult:
    """Execute ccmpc_c/build.bat cleanly in a subprocess."""
    cmd = ["cmd.exe", "/c", "build.bat"]
    return _run_subprocess(cmd, cwd=C_ROOT, timeout_s=timeout_s)


def run_pure_c_sim(
    exe_name: str,
    mode: str | None = None,
    out_csv: Path | None = None,
    extra_args: list[str] | None = None,
    create_parent: bool = True,
    timeout_s: float = 90.0,
) -> CliResult:
    """Execute a compiled Pure-C simulator binary inside BUILD_DIR."""
    exe_path = BUILD_DIR / exe_name
    if not exe_path.exists():
        raise FileNotFoundError(f"Executable not found: {exe_path}")
    cmd = [str(exe_path)]
    if mode is not None:
        cmd.extend(["--mode", mode])
    csv_map: dict[str, Path] = {}
    if out_csv is not None:
        if create_parent:
            out_csv.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--out", str(out_csv)])
        csv_map["main"] = out_csv
    if extra_args:
        cmd.extend(extra_args)
    return _run_subprocess(cmd, cwd=C_ROOT, timeout_s=timeout_s, csv_paths=csv_map)


def run_c_sim_bat(args: list[str] | None = None, timeout_s: float = 120.0) -> CliResult:
    """Execute ccmpc_c/run_c_sim.bat with given arguments."""
    bat_path = C_ROOT / "run_c_sim.bat"
    if not bat_path.exists():
        raise FileNotFoundError(f"Batch script not found: {bat_path}")
    cmd = ["cmd.exe", "/c", "run_c_sim.bat", *(args or [])]
    return _run_subprocess(cmd, cwd=C_ROOT, timeout_s=timeout_s)


def run_mujoco_bridge(
    mode: str = "optimized",
    duration_s: float = 55.0,
    headless: bool = True,
    csv_path: Path | None = None,
    csv_optimized: Path | None = None,
    csv_uniform: Path | None = None,
    config_path: Path | None = None,
    extra_args: list[str] | None = None,
    timeout_s: float = 180.0,
) -> CliResult:
    """Execute ccmpc_c/scripts/view_c_mujoco_3d.py with isolated temp CSV paths."""
    script_path = SCRIPTS_DIR / "view_c_mujoco_3d.py"
    cmd = [str(VENV_PYTHON), str(script_path)]
    if headless:
        cmd.append("--headless")
    cmd.extend(["--duration", str(duration_s), "--mode", mode])

    csv_map: dict[str, Path] = {}
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--csv", str(csv_path)])
        csv_map["main"] = csv_path
    if csv_optimized is not None:
        csv_optimized.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--csv-optimized", str(csv_optimized)])
        csv_map["optimized"] = csv_optimized
    if csv_uniform is not None:
        csv_uniform.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--csv-uniform", str(csv_uniform)])
        csv_map["uniform"] = csv_uniform
    if config_path is not None:
        cmd.extend(["--config", str(config_path)])
    if extra_args:
        cmd.extend(extra_args)

    return _run_subprocess(
        cmd,
        cwd=C_ROOT,
        timeout_s=timeout_s,
        extra_env={"PYTHONPATH": str(PROJECT_ROOT)},
        csv_paths=csv_map,
    )


def run_mujoco_bat(
    bat_name: str,
    args: list[str] | None = None,
    timeout_s: float = 120.0,
) -> CliResult:
    """Execute one of the ccmpc_c/run_c_mujoco_3d*.bat wrappers."""
    bat_path = C_ROOT / bat_name
    if not bat_path.exists():
        raise FileNotFoundError(f"Batch script not found: {bat_path}")
    cmd = ["cmd.exe", "/c", bat_name, *(args or [])]
    return _run_subprocess(cmd, cwd=C_ROOT, timeout_s=timeout_s)
