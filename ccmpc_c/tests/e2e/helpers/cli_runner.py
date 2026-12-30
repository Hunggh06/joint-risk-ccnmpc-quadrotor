"""Cross-platform subprocess runners for C build, Pure-C executables, launchers, and MuJoCo bridge."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import subprocess

from .paths import (
    BUILD_DIR,
    C_ROOT,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    SCRIPTS_DIR,
    VENV_PYTHON,
    resolve_launcher_script,
    resolve_sim_exe,
)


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
    """Build all Pure-C targets using build.bat on Windows or make/cmake on POSIX."""
    if os.name == "nt":
        cmd = ["cmd.exe", "/c", "build.bat"]
        return _run_subprocess(cmd, cwd=C_ROOT, timeout_s=timeout_s)
    if shutil.which("make"):
        return _run_subprocess(["make", "-j2"], cwd=C_ROOT, timeout_s=timeout_s)
    cfg_res = _run_subprocess(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release"], cwd=C_ROOT, timeout_s=timeout_s)
    if cfg_res.returncode != 0:
        return cfg_res
    return _run_subprocess(["cmake", "--build", "build", "--config", "Release"], cwd=C_ROOT, timeout_s=timeout_s)


def run_pure_c_sim(
    exe_name: str,
    mode: str | None = None,
    out_csv: Path | None = None,
    extra_args: list[str] | None = None,
    create_parent: bool = True,
    timeout_s: float = 90.0,
) -> CliResult:
    """Execute a compiled Pure-C simulator binary inside BUILD_DIR."""
    exe_path = resolve_sim_exe(exe_name, BUILD_DIR)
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
    """Execute run_c_sim.bat (Windows) or run_c_sim.sh (POSIX) with given arguments."""
    script_path = resolve_launcher_script("run_c_sim", C_ROOT)
    if not script_path.exists():
        raise FileNotFoundError(f"Launcher script not found: {script_path}")
    if os.name == "nt":
        cmd = ["cmd.exe", "/c", script_path.name, *(args or [])]
    else:
        cmd = ["bash", str(script_path), *(args or [])]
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
    """Execute run_c_mujoco_3d*.bat (Windows) or run_c_mujoco_3d*.sh (POSIX)."""
    script_path = resolve_launcher_script(bat_name, C_ROOT)
    if not script_path.exists():
        raise FileNotFoundError(f"Launcher script not found: {script_path}")
    if os.name == "nt":
        cmd = ["cmd.exe", "/c", script_path.name, *(args or [])]
    else:
        cmd = ["bash", str(script_path), *(args or [])]
    return _run_subprocess(
        cmd,
        cwd=C_ROOT,
        timeout_s=timeout_s,
        extra_env={
            "CCMPC_PYTHON": str(VENV_PYTHON),
            "PYTHONPATH": str(PROJECT_ROOT),
        },
    )
