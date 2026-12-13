"""Tier 0: Pure-Python self-tests verifying oracles.py and telemetry.py (no C binary deps)."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from .helpers import oracles, paths, telemetry
else:
    import sys
    _E2E_DIR = str(Path(__file__).resolve().parent)
    if _E2E_DIR not in sys.path:
        sys.path.insert(0, _E2E_DIR)
    from helpers import oracles, paths, telemetry


@unittest.skipUnless(paths.tier_enabled("t0"), "T0 disabled by CCMPC_E2E_TIERS")
class TestT0OracleSelfTest(unittest.TestCase):
    def test_t0_01_fov_5face_lateral_and_vertical_boundaries(self) -> None:
        p_mav = np.array([0.0, 0.0, 0.0])
        q_id = np.array([1.0, 0.0, 0.0, 0.0])  # facing +X (FLU)

        # Geometric 87-deg lateral cone edge -> strictly inside by -apex_tol (-0.06)
        th = math.tan(math.radians(43.5))
        res_lat_in = oracles.fov_face_residuals([1.0, th, 0.0], p_mav, q_id)
        self.assertAlmostEqual(res_lat_in[0], -0.06, places=12)
        self.assertLess(res_lat_in[1], 0.0)

        # Exact zero-violation lateral wall shifted outward by apex_tol / cos(43.5 deg)
        y_wall = th + 0.06 / math.cos(math.radians(43.5))
        res_lat_wall = oracles.fov_face_residuals([1.0, y_wall, 0.0], p_mav, q_id)
        self.assertAlmostEqual(res_lat_wall[0], 0.0, places=12)
        self.assertAlmostEqual(oracles.fov_max_violation([1.0, y_wall, 0.0], p_mav, q_id), 0.0, places=12)
        self.assertGreater(oracles.fov_max_violation([1.0, y_wall + 0.001, 0.0], p_mav, q_id), 5e-4)

        # Geometric 58-deg vertical cone edge -> -0.06; shifted wall -> 0.0
        tv = math.tan(math.radians(29.0))
        res_ver_in = oracles.fov_face_residuals([1.0, 0.0, -tv], p_mav, q_id)
        self.assertAlmostEqual(res_ver_in[3], -0.06, places=12)
        z_wall = tv + 0.06 / math.cos(math.radians(29.0))
        res_ver_wall = oracles.fov_face_residuals([1.0, 0.0, z_wall], p_mav, q_id)
        self.assertAlmostEqual(res_ver_wall[2], 0.0, places=12)

    def test_t0_02_fov_far_plane_behind_apex_and_yaw_rotation(self) -> None:
        p_mav = np.array([0.0, 0.0, 0.0])
        q_id = np.array([1.0, 0.0, 0.0, 0.0])

        # Far plane at 3.0 m
        res_far = oracles.fov_face_residuals([3.0, 0.0, 0.0], p_mav, q_id)
        self.assertAlmostEqual(res_far[4], 0.0, places=12)
        self.assertAlmostEqual(oracles.fov_max_violation([3.05, 0.0, 0.0], p_mav, q_id), 0.05, places=12)

        # Behind-apex points
        self.assertAlmostEqual(oracles.fov_max_violation([-0.05, 0.0, 0.0], p_mav, q_id), 0.0, places=12)
        x_crit = -0.06 / math.sin(math.radians(43.5))
        self.assertAlmostEqual(oracles.fov_face_residuals([x_crit, 0.0, 0.0], p_mav, q_id)[0], 0.0, places=12)
        self.assertGreater(oracles.fov_max_violation([-0.20, 0.0, 0.0], p_mav, q_id), 0.07)

        # Rotated +90 deg yaw: body +X aligns with world +Y
        q_yaw90 = oracles.euler_to_quat_wxyz(0.0, 0.0, math.pi / 2.0)
        self.assertAlmostEqual(oracles.fov_max_violation([0.0, 2.5, 0.0], p_mav, q_yaw90), 0.0, places=12)
        self.assertGreater(oracles.fov_max_violation([1.5, 0.0, 0.0], p_mav, q_yaw90), 0.5)

    def test_t0_03_obb_clearance_rotated_o12_and_corridor_walls(self) -> None:
        # O12 center (0.0, 15.85, 1.30), size (0.54, 0.54, 2.60), yaw=45 deg
        c_center, m_center = oracles.obb_corridor_clearance([0.0, 15.85, 1.30], 0.0)
        self.assertAlmostEqual(c_center[11], -0.27 - 0.06, places=12)
        self.assertAlmostEqual(m_center, -0.33, places=12)

        # Rotated 45 deg: corner extends to 0.27*sqrt(2) along world +X
        corner_x = 0.27 * math.sqrt(2.0)
        c_corner, _ = oracles.obb_corridor_clearance([corner_x, 15.85, 1.30], 0.0)
        self.assertAlmostEqual(c_corner[11], -0.06, places=12)

        # Corridor floor z=0.06 and ceiling z=2.74 and right wall x=1.94
        c_floor, _ = oracles.obb_corridor_clearance([0.0, -0.8, 0.06], 0.0)
        self.assertAlmostEqual(c_floor[24], 0.0, places=12)
        c_ceil, _ = oracles.obb_corridor_clearance([0.0, -0.8, 2.74], 0.0)
        self.assertAlmostEqual(c_ceil[25], 0.0, places=12)
        c_xwall, _ = oracles.obb_corridor_clearance([1.94, 0.0, 1.25], 0.0)
        self.assertAlmostEqual(c_xwall[21], 0.0, places=12)

    def test_t0_04_dynamic_sinusoidal_peak_times(self) -> None:
        pos0 = oracles.obs_positions_at(0.0)
        self.assertEqual(pos0.shape, (20, 3))
        # O15 has phase pi/2 -> x(0) = -0.20 + 0.85 = +0.65
        self.assertAlmostEqual(pos0[14, 0], 0.65, places=12)
        for obs_name, (idx, t_peak, axis, expected_val) in oracles.DYNAMIC_PEAK_TIMES.items():
            pos_t = oracles.obs_positions_at(t_peak)
            self.assertAlmostEqual(pos_t[idx, axis], expected_val, places=12, msg=f"Peak mismatch for {obs_name}")

    def test_t0_05_risk_cdf_and_invcdf_identities(self) -> None:
        for sigma_w in (0.05, 0.15, 0.35):
            for delta in (1e-6, 5e-4, 0.01, 0.05):
                r_safe = oracles.r_safe_from_delta(delta, sigma_w)
                p_req = oracles.required_risk_prob(r_safe, sigma_w)
                self.assertAlmostEqual(p_req, delta, delta=1e-10)
        self.assertAlmostEqual(oracles.r_safe_from_delta(5e-4, 1.0) - 1.0, 3.2905267314919255, places=6)

    def test_t0_06_trajectory_fov_and_csv_parser(self) -> None:
        q90 = oracles.euler_to_quat_wxyz(0.0, 0.0, math.pi / 2.0)
        pos = np.array([[0.0, 0.0, 1.25], [0.0, 0.10, 1.25], [0.0, 0.20, 1.25]])
        quats = np.tile(q90, (3, 1))
        viols = oracles.trajectory_fov_violations(pos, quats)
        np.testing.assert_allclose(viols, [0.0, 0.0], atol=1e-12)

        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "sample.csv"
            header = ",".join(telemetry.EXPECTED_CSV_COLUMNS)
            row_opt_1 = "0.000,0,0,1.25,0,0,0,0.64,28.8,0.02,0.0,1.0,1,0.000001,0.004,1.5,0.004,1.2,0,20,0.01,0.000"
            row_opt_2 = "0.050,0,0.1,1.25,0,1.0,0,0.60,28.7,0.03,0.01,1.1,1,0.000010,0.008,1.6,0.008,1.3,0,20,0.02,0.001"
            csv_p.write_text("\n".join([header, row_opt_1, row_opt_2]) + "\n", encoding="utf-8")
            data = telemetry.load_csv_telemetry(csv_p)
            self.assertEqual(telemetry.validate_csv_schema(data, expected_rows=2), [])
            self.assertEqual(telemetry.validate_known_obstacles_csv(data), [])
            self.assertEqual(telemetry.validate_optimized_risk_csv(data), [])

            csv_partial_zero = Path(tmp) / "partial_zero.csv"
            row_zero_dmin = "0.050,0,0.1,1.25,0,1.0,0,0.60,28.7,0.03,0.01,1.1,1,0.0,0.008,1.6,0.008,1.3,0,20,0.02,0.001"
            csv_partial_zero.write_text("\n".join([header, row_opt_1, row_zero_dmin]) + "\n", encoding="utf-8")
            data_pz = telemetry.load_csv_telemetry(csv_partial_zero)
            self.assertGreater(len(telemetry.validate_optimized_risk_csv(data_pz)), 0)


if __name__ == "__main__":
    unittest.main()
