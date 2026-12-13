# Dự án CC-NMPC 13 Trạng Thái (Pure C) — Dual-Mode (`optimized` / `uniform`) + Known Obstacles + 5-Face FOV + SMC

Thư mục này là bản cài đặt **thuần C (C89/C99)** của bộ điều khiển CC-NMPC 13 trạng thái, không phụ thuộc MATLAB hay CasADi/IPOPT khi chạy, hỗ trợ cả trình mô phỏng Pure-C độc lập và cầu nối `ccmpc_controller.dll` điều khiển trực tiếp vật lý **MuJoCo 3D**:

- **Động lực học Quadrotor 13 trạng thái (`quad_dynamics.c`)**: vị trí (3), vận tốc (3), quaternion (4), vận tốc góc (3) với tích phân RK4 và Jacobian giải tích 13×13.
- **Môi trường hành lang 3D & 20 vật cản biết trước (`env_corridor.c`)**:
  - `20` vật cản hộp xoay (`O1–O20`, gồm 5 vật cản động `O5, O6, O11, O15, O18`), tính khoảng cách có dấu OBB và vector khoảng hở `26` thành phần (20 vật cản + 6 mặt tường hành lang).
  - Toàn bộ vị trí và kích thước/góc xoay của 20 vật cản được biết ngay từ `t = 0` (không còn đo chiều sâu 48×36, voxel carving hay OCBE clustering).
- **Ước lượng trạng thái & theo dõi vật cản (`fov_depth_kf.c`, `horizon_cov.c`)**:
  - Bộ lọc ESEKF sai số 12 chiều trên nhóm Lie `SO(3)` cho Quadrotor + bộ lọc Kalman 6D cho `20` vật cản biết trước.
  - Lan truyền hiệp phương sai trên đường chân trời `N = 20` (`dt = 0.05 s`, mô phỏng `55.0 s` = `1101` bước), chọn Top-`K = 10` slot gần nhất, chiếu làm trắng theo hướng xoay $S_i = R_{wo}\operatorname{diag}(1/(a_j+r))R_{wo}^T$.
- **Hai chế độ phân bổ rủi ro & ràng buộc FOV 5 mặt (`joint_nmpc.c`)**:
  - `optimized` (`CCMPC_RISK_MODE_OPTIMIZED = 0`): Tối ưu đồng thời `(U, delta)` theo công thức nhánh Python (`fov_full` / `joint_optimized`) trong vòng lặp RK4-Adjoint Projected Gradient, ràng buộc xác suất mượt $P_{\text{req}}(d_w, \sigma_w) - \delta_{k,s} \le \varepsilon_{k,s}$, ngân sách Boole $\sum_{k,s} \delta_{k,s} \le 0.10$, miền $\delta \in [10^{-6}, 0.05]$, và chính quy hóa $2.0 \sum \delta_{k,s}^2$.
  - `uniform` (`CCMPC_RISK_MODE_UNIFORM = 1`): Cố định rủi ro đều $\delta_{k,s} = 0.10 / (20 \times 10) = 0.000500$ với cận thắt $\Phi^{-1}(1 - \delta_{k,s})$.
  - **Ràng buộc FOV 5 mặt gắn cố định thân drone (FLU)**: 4 mặt bên (`hfov = 87°`, `vfov = 58°`, `apex_tol = 0.06 m`) + mặt xa (`max_range = 3.0 m`), giữ quỹ đạo nằm trong trường nhìn suốt chuyến bay.
- **Bộ bám trượt SMC (`smc_tracker.c`)**: bộ bám trượt quaternion `SO(3)` xuất lệnh lực đẩy & mô-men `u_cmd[4]`.

## Cấu trúc thư mục
- `include/`: các file header C (`ccmpc_types.h`, `quad_dynamics.h`, `env_corridor.h`, `fov_depth_kf.h`, `horizon_cov.h`, `joint_nmpc.h`, `smc_tracker.h`, `ccmpc_api.h`)
- `src/`: mã nguồn `.c` và `main.c`
- `scripts/view_c_mujoco_3d.py`: cầu nối gọi `build/ccmpc_controller.dll` qua `ctypes` để điều khiển vật lý MuJoCo 3D (`--mode optimized|uniform|both`)
- `tests/e2e/`: bộ kiểm thử E2E hộp đen theo yêu cầu (Tiers 0–4)
- `build.bat`, `CMakeLists.txt`, `Makefile`, `run_c_sim.bat`, `run_c_mujoco_3d.bat`, `run_c_mujoco_3d_optimized.bat`, `run_c_mujoco_3d_uniform.bat`

## Cách biên dịch & chạy
1. **Biên dịch tự động** (tự tìm `gcc`, `clang`, `cl`, hoặc `lcc64` đi kèm MATLAB; lưu ý `lcc64` dùng cờ `-Zp8 -DNDEBUG -noregistrylookup` không bật `-O`):
   ```bat
   build.bat
   ```
   Tạo ra trong `build\`:
   - `ccmpc_sim_optimized.exe` (mặc định `optimized`, xuất `outputs\ccmpc_c_optimized_telemetry.csv`)
   - `ccmpc_sim_uniform.exe` (mặc định `uniform`, xuất `outputs\ccmpc_c_uniform_telemetry.csv`)
   - `ccmpc_sim.exe` (bản sao của `ccmpc_sim_optimized.exe`)
   - `ccmpc_controller.dll` & `ccmpc_controller.def` (thư viện động C API: `ccmpc_create`, `ccmpc_reset`, `ccmpc_step`, `ccmpc_set_risk_mode`, `ccmpc_get_risk_mode`, `ccmpc_get_obs_pos`, `ccmpc_get_obs_specs`, `ccmpc_get_clearance`, `ccmpc_get_goal`, `ccmpc_now_ms`, `ccmpc_destroy`)

2. **Chạy mô phỏng thuần C (`55.0 s`, `1101` bước)**:
   - Chạy cả 2 chế độ: `run_c_sim.bat` (hoặc thêm `--no-pause`)
   - Chạy từng chế độ: `run_c_sim.bat --no-pause --mode optimized` hoặc `build\ccmpc_sim_optimized.exe --mode optimized --out <path> --duration 55.0`

3. **Chạy C-DLL + MuJoCo 3D**:
   - Song song 2 chế độ (`optimized` vs `uniform`): `run_c_mujoco_3d.bat` (thêm `--headless` để chạy không GUI)
   - Riêng chế độ `optimized`: `run_c_mujoco_3d_optimized.bat`
   - Riêng chế độ `uniform`: `run_c_mujoco_3d_uniform.bat`

4. **Chạy bộ kiểm thử E2E** (từ thư mục gốc repo):
   ```bat
   .venv\Scripts\python.exe -m unittest discover -s ccmpc_c/tests/e2e -p "test_*.py" -v
   ```
