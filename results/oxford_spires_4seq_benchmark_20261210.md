# Oxford Spires 全 4 序列离线 SLAM + 3DGS (Phase 1) 基准报告

- **日期**：2026-12-10
- **管线配置**：离线紧耦合 0.5 m NDT-Anchored 3DGS + Phase 1（SAM 3 天空/行人掩码 + 黑色天空透明约束 + Per-frame 3D Bilateral Grid + 仅地面 `PlanarAtlas` + `lidar_type: 4` 直读 Hesai QT64）
- **分辨率**：Alphasense `cam0` 前视鱼眼 `1440×1080` → 0.5× 去畸变 `720×540`
- **配置文件**：
  - 2024-05 / 2024-07 序列：`config/default_oxford_spires_gs.yaml`（2024-06-29 标定，`image_skip: 2`）
  - 2024-03 序列：`config/default_oxford_spires_mar2024_gs.yaml`（2024-03-19 标定，`image_skip: 3`）

---

## 1. 全 4 序列核心定量指标汇总

| 序列 | 时长 / KFs / 回环 | 视图数 (Train / Novel) | SAM 3 天空 / 含行人帧 | 最终高斯数 | 地面 PlanarAtlas (平面数 / 面积 / 纹理) | Train `FG_PSNR(Non-Sky)` | Novel `FG_PSNR(Non-Sky)` | Train / Novel `SSIM` | Train / Novel `LPIPS` | 终态深度 Loss (`dep`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2024-07-09-new-college-01`** | 200 s / 501 KFs / 1 回环 | 1,540 (308 / 1,232) | 8.0% / 472 帧 (0.23%) | 854,394 | 49 / 2,285 m² / 3344×3312 | **32.11 dB** | **28.74 dB** | 0.864 / 0.807 | 0.1296 / 0.1496 | 0.058 |
| **`2024-03-12-keble-college-03`** | 286 s / 777 KFs / 27 回环 | 1,885 (377 / 1,508) | 9.5% / 430 帧 (0.09%) | 1,078,193 | 116 / 3,631 m² / 4336×4016 | **31.14 dB** | **28.73 dB** | 0.863 / **0.833** | **0.1034 / 0.1154** | **0.036** |
| **`2024-03-13-observatory-quarter-02`** | 275 s / 712 KFs / 18 回环 | 1,814 (362 / 1,452) | 17.6% / 1,195 帧 (0.16%) | 1,320,075 | 75 / 2,736 m² / 3808×3696 | **30.55 dB** | **27.94 dB** | 0.779 / 0.729 | 0.1589 / 0.1749 | 0.065 |
| **`2024-05-20-bodleian-library-02`** | 499 s / 1,214 KFs / 1 回环 | 2,476 (495 / 1,981) | 11.6% / 2,037 帧 (0.26%) | 2,440,980 | 205 / 8,851 m² / 5376×4912 | **29.36 dB** | **26.72 dB** | 0.831 / 0.772 | 0.1321 / 0.1556 | 0.055 |
| **4 序列均值** | — | 1,929 (386 / 1,543) | 11.7% | 1.42M | 111 / 4,376 m² | **30.79 dB** | **28.03 dB** | 0.834 / 0.785 | 0.1310 / 0.1489 | 0.054 |

> **指标说明**：
> - `FG_PSNR(Non-Sky)` 衡量非天空前景区域的重建 PSNR；因 Phase 1 明确将天空像素约束渲染为纯黑 `(0, 0, 0)`，全图原始 `PSNR`（包含原图亮天空与渲染纯黑天空之间的像素差）随天空占比升高而自然下降（如 `observatory-quarter-02` 天空占比 17.6%，全图 PSNR 9.44/9.28 dB，但前景 `FG_PSNR` 达 30.55/27.94 dB），同样全图 `SSIM` 也会受纯黑天空占比影响。
> - 4 个序列的 3D Bilateral Grid 相对恒等变换平均绝对偏移均为 `0.0226–0.0254`，说明有效吸收了轻微自动曝光波动且未破坏主场景 SH 一致性。

---

## 2. 视觉抽检与核心观察

1. **全 4 序列 Novel View `FG_PSNR` 均达到 26.7–28.7 dB、均值 28.03 dB**：
   - `keble-college-03` 表现最为均衡：27 次回环将长庭院轨迹完全拉平，Novel `FG_PSNR = 28.73 dB`、`LPIPS = 0.1154`（4 序列最佳）、终态深度误差 `dep = 0.036`，维多利亚红砖立面纹路和屋顶轮廓锐利干净。
   - `bodleian-library-02` 为 8.3 分钟、近 9,000 m² 的历史街区大场景，且超过 82%（2,037/2,476）画面含大量游客/行人；借助 `DynamicPointFilter` + SAM 3 行人掩码，最终渲染中街道栏杆、石板路面和建筑立面均无行人鬼影，仍取得 Train `29.36 dB` / Novel `26.72 dB`。
   - `observatory-quarter-02` 天空占比最高（17.6%），纯黑天空约束（2 px 腐蚀 + `H×W` 归一化）使建筑天际线与树冠边界干净，无彩色漂浮物。
2. **漫游视频与资产输出完整**：
   - 4 个序列均已自动导出 `point_cloud.ply`、地面纹理化网格 `planar_atlas/`、全部测试视角渲染图 `render/` 及相机主光轴漫游视频 `tour.mp4`。

---

## 3. 输出目录索引

| 序列 | 输出目录 | 漫游视频 | 3DGS 点云 | 运行日志 |
| :--- | :--- | :--- | :--- | :--- |
| `new-college-01` | `results/oxford_spires_new_college_01/` | `results/oxford_spires_new_college_01/gs3d/tour.mp4` (22 MB) | `point_cloud.ply` (193 MB) | `results/oxford_spires_new_college_01_run.log` |
| `keble-college-03` | `results/oxford_spires_keble_college_03/` | `results/oxford_spires_keble_college_03/gs3d/tour.mp4` (24 MB) | `point_cloud.ply` (243 MB) | `results/oxford_spires_keble_college_03_run.log` |
| `observatory-quarter-02` | `results/oxford_spires_observatory_quarter_02/` | `results/oxford_spires_observatory_quarter_02/gs3d/tour.mp4` (29 MB) | `point_cloud.ply` (298 MB) | `results/oxford_spires_observatory_quarter_02_run.log` |
| `bodleian-library-02` | `results/oxford_spires_bodleian_library_02/` | `results/oxford_spires_bodleian_library_02/gs3d/tour.mp4` (35 MB) | `point_cloud.ply` (550 MB) | `results/oxford_spires_bodleian_library_02_run.log` |
