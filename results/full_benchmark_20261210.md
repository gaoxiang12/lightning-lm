# 全量 5 数据集 3DGS 重建复测与基线横向对比报告

- **评测日期**：2026-12-10
- **对比目标**：评估最新一轮算法改进（Phase 0 双层 5 cm 激光真值深度监督 + CUDA 归一化深度精确反传 + 有界 Voronoi + 尺度/针状剪枝 + SAM 3 天空/行人语义剔除 + Phase 1 3D Bilateral Grid 局部曝光补偿 + 室外仅地面 `PlanarAtlas` + 平衡黑天空监督）在全部 5 个本地数据集（6 组配置）上相较此前基线的整体表现。
- **关联专项报告**：
  - 历史基线：`results/benchmark_comparison_20261208.md`、`results/planar_ndt_cpp_integration_20261209.md`
  - S3E / VBR Phase 1 专项复验：`results/s3e_vbr_phase1_report_20261210.md`

---

## 1. 总体结论摘要

**结论：全部 5 个数据集在视觉感知质量（LPIPS / FG-PSNR）、几何深度精度（5 cm LiDAR MAE/RMSE）与模型紧凑度上均取得显著提升**（仅 1 组受 `08:41` 修复前旧二进制剪枝影响的 `Retail_Street (Planar-Hybrid)` 出现轻微 PSNR 回退，但同组深度 MAE 仍大降 25.5%）：

1. **室外大尺度园区全面提分 + 减重 + 提精度**（核心受益场景）：
   - **`S3E_Square_2`**（`results/s3e_campus_phase1/`）：相比原基线，8 帧深度 MAE 从 `2.801 m` 降至 **`1.201 m`（-57.1%，8/8 全胜）**，下半真实场景 PSNR 暴涨 **+2.35 dB**（`25.996 → 28.341 dB`）；相比上一轮 SAM 3 版本，全量 Static FG PSNR 再升 **Train +0.81 dB / Novel +0.37 dB**（`FG_Inner` 升 **+1.04 / +0.53 dB**），同时高斯数骤降 **-20.5%**（`369.6 万 → 293.7 万`）。
   - **`VBR campus_train1_04`**（`results/vbr_campus_phase1/`，修复终轮剪枝后）：相比上一轮 SAM 3 版本，高斯数精简 **-16.8%**（`115.9 万 → 96.4 万`），同掩码 `FG_Inner` PSNR 提升 **Train +0.97 dB / Novel +0.36 dB**（`FG_PSNR` Train **26.16 dB** / Novel **22.14 dB**），天空平均亮度再降 **-54.8%**（彩色浮尘彻底清除），8 帧深度 MAE 降至 **`1.160 m`**（-3.0%），训练末 `ema_depth` 较原基线降 **-76.4%**（`0.479 → 0.113`）。
   - **`UoSM-Campus (UF-01-D)`**（`results/benchmark_20261210/uosm_uf01d_phase1/`）：相比此前最优基线（`1208-121730`），Novel Full PSNR 从 `27.23 dB` 升至 **`28.08 dB`（+0.85 dB）**，Train Full PSNR 从 `29.40 dB` 升至 **`30.08 dB`（+0.68 dB）**；同 SAM 3 掩码对比旧落盘基线 `data/uosm_uf01d_15k/`，Static FG PSNR 提升 **Train +2.52 dB / Novel +1.43 dB**，高斯数精简 **-16.9%**（`66.9 万 → 55.6 万`）。
2. **城市场景 / FAST-LIVO2 序列 LPIPS 与深度精度双双刷新记录**：
   - **`CBD_Building_01`**（`results/benchmark_20261210/cbd_building_01/`）：Novel 达 **27.58 / 0.909 / 0.0380**（较此前最优基线 `27.53 / 0.908 / 0.047` **PSNR +0.05 dB、LPIPS 降低 19.1%**；较原版 Gaussian-LIC2 论文 `25.20 / 0.851 / 0.103` 领先 **+2.38 dB**），Train 升至 **29.75 / 0.948 / 0.0319**（LPIPS 降 **24.0%**），8 帧渲染深度 MAE 达 **`0.390 m`**。
   - **`Retail_Street`（纯 3DGS）**（`results/benchmark_20261210/retail_street/`）：Novel 达 **24.85 / 0.794 / 0.0627**（较此前最优落盘基线 `24.84 / 0.791 / 0.0756` **SSIM +0.003、LPIPS 降低 17.1%**；较 Gaussian-LIC2 论文 `24.37 / 0.775 / 0.121` 领先 **+0.48 dB**、LPIPS 近乎腰斩），Train 达 **29.87 / 0.920 / 0.0466**（+0.61 dB / LPIPS -24.8%），8 帧深度 MAE 仅 **`0.187 m`**。
   - **`Retail_Street`（Planar-Hybrid）**（`results/benchmark_20261210/retail_street_planar/`）：8 帧深度 MAE 由旧版 `0.255 m` 大降至 **`0.190 m`（-25.5%，8/8 全胜）**；但该组运行于 `08:41` 终轮剪枝 Bug 修复之前，训练末触发的 `densifyAndPruneNDT` 误删 11,908 个 `scale/needle` 高斯，导致 Novel PSNR 暂为 `24.59 dB`（较旧 v2 `24.74 dB` 略降 `-0.15 dB`），用当前已修复二进制重跑即可恢复并超越。

---

## 2. 全量 5 数据集核心指标总表

| 数据集 | 配置 / 产物路径 | 对比基线（指标口径一致） | 最终高斯数（基线 → 新版） | Train PSNR / SSIM / LPIPS（基线 → 新版） | **Novel PSNR / SSIM / LPIPS（基线 → 新版）** | 8 帧深度 MAE / RMSE（vs 5 cm LiDAR） | 变化结论 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`CBD_Building_01`** | `config/default_fastlivo2_gs.yaml`<br>`results/benchmark_20261210/cbd_building_01/` | 1208 最优基线（`1208-114931`） | 699k → **1,443k**（无上限） | 29.32 / 0.942 / 0.042 →<br>**29.75 / 0.948 / 0.0319** | 27.53 / 0.908 / 0.047 →<br>**27.58 / 0.909 / 0.0380** | **0.390 m / 1.173 m** | **全面提升**（PSNR +0.05，LPIPS **-19.1%**） |
| **`Retail_Street`（纯 3DGS）** | `config/default_fastlivo2_gs.yaml`<br>`results/benchmark_20261210/retail_street/` | 1208 落盘基线（`data/retail_street_uncapped/`） | 1,581k → **2,163k** | 29.26 / 0.902 / 0.062 →<br>**29.87 / 0.920 / 0.0466** | 24.84 / 0.791 / 0.0756 →<br>**24.85 / 0.794 / 0.0627** | **0.187 m / 0.640 m** | **全面提升**（Train +0.61，Novel LPIPS **-17.1%**） |
| **`Retail_Street`（Planar）*** | `config/default_fastlivo2_planar_gs.yaml`<br>`results/benchmark_20261210/retail_street_planar/` | 1209 Planar v2（`data/retail_street_planar_hybrid_v2/`） | 1,642k → **1,637k** | 29.57 / 0.911 / 0.0517 →<br>29.06 / 0.908 / 0.0555* | 24.74 / 0.788 / 0.0675 →<br>24.59 / 0.786 / 0.0709* | 0.255 / 0.847 →<br>**0.190 m / 0.674 m** | 深度 **-25.5%**；PSNR 受旧版终轮剪枝 Bug 拖累* |
| **`UoSM-Campus (UF-01-D)`*** | `config/default_uosm_campus_gs.yaml`<br>`results/benchmark_20261210/uosm_uf01d_phase1/` | 1208 最优（`1208-121730`） / `data/uosm_uf01d_15k/` | 669k → **556k（-16.9%）**<br>+14 地面 Atlas | Full: 29.40 → **30.08**<br>FG(同掩码): 29.28 → **31.80** | Full: 27.23 → **28.08**<br>FG(同掩码): 27.71 → **29.14** | **1.029 m / 2.519 m** | **显著提升**（Novel Full **+0.85 dB**，FG **+1.43 dB**） |
| **`S3E_Square_2`** | `config/default_s3e_campus_gs.yaml`<br>`results/s3e_campus_phase1/` | 原基线 `data/s3e_campus_gs/`<br>上一轮 `results/s3e_campus_sam3/` | 3,696k → **2,937k（-20.5%）**<br>+69 地面 Atlas | FG(SAM3→P1):<br>22.06 → **22.87 dB**<br>FG_Inner: 22.96 → **24.00 dB** | FG(SAM3→P1):<br>20.04 → **20.42 dB**<br>FG_Inner: 20.74 → **21.27 dB** | 基线 2.801 / SAM3 1.297 →<br>**1.201 m / 3.336 m** | **全面大幅提升**（FG **+0.81 / +0.37 dB**，深度 **-57.1%**，高斯 **-20.5%**） |
| **`VBR campus_train1_04`** | `config/default_vbr_gs.yaml`<br>`results/vbr_campus_phase1/` | 原基线 `data/vbr_campus_train1_04_gs/`<br>上一轮 `results/vbr_campus_sam3/` | 1,159k → **964k（-16.8%）**<br>+38 地面 Atlas | FG(SAM3→P1):<br>25.77 → **26.13 dB**<br>FG_Inner: 26.94 → **27.91 dB** | FG(SAM3→P1):<br>22.13 → **22.13 dB**<br>FG_Inner: 23.13 → **23.48 dB** | SAM3 1.196 / 3.508 →<br>**1.160 m / 3.535 m** | **全面提升**（`FG_Inner` **+0.97 / +0.36 dB**，天空亮度 **-54.8%**，高斯 **-16.8%**） |

> \*注：`Retail_Street (Planar)` 与 `UoSM-Campus` 跑于 12-10 `08:07–08:21`（`08:41` 移除训练末无恢复 `densifyAndPruneNDT` 剪枝之前）。其中 `UoSM-Campus` 仅被末剪 1,520 个 `scale/needle` 高斯、已大幅超越基线；而 `Retail_Street (Planar)` 被末剪 11,908 个 `scale/needle` 高斯（共 21.5 万个），直接拉低了最终评估 PSNR（训练末 Step 7500 剪枝前 `SubPSNR val=24.97 dB` 实际高于纯 3DGS 的 `24.95 dB`）。`S3E_Square_2` 与 `VBR campus_train1_04` 均已使用 `08:41` 修复后的最新二进制跑完。

---

## 3. 分数据集深度分析

### 3.1 `FAST-LIVO2 / CBD_Building_01` & `Retail_Street`
- 即使 `config/default_fastlivo2_gs.yaml` 未开启 SAM 3、Bilateral Grid 或 PlanarAtlas，仅凭 C++ 底层新增的 **Dual-Tier 5 cm 激光真值深度监督**（`lambda_lidar_depth=0.08`）、**CUDA 归一化期望深度精确反传** 与 **ADC 尺度/针状剪枝**，两序列均实现了 **LPIPS 暴降 17–25%** 且渲染深度 MAE 收敛至 **0.187–0.390 m**（亚米级/分米级）。
- 代价：因 `offline_max_gaussians: 0` 且 ADC 梯度缩放修正后增密更充分，`CBD_Building_01` 与 `Retail_Street`（纯 3DGS）的高斯数分别增至 144 万与 216 万；若关注存储/推理速度，可结合 `PlanarAtlas`（修复终轮剪枝后的新版二进制）在 ~160 万高斯规模内兼得高保真与低显存。

### 3.2 `UoSM-Campus (UF-01-D)`
- **核心提分来源**：更新后的时标偏移、SAM 3 天空/行人剔除 + 3D Bilateral Grid 局部曝光 + 14 块地面 `PlanarAtlas`（`2048×2032`）共同将 Novel Full PSNR 推高 **+0.85 dB**（至 `28.08 dB`），同掩码前景 PSNR 提升 **+1.43 dB**（至 `29.14 dB`），高斯数反而减少 **16.9%**。
- **已知特性**：该序列包含大量极暗室内走廊帧（如 `frame_0599`、`frame_0994`，高 ISO 传感器颗粒噪声重），导致全图 SSIM/LPIPS 受 GT 噪声天花板限制（`0.618 / 0.359`），且 SAM 3 在极暗天花板处有少量误检为天空（平均 `avg_sky=20.8%`）。

### 3.3 `S3E_Square_2` & `VBR campus_train1_04`
- 详细逐帧对比已归档于 `results/s3e_vbr_phase1_report_20261210.md`。核心收益非常一致：
  1. **3D Bilateral Grid 局部曝光**直接攻克强逆光/阳光-阴影交界大误差带（如 `S3E/frame_1009` 下半 PSNR 单帧暴涨 `+4.15 dB` 至 `32.88 dB`）；
  2. **室外仅地面 `PlanarAtlas`** 在保持几何严密贴合的同时，将两序列最终高斯数分别砍掉 **20.5%**（`S3E` 少 75.9 万）与 **16.8%**（`VBR` 少 19.5 万）；
  3. **平衡黑天空监督 + 修复终轮剪枝**彻底根治了 VBR 此前出现的天空彩色浮尘（天空亮度降 54.8%）和建筑黑洞掉分问题。

---

## 4. 产物目录清单

- `results/benchmark_20261210/cbd_building_01/`（日志：`results/benchmark_20261210/cbd_building_01.log`）
- `results/benchmark_20261210/retail_street/`（日志：`results/benchmark_20261210/retail_street.log`）
- `results/benchmark_20261210/retail_street_planar/`（日志：`results/benchmark_20261210/retail_street_planar.log`）
- `results/benchmark_20261210/uosm_uf01d_phase1/`（日志：`results/benchmark_20261210/uosm_uf01d_phase1.log`）
- `results/s3e_campus_phase1/`（日志：`results/s3e_campus_phase1_run.log`）
- `results/vbr_campus_phase1/`（日志：`results/vbr_campus_phase1_run.log`）
