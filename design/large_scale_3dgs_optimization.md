# 大场景 3DGS 离线优化流程升级设计文档

- **日期**：2026-12-08
- **涉及代码**：`src/core/gs3d/gs_params.h`、`src/core/gs3d/gaussian.h`、`src/core/gs3d/gaussian.cpp`、`src/core/gs3d/gs_mapping.cc`
- **涉及配置**：`config/default_s3e_campus_gs.yaml`、`config/default_vbr_gs.yaml`、`config/default_uosm_campus_gs.yaml`、`config/default_fastlivo2_gs.yaml`、`config/default_fastlivo2_hku_gs.yaml`

---

## 1. 背景与原流程在大场景下的 5 个瓶颈

随着场景从几百帧（如 FAST-LIVO2 230~270 训练帧）扩展到校园/城市级大场景（如 S3E-Campus、VBR，训练帧可达 1,000~3,000+ 帧、空间跨度数百米），原有 `optimizeOfflineNDT` 暴露出以下结构性瓶颈：

1. **固定 `offline_total_iters` 稀释单图优化轮数**：图像数 $M$ 增大到 1,500+ 时，固定 15k~30k iter 导致每张图平均只被访问 10~20 次，远低于小场景的 55~65 次，造成局部高斯欠拟合。
2. **ADC 增密周期与 Warmup 被小场景硬阈值截断**：原先 `kDensifyInterval = clamp(n_cams * 2, 500, 1000)` 在 $M > 500$ 时被截断在 1,000，导致**尚未遍历完一轮视角就触发增密并清空 `grad_accum`**；外参/位姿/曝光的固定 Warmup（300 / 1000 iter）同样在 1 轮未走完前就过早放开。
3. **纯有放回采样 + 缺乏轨迹空间密度均衡与在线难例挖掘**：原先 `std::discrete_distribution` 有放回抽样容易漏抽视角；且仅基于图像梯度加权，未考虑 SLAM 轨迹中“原地静止帧极密、快速路段极稀”的空间不均衡，也未利用训练中实时渲染误差重点打磨高误差视角。
4. **单视角 `batch_size = 1` 带来高频优化器开销与单视角过拟合**：每渲染 1 帧就对数百万高斯发起一次 `SparseGaussianAdam` 步进与逐帧位姿/曝光更新，大场景下既有内核启动开销，又容易因单视角梯度方差大导致 Train/Novel 过拟合拉大。
5. **GPU 预缓存上限偏保守且缺乏收敛曲线监控**：2 GiB 硬上限在 48/72 GB 显存下过早退回 PCIe 拷贝；日志仅打印单帧瞬时 Loss，无法判断 Train/Val 何时收敛或分叉。

---

## 2. 升级方案设计

### 2.1 自适应单图轮数预算与全场景对齐调度
- **总视角渲染预算**：
  $$\text{target\_views} = \min\!\Big(\text{offline\_max\_total\_iters},\; \max\!\big(\text{offline\_total\_iters},\; \lceil M \cdot \text{offline\_min\_passes\_per\_view}\rceil\big)\Big)$$
  小场景（如 234~279 训练帧，保底 55 passes/view）自动保持原有 15,000 次视角渲染不降速；大场景（如 1,500 训练帧）自动扩展至 82,500 次视角渲染，确保每片区域充分收敛。
- **按“已见视角数 `views_seen`”统一驱动进度与阈值**：
  - 增密间隔：`kDensifyIntervalViews = clamp(2M, 500, target_views / 10)`，确保每次 ADC 前至少完整覆盖约 2 轮全场景视角；
  - 外参 / 逐帧位姿 / 曝光 Warmup 分别按 `1.5M`、`4M`、`4M` 自适应缩放（带上下界保护）；
  - GPU 预缓存上限放宽至 `min(8 GiB, free_vram / 4)`，大显存 GPU 下可常驻 1,500+ 训练帧，低显存 GPU 仍自动安全回退 pinned CPU 异步传输。

### 2.2 空间分块 + 轨迹密度 × 纹理 × 在线难例混合采样
1. **轨迹空间密度加权 `w_spatial`**：基于相机世界中心与朝向定义 6-DoF 局部姿态距离 $d_{ij} = \|p_i - p_j\| + 1.5(1 - f_i \cdot f_j)$，取每个视角的 $k=4$ 近邻平均间距并相对中位数归一化至 `[0.5, 2.0]`，自动抑制原地停留冗余帧、抬升快速移动稀疏路段权重。
2. **XY 空间分块（`offline_spatial_block_size`）**：将训练相机按 XY 网格划分为边长 35~40 m 的空间块，并把不足 `max(8, 2B)` 帧的边缘碎片块合并到最近邻块。
3. **75% 无放回全覆盖骨架 + 25% 在线难例重要性采样**：
   - **主骨架（无放回 Epoch 队列）**：每第 4 轮（含第 0 轮）全局随机洗牌保证跨块与全局标定一致性；其余轮次按“块间随机 + 块内随机”生成队列，使同一 Batch 内的多帧视角天然具备 3D 视锥重叠。
   - **在线难例增强（`offline_hard_view_ratio = 0.25`）**：每帧实时维护光度 Loss 的 EMA（`0.7 / 0.3`），每轮结束时以 $w_{\text{prior},i} \cdot (\text{ema}_i / \text{med})^{0.75}$ 刷新难例分布；抽中难例锚点后，同 Batch 其余视角从其所属空间块内采样，兼顾难例聚焦与多视角几何相干性。

### 2.3 多视角梯度累积 Batch 优化（`offline_batch_size`）
- 每个优化步 `step` 累计渲染 `B = offline_batch_size` 张视角：
  - 每帧以 `loss / B` 反向传播累积梯度，对 `visible` 掩码做按位或合并 `batch_visible |= visible`，一个 Batch 仅执行一次 `SparseGaussianAdam::step()`、全局外参更新及行稀疏位姿/曝光更新；
  - **学习率缩放**：按 $\sqrt{B}$ 缩放高斯与相机/曝光 Adam 学习率（并在优化结束时恢复 `sparse_optimizer_` 基础学习率）；
  - **ADC 阈值不变性**：将 `screenspace_pts.grad()` 的 2D 范数乘回 `B` 后再累加至 `grad_accum`，保证增密梯度阈值 `kGradThresh = 0.00017` 对任意 `B` 严格等价；
  - **平面正则均摊**：每 Batch 仅在 `b == 0` 计算一次平面扁平与法向正则（权重乘以 `B` 抵消 `1/B`），减少重复计算开销。

### 2.4 内置训练曲线与只读 Val-PSNR 监控（`training_curve.csv`）
- 维护平滑的 EMA 指标（`ema_loss`、`ema_l1`、`ema_ssim`、`ema_depth`，$\alpha=0.02$）；
- 每隔 `eval_step_interval`（默认自动约 10 个检查点）在 `torch::NoGradGuard` 下对均匀抽样的 24 帧训练视角与 24 帧测试视角（严格使用时间戳线性插值，零测试 GT 泄漏）计算 `SubPSNR`，同步输出日志并落盘至 `<save_path>/training_curve.csv`。

---

## 3. 新增配置项一览

| 参数名 | 默认值 | 说明 |
| :--- | :---: | :--- |
| `offline_min_passes_per_view` | `55.0` | 大场景自适应保底单图访问轮数；`<= 0` 时退回固定 `offline_total_iters` |
| `offline_max_total_iters` | `150000` | 自适应总视角渲染次数上限；`<= 0` 不设上限 |
| `offline_batch_size` | `2`（大场景配 `4`） | 每次优化步累积的视角数；`1` 为原单图行为 |
| `offline_spatial_block_size` | `35.0`（大场景配 `40.0`） | 空间分块边长（米）；`<= 0` 关闭分块 |
| `offline_hard_view_ratio` | `0.25` | 在线难例加权采样比例（建议 `0.15~0.35`） |
| `offline_eval_interval` | `0` | `0` 自动打约 10 个点；`> 0` 按视角渲染数间隔；`< 0` 关闭 |
