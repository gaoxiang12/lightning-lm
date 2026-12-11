# Lightning-LM

[English](./README.md) | 中文

Lightning-Speed Lidar Localization and Mapping

Lightning-LM 是一个完整的激光建图+定位模块。

Lightning-LM特性：

1. [done] 完整的3D Lidar SLAM，快速的LIO前端（AA-FasterLIO），标配
2. [done] 3D至2D地图转换（g2p5），选配，选上的话会输出实时的2D栅格，可以保存
3. [done] 实时回环检测，标配，选上的话会进行后端回环检测并闭环
4. [done] 流畅的高精3D Lidar 定位，标配
5. [done] 地图分区动态加载方案，适用大场景
6. [done] 动静态图层分离定位，适配动态场景，可选择动态图层的策略，选配，选上的话会保存动态图层的地图内容，有三种策略可以选（短期、中期、永久），默认永久
7. [done] 高频率IMU平滑输出，标配，100Hz
8. GPS地理信息关联，选配 (TODO)
9. 车辆里程计输入，选配 (TODO)
10. [done] 轻量优化库miao以及增量式优化（来自g2o，但更轻更快，支持增量优化，不需要重新构建优化模型），标配，在回环、定位中均有用到
11. [done] 离线与在线两种验证方案。离线可以断点调试，一致性强。在线可以多线程并发，处理速度快，可以设置动态跳帧，占用低。
12. [done] 基于外推器和平滑器的高频率输出，平滑因子可调
13. [done] 高性能计算：以上这些特性在纯CPU端不到一个核心就可以运行（在线定位0.8个核，建图1.2个核，32线雷达，无UI情况）
14. [done] **紧耦合 3D Gaussian Splatting（3DGS）重建模块**：支持离线 0.5 m NDT-Anchored 3DGS、原生 C++/CUDA 混合可微平面贴图（`PlanarAtlas` + 4 级各向异性 Mip）、RaDe-GS / 中位深度渲染、离线多帧射线动态点云滤除、PromptDA-Large 深度补全、SAM3 室外天空/动态掩码、7-DoF 雷视时空联合自标定、3D 双边网格曝光补偿、外部高精度轨迹/地图直接导入、自动导出 720p 漫游视频及 Web 交互式 3D 渲染查看器。

## 更新

### 2026.12.11

- **新增完整 3DGS 建图与混合平面渲染模块**（`ENABLE_3DGS=ON`）：
  - 集成离线 0.5 m NDT-Anchored 3DGS、`PlanarAtlas` 可微平面纹理图集（Early-Z 遮挡裁切、墙面软透明混合、4 级各向异性 Mip）、RaDe-GS 射线-椭球深度与推理期 Hybrid Median Depth、AbsGS 增密、Mip-Splatting、Depth Distortion 与 LiDAR Free-Space 雕空。
  - 新增离线多关键帧射线自由空间动态点云滤除（`DynamicPointFilter`）及可选 SAM3 天空/行人/骑行者语义掩码。
  - 支持 KB4 广角鱼眼去畸变、`cv::INTER_AREA` 抗混叠缩放、外部高精度 TUM 轨迹 + 全局地图 PCD 直接驱动离线 3DGS（`--external_pose_file` / `--external_map_pcd`）及 100 Hz 融合轨迹脚本（`scripts/fuse_l2_imu_poses.py`）。
  - 新增 720p 科技感漫游视频自动导出（`tour.mp4`）与交互式 Web 3DGS 查看器（`scripts/gs3d_remote_viewer.py`）。

### 2026.4.2

- 对建图和定位的稳定性进行了大量提升，已适配issue里提到的多层数据，云深处提供的多层数据，相关数据正在上传百度云，欢迎大家尝试！
- 调整了状态变量的结构和维度，现在ba, grav，offset_R, offset_t不用在线估计了，状态变量减到了12维（原本是23维）
- 添加定位部分激光定位的修正量比例，现在会基于LIO预测来进行定位，防止激光跳变太大
- LaserMapping部分加上了点到点ICP误差,点到点的部分也使用多线程加速
- ESKF部分加了一些实用的trick
- 定位现在会取LIO的关键帧来进行map to map配准
- 针对云深处的几个数据集和github issues里的数据集做了调参
- 调整了ESKF的接口以适应点到点ICP的情况（因为点到点ICP与点面ICP的维度不同）
- 添加了一些Kalman filter里的tricks: 对P阵做对称化，保护最小值等

### 2026.3.20

- MapIncremental在关键帧层面调用，增强LIO的鲁棒性（VBR数据集上不飘移）
- 修正了高度约束的雅可比问题 issue#100 #110
- 修正回环检测模块的越界问题 issue#88
- 适配云深处四足机器人数据 (RoboSense的lidar type=4)
- 增加了一些关于时间戳的数据检查(VBR存在异常时间戳问题）
- 回环检测现在使用优化后的位姿作为检测的初值(在大回环时有用)
- 如果voxel之后的点云数量太少，使用voxel之前的点云进行LIO（防止降采样之后点太少）
- 修正了std::vector<bool>在并行化时的问题
- 修正了几处可能导致seg fault的问题

### 2025.11.27

- 在LIO模块中添加了Cauchy's kernel
- 在定位模块中增加了配置： try_self_extrap，默认关闭。也就是定位模块不会根据自身外推的位姿做定位（因为定位间隔较大，车辆运动较大时不准）。
- 添加了一个livox的配置文件，因为用livox的人比较多
- 如果建图时设置了固定高度，那么定位也会使用这个地图高度（默认关闭）

### 2025.11.13

- 修复了FasterLIO中的两个逻辑问题
- 增加了高度约束，在loop_closing.with_height中配置。配置高度约束以后，lightning会保障输出地图的水平度（限制Z轴飘移），但这样就不适用于多层室内之类的带有立体结构的场景。

## 案例

- VBR campus数据集上的建图：

![](./doc/slam_vbr.gif)

- VBR上的定位

  ![](./doc/lm_loc_vbr_campus.gif)

- VBR上的地图
    - 点云

  ![](./doc/campus_vbr.png)
    - 栅格

  ![](./doc/campus.png)

- NCLT 数据集上的定位

![](./doc/lm_loc1_nclt.gif)

- 云深处四足机械狗上的数据

![](./doc/demo_ysc1.png)
![](./doc/demo_ysc2.png)
![](./doc/demo_ysc3.png)

- 斜装的DEMO
  ![](./doc/demo_github.png)

- **3DGS 紧耦合重建演示视频**
  - 机器狗自采 625 m 室外小区（1280×1024 + 100 Hz 融合轨迹 + 地面 `PlanarAtlas`，246.5 万高斯）：

    ![](./doc/demo_3dgs_a_plus.gif)

    完整漫游视频：[doc/demo_3dgs_a_plus.mp4](./doc/demo_3dgs_a_plus.mp4)

  - FAST-LIVO2 `Retail_Street` 街区（混合 `PlanarAtlas` + 3DGS，125.1 万高斯，深度 MAE 0.139 m）：

    ![](./doc/demo_3dgs_retail_street.gif)

    完整漫游视频：[doc/demo_3dgs_retail_street.mp4](./doc/demo_3dgs_retail_street.mp4)

  - **Oxford Spires 牛津大学历史建筑群 4 序列**（Hesai QT64 + Alphasense 鱼眼 + 地面 `PlanarAtlas` + SAM3，4 序列均值 Novel FG-PSNR **28.03 dB** / SSIM **0.785** / LPIPS **0.1489**）：

    ![](./doc/demo_3dgs_oxford_4seq.jpg)

    - `Keble College 03`（27 次回环，107.8 万高斯，Novel FG-PSNR **28.73 dB** / LPIPS **0.1154**）：

      ![](./doc/demo_3dgs_oxford_keble.gif)

      完整漫游视频：[doc/demo_3dgs_oxford_keble.mp4](./doc/demo_3dgs_oxford_keble.mp4)

    - `Bodleian Library 02`（8.3 min / 8,851 m² 历史街区，244.1 万高斯，82%+ 游客帧动态清除，Novel FG-PSNR **26.72 dB**）：

      ![](./doc/demo_3dgs_oxford_bodleian.gif)

      完整漫游视频：[doc/demo_3dgs_oxford_bodleian.mp4](./doc/demo_3dgs_oxford_bodleian.mp4)

- **3DGS 零下载远程 GPU 交互式 Web 查看器**（`scripts/gs3d_remote_viewer.py`）：

  ![](./doc/demo_3dgs_web_viewer_live.png)

## 编译

### 环境

Ubuntu 22.04 或更高版本。

Ubuntu 20.04 应该也可行，未测试。

### 依赖

- ros2 humble 及以上
- Pangolin（用于可视化，见thirdparty）
- OpenCV
- PCL
- yaml-cpp
- glog
- gflags
- pcl_conversions

在Ubuntu 22.04上，执行：```bash ./scripts/install_dep.sh```即可。

### 编译

```colcon build```本包即可。

然后```source install/setup.bash```即可使用。

### 编译结果

编译后，会得到本包对应的在线/离线建图程序与定位程序。离线程序适用于存在离线数据包，快速得到建图/定位结果的方案，在线程序则适用于有实际传感器，得到实时结果的方案。

例如：在NCLT数据集上调用离线建图程序:
```ros2 run lightning run_slam_offline --input_bag ~/data/NCLT/20130110/20130110.db3 --config ./config/default_nclt.yaml```

如果希望调用在线的版本，则将offline部分改成online即可。

---

## 3DGS 重建编译与使用

### 1. 额外依赖（仅开启 `ENABLE_3DGS=ON` 时需要）

- **NVIDIA GPU + CUDA Toolkit**（推荐 CUDA 12.x / 13.x）
- **LibTorch（C++ PyTorch CUDA 版）**
- **TensorRT 10.x**（用于 PromptDA-Large / SPNet 深度补全加速）
- **预训练权重**（放置于 `ckpt/` 目录）：
  - `ckpt/promptda_vitl_518_644.engine`（可通过 `ckpt/export_promptda_onnx.py` 导出 ONNX 并转 TensorRT Engine）
  - 可选：`ckpt/spnet_512_640.engine`（若开启旧版在线 SPNet 补全）
  - 可选：**SAM3 语义掩码环境**（仅室外开启 `gs3d.use_sam3_masks: true` 时需要，用于自动剔除天空与动态行人/骑行者）

### 2. 编译 3DGS 模块

推荐使用一键编译脚本 [scripts/build_ros2_gs3d.sh](./scripts/build_ros2_gs3d.sh)：

```bash
# 开启 3DGS（CUDA + LibTorch + TensorRT），可通过环境变量覆盖本机路径与显卡架构
CUDA_HOME=/usr/local/cuda-13.0 \
Torch_DIR=/path/to/torch/share/cmake/Torch \
TENSORRT_ROOT=/path/to/TensorRT \
CMAKE_CUDA_ARCHITECTURES=89 \
bash ./scripts/build_ros2_gs3d.sh

# 若仅需纯 CPU 激光 SLAM（不编译 3DGS）
bash ./scripts/build_ros2_gs3d.sh --cpu
```

编译完成后会在 `bin/` 下生成可执行程序 `bin/run_slam_offline` 及 `build/lightning/src/core/gs3d/liblightning.gs3d.so`。

### 3. 运行离线 3DGS 重建

#### 方式 A：标准 LIO + 闭环 + 离线 3DGS（一体化端到端）

1. 参考 `config/` 下的预设配置准备自己的 yaml：
   - 室内/街区（Livox + Pinhole）：`config/default_fastlivo2_planar_gs.yaml`
   - 室外大场景（Ouster / Velodyne + SAM3）：`config/default_vbr_gs.yaml`、`config/default_s3e_campus_gs.yaml`、`config/default_uosm_campus_gs.yaml`
   - 室外历史街区（Hesai QT64 + Alphasense 鱼眼 + SAM3）：`config/default_oxford_spires_gs.yaml`、`config/default_oxford_spires_mar2024_gs.yaml`
   - 机器狗广角鱼眼（RoboSense 96 线 + KB4 鱼眼）：`config/default_a_plus_gs_v2.yaml`
2. 运行离线建图与 3DGS 重建：

```bash
source /opt/ros/humble/setup.bash
./bin/run_slam_offline \
  --input_bag <path/to/ros2_bag_dir_or_db3> \
  --config ./config/default_fastlivo2_planar_gs.yaml \
  --output_dir ./results/my_3dgs_scene
```

#### 方式 B：复用外部高精度轨迹与全局点云地图（跳过 LIO）

若已有更高精度的多雷达/RTK 离线建图结果（TUM 轨迹 `timestamp x y z qx qy qz qw`，世界系 IMU 位姿 + `map.pcd`），可直接驱动离线 3DGS：

```bash
# （可选）将低频无漂移关键帧位姿与包内高频 IMU/里程计融合为 100 Hz 轨迹
python3 ./scripts/fuse_l2_imu_poses.py \
  --l2_poses_db3 <poses_0.db3> \
  --sensor_bag_db3 <sensor_bag_0.db3> \
  --calib_yaml <calibration_results.yaml> \
  --output_tum ./results/fused_100hz_imu.txt

# 直接导入外部轨迹与全局地图跑 3DGS
source /opt/ros/humble/setup.bash
./bin/run_slam_offline \
  --input_bag <path/to/ros2_bag> \
  --config ./config/default_a_plus_gs_v2.yaml \
  --output_dir ./results/my_external_3dgs \
  --external_pose_file ./results/fused_100hz_imu.txt \
  --external_map_pcd <path/to/map.pcd> \
  --external_max_pose_gap 0.2
```

### 4. 输出产物与交互式查看

重建完成后，在 `<output_dir>/` 下会生成：
- 激光地图与轨迹：`global.pcd`、`traj_opt.txt`、`map.pgm`
- 3DGS 资产（`<output_dir>/gs3d/`）：
  - `point_cloud.ply`（标准 3DGS 点云模型）
  - `planar_atlas/`（混合可微平面贴图与带纹理 OBJ 网格）
  - `cameras.json`、`training_curve.csv`、`stage1_vis/`、`stage2_vis/`、`render/`、`render_depth/`
  - `tour.mp4`（开启 `gs3d.save_tour_video: true` 时自动导出的 720p 漫游视频）

启动 Web 交互式 3DGS 查看器（支持 RGB、PlanarAtlas 混合、深度、赛博深度等多种渲染模式及离线视频导出）：

```bash
python3 ./scripts/gs3d_remote_viewer.py \
  --data-dir ./results \
  --scene my_3dgs_scene \
  --port 8088
```

Web 页面界面示例（浏览器访问 `http://localhost:8088`）：
- **3D 实时交互漫游**（支持自由飞行 / 沿轨迹漫游、3D 轨迹与激光点云叠加、BEV 鸟瞰小地图跳转、一键导出 720p MP4）：

  ![](./doc/demo_3dgs_web_viewer_live.png)

- **多渲染模式实时切换**（如 `分屏 RGB | 深度`、Metric 深度、仅 `PlanarAtlas`、仅 3DGS、全息赛博深度线框）：

  ![](./doc/demo_3dgs_web_viewer_split.png)

- **对比图与轨迹逐帧回放**（Ground Truth vs 3DGS Render 逐帧对比及 Stage-2 诊断图集）：

  ![](./doc/demo_3dgs_web_viewer_gallery.png)

### 5. 常用 `gs3d` 配置项速查

- `system.with_3dgs`：总开关（`true/false`）
- `gs3d.camera`：相机内参、`camera_model`（`"pinhole"` 或 `"kb4"` 鱼眼）、`cam_to_imu_R/t` 外参及 `img_time_offset`
- `gs3d.image_skip` / `gs3d.select_every_k_frame`：输入抽帧步长与训练/测试视角划分步长
- `gs3d.use_planar_atlas` / `gs3d.planar_atlas_include_walls` / `gs3d.planar_atlas_texel_size` / `gs3d.planar_atlas_max_dim`：混合平面贴图开关、是否含墙面、物理 texel 分辨率及最大画布尺寸
- `gs3d.use_sam3_masks` / `gs3d.mask_sky` / `gs3d.mask_dynamic`：室外天空与动态物体语义掩码开关
- `gs3d.offline_min_passes_per_view` / `gs3d.offline_batch_size` / `gs3d.offline_max_gaussians`：大场景自适应训练轮数、多视角梯度累积批大小与高斯数上限（`0` 表示不设硬上限）
- `gs3d.save_tour_video`：建图完成后是否自动导出 720p 漫游视频

---

## 在数据集上测试

您可以直接使用我们转换完的数据集。如果需要原始的数据集，您需要将它们转换到ros2的db3格式。

转换后的数据集地址：

- OneDrive: https://1drv.ms/f/c/1a7361d22c554503/EpDSys0bWbxDhNGDYL_O0hUBa2OnhNRvNo2Gey2id7QMQA?e=7Ui0f5
- BaiduYun: https://pan.baidu.com/s/1XmFitUtnkKa2d0YtWquQXw?pwd=xehn 提取码: xehn

原始数据集地址：

- NCLT 数据集：http://robots.engin.umich.edu/nclt/
- UrbanLoco 数据集： https://github.com/weisongwen/UrbanLoco
- VBR 数据集：https://www.rvp-group.net/slam-dataset.html
- FAST-LIVO2 数据集（`CBD_Building_01` / `Retail_Street` 等，3DGS 基准）：https://github.com/hku-mars/FAST-LIVO2
- S3E 数据集（`S3E_Square_2` 等，室外大场景 3DGS 基准）：https://github.com/PengYu-Team/S3E
- Oxford Spires 数据集（`new-college-01` / `keble-college-03` / `observatory-quarter-02` / `bodleian-library-02`）：https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/

### 建图测试

1. 实时建图（实时播包）
    - 启动建图程序:
      ```ros2 run lightning run_slam_online --config ./config/default_nclt.yaml```
    - 播放数据包
    - 保存地图 ```ros2 service call /lightning/save_map lightning/srv/SaveMap "{map_id: new_map}"```
2. 离线建图（遍历跑数据，更快一些）
    - ```ros2 run lightning run_slam_offline --config ./config/default_nclt.yaml --input_bag 数据包```
    - 结束后会自动保存至data/new_map目录下
3. 查看地图
    - 查看完整地图：```pcl_viewer ./data/new_map/global.pcd```
    - 实际地图是分块存储的，global.pcd仅用于显示结果
    - map.pgm存储了2D栅格地图信息
    - 请注意，在定位程序运行过程中或退出时，也可能在同目录存储动态图层的结果，所以文件可能会有更多。

### 定位测试

1. 实时定位
    - 将地图路径写到yaml中的 system-map_path 下，默认是new_map（和建图默认一致)
    - 将车放在建图起点处
    - 启动定位程序：
      ```ros2 run lightning run_loc_online --config ./config/default_nclt.yaml```
    - 播包或者输入传感器数据即可

2. 离线定位
    - ```ros2 run lightning run_loc_offline --config ./config/default_nclt.yaml --input_bag 数据包```

3. 接收定位结果
    - 定位程序输出与IMU同频的TF话题（50-100Hz）

### 3DGS 重建测试与实验复现

以下步骤用于在公开基准数据集（FAST-LIVO2、VBR、S3E、UoSM-Campus）或自采机器狗数据上完整复现离线 3DGS 重建实验与定量指标。

#### 1. 准备数据与模型权重

1. **数据集格式转换（若原始包为 ROS1 `.bag`）**
   - 含 Livox 自定义消息（`livox_ros_driver/CustomMsg`）的 FAST-LIVO2 等 ROS1 数据包，请使用仓库内置转换脚本转为 ROS2 Humble `.db3`：
     ```bash
     pip install rosbags
     python3 ./scripts/ros1_to_ros2_bag.py <input_ros1.bag> <output_ros2_bag_dir> --overwrite
     ```
2. **准备 PromptDA-Large TensorRT 深度补全引擎**
   - 下载 PromptDA-Large 权重放于 `ckpt/promptda_vitl/model.ckpt`，导出 ONNX 并编译 TensorRT FP16 引擎：
     ```bash
     python3 ./ckpt/export_promptda_onnx.py
     trtexec --onnx=ckpt/promptda_vitl_518_644.onnx \
             --saveEngine=ckpt/promptda_vitl_518_644.engine \
             --fp16
     ```
   - 确认所选 `config/*.yaml` 中的 `gs3d.promptda_engine_path` 指向本机 `ckpt/promptda_vitl_518_644.engine` 路径。
3. **（可选）室外 SAM3 天空/动态掩码配置**
   - 室外大场景配置（如 `default_vbr_gs.yaml`、`default_s3e_campus_gs.yaml`、`default_uosm_campus_gs.yaml`、`default_a_plus_gs_v2.yaml`）默认开启 `gs3d.use_sam3_masks: true`。
   - 复现时需将 yaml 中的 `gs3d.sam3_python_bin` 与 `gs3d.sam3_weights_path` 修改为本机 SAM3 Python 环境与权重路径；若暂未部署 SAM3，可将 `gs3d.use_sam3_masks` 设为 `false` 直接跑通基础 3DGS 重建。

#### 2. 复现各基准数据集重建实验

先确保已按前文 `ENABLE_3DGS=ON` 编译生成 `./bin/run_slam_offline`，然后执行对应命令：

```bash
source /opt/ros/humble/setup.bash

# 1) FAST-LIVO2 Retail_Street（混合 PlanarAtlas + 3DGS，含 4 级各向异性 Mip）
./bin/run_slam_offline \
  --input_bag <path/to/Retail_Street_ros2> \
  --config ./config/default_fastlivo2_planar_gs.yaml \
  --output_dir ./results/repro_retail_street_planar

# 2) FAST-LIVO2 CBD_Building_01（纯 3DGS）
./bin/run_slam_offline \
  --input_bag <path/to/CBD_Building_01_ros2> \
  --config ./config/default_fastlivo2_gs.yaml \
  --output_dir ./results/repro_cbd_building_01

# 3) VBR campus_train1_04（室外 Ouster + 地面 PlanarAtlas + SAM3）
./bin/run_slam_offline \
  --input_bag <path/to/vbr_campus_train1_04_ros2> \
  --config ./config/default_vbr_gs.yaml \
  --output_dir ./results/repro_vbr_campus

# 4) S3E_Square_2（室外大场景 + 动态点云过滤 + SAM3）
./bin/run_slam_offline \
  --input_bag <path/to/s3e_square_2_ros2> \
  --config ./config/default_s3e_campus_gs.yaml \
  --output_dir ./results/repro_s3e_square2

# 5) UoSM-Campus UF-01-D（室外园区）
./bin/run_slam_offline \
  --input_bag <path/to/uosm_uf01d_ros2> \
  --config ./config/default_uosm_campus_gs.yaml \
  --output_dir ./results/repro_uosm_uf01d

# 6) Oxford Spires（2024-05/07 序列用 default_oxford_spires_gs.yaml；2024-03 序列用 default_oxford_spires_mar2024_gs.yaml）
./bin/run_slam_offline \
  --input_bag <path/to/2024-03-12-keble-college-03_ros2> \
  --config ./config/default_oxford_spires_mar2024_gs.yaml \
  --output_dir ./results/repro_oxford_keble_03

./bin/run_slam_offline \
  --input_bag <path/to/2024-05-20-bodleian-library-02_ros2> \
  --config ./config/default_oxford_spires_gs.yaml \
  --output_dir ./results/repro_oxford_bodleian_02
```

若复现**自采机器狗外部高精度轨迹 + 全局地图（如 A+ 小区 `1280×1024` 高清版）**：

```bash
# Step 1: 融合低频无漂移关键帧位姿 + 200 Hz IMU + 里程计为 100 Hz TUM 轨迹
python3 ./scripts/fuse_l2_imu_poses.py \
  --l2_poses_db3 <path/to/poses_0.db3> \
  --sensor_bag_db3 <path/to/sensor_bag_0.db3> \
  --calib_yaml <path/to/calibration_results.yaml> \
  --output_tum ./results/repro_a_plus_poses_100hz.txt

# Step 2: 外部轨迹 + map.pcd 直接驱动 1280×1024 + PlanarAtlas 离线 3DGS
./bin/run_slam_offline \
  --input_bag <path/to/a_plus_ros2_bag> \
  --config ./results/a_plus_l2hf_1280_20261211.yaml \
  --output_dir ./results/repro_a_plus_1280 \
  --external_pose_file ./results/repro_a_plus_poses_100hz.txt \
  --external_map_pcd <path/to/map.pcd> \
  --external_max_pose_gap 0.2
```

#### 3. 评测指标核验与可视化检查

- **自动定量评测**：离线训练结束后，程序按 `gs3d.select_every_k_frame` 自动划分 **Training View** 与 **In-Sequence Novel View**，并在终端日志及 `<output_dir>/gs3d/training_curve.csv` 中自动汇总：
  - `Full PSNR`、`FG-PSNR`（排除天空掩码后的前景 PSNR）、`SSIM`、`LPIPS`；
  - 8 帧代表视角相对 5 cm 全局 LiDAR 点云真值的渲染深度 `MAE / RMSE`（`gs3d/render_depth/`）。
- **可视化与对比检查**：
  - 查看 `<output_dir>/gs3d/stage2_vis/` 中的 6 联对比图与 `<output_dir>/gs3d/tour.mp4` 漫游视频；
  - 或运行 `python3 ./scripts/gs3d_remote_viewer.py --data-dir ./results --scene <scene_name> --port 8088`，在浏览器中交互式漫游及逐帧对比 Ground Truth 与 3DGS 渲染图。

#### 4. 参考复现基准结果（P0 + P1 完整版）

| 数据集 / 场景 | 复现配置文件 | 最终高斯数 | **Novel PSNR / SSIM / LPIPS** | 8 帧深度 MAE (vs 5 cm LiDAR) |
| :--- | :--- | :---: | :---: | :---: |
| `FAST-LIVO2 CBD_Building_01` | `config/default_fastlivo2_gs.yaml` | 1,443k | **27.58 dB / 0.909 / 0.0380** | 0.390 m |
| `FAST-LIVO2 Retail_Street` (Planar-Hybrid) | `config/default_fastlivo2_planar_gs.yaml` | 1,251k | **25.26 dB / 0.786 / 0.0736** | **0.139 m** |
| `VBR campus_train1_04` (室外+SAM3) | `config/default_vbr_gs.yaml` | 666k | **FG 23.48 dB / 0.728 / 0.2057** | 0.760 m |
| `UoSM-Campus UF-01-D` (室外+SAM3) | `config/default_uosm_campus_gs.yaml` | 663k | **FG 29.18 dB / 0.658 / 0.3025** | 0.728 m |
| `S3E_Square_2` (室外大场景+SAM3) | `config/default_s3e_campus_gs.yaml` | 2,620k | **FG 20.50 dB / 0.539 / 0.3185** | 1.120 m |
| `Oxford Spires new-college-01` | `config/default_oxford_spires_gs.yaml` | 854k | **FG 28.74 dB / 0.807 / 0.1496** | — *(dep 0.058)* |
| `Oxford Spires keble-college-03` | `config/default_oxford_spires_mar2024_gs.yaml` | 1,078k | **FG 28.73 dB / 0.833 / 0.1154** | — *(dep 0.036)* |
| `Oxford Spires observatory-quarter-02` | `config/default_oxford_spires_mar2024_gs.yaml` | 1,320k | **FG 27.94 dB / 0.729 / 0.1749** | — *(dep 0.065)* |
| `Oxford Spires bodleian-library-02` | `config/default_oxford_spires_gs.yaml` | 2,441k | **FG 26.72 dB / 0.772 / 0.1556** | — *(dep 0.055)* |
| `A+小区` (自采 625 m 机器狗, 1280×1024) | `results/a_plus_l2hf_1280_20261211.yaml` | 2,465k | **FG 19.19 dB** (`@640` **19.89 dB**) / 0.386 / 0.4352 | — |

详细实验记录与消融分析见 `results/` 目录下的评测报告（如 [results/benchmark_comparison_20261208.md](./results/benchmark_comparison_20261208.md)、[results/p1_23_eval_20261210_report.md](./results/p1_23_eval_20261210_report.md)、[results/oxford_spires_4seq_benchmark_20261210.md](./results/oxford_spires_4seq_benchmark_20261210.md)、[results/a_plus_p0p1_20261210_report.md](./results/a_plus_p0p1_20261210_report.md)）。

#### 5. 与 Gaussian-LIC / Gaussian-LIC2 基线横向对比（FAST-LIVO2 In-Sequence Novel View）

以下对比表中，各基线方法数值引自 [Gaussian-LIC2 (arXiv:2507.04004)](https://arxiv.org/abs/2507.04004) 公布的 In-Sequence Novel View 评测结果（在线模式），Lightning-LM 3DGS 为本仓库离线 NDT-Anchored 3DGS / `PlanarAtlas` 混合模式实测结果：

| 场景（640×512） | 方法 | 模式 | **Novel PSNR ↑** | **Novel SSIM ↑** | **Novel LPIPS ↓** | 8 帧深度 MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `CBD_Building_01` | MonoGS | 在线 | 17.11 | 0.630 | 0.640 | — |
| `CBD_Building_01` | Co-SLAM | 在线 | 18.16 | 0.508 | 0.644 | — |
| `CBD_Building_01` | MM3DGS-SLAM | 在线 | 22.13 | 0.812 | 0.126 | — |
| `CBD_Building_01` | Gaussian-LIC | 在线 | 25.16 | 0.851 | 0.104 | — |
| `CBD_Building_01` | Gaussian-LIC2 | 在线 | 25.20 | 0.851 | 0.103 | — |
| `CBD_Building_01` | **Lightning-LM 3DGS (Ours)** | 离线 | **27.58** *(+2.38 dB)* | **0.909** *(+0.058)* | **0.0380** *(-63.1%)* | **0.390 m** |
| `Retail_Street` | MonoGS | 在线 | 18.74 | 0.574 | 0.537 | — |
| `Retail_Street` | Co-SLAM | 在线 | 17.32 | 0.375 | 0.669 | — |
| `Retail_Street` | MM3DGS-SLAM | 在线 | 21.55 | 0.694 | 0.162 | — |
| `Retail_Street` | Gaussian-LIC | 在线 | 24.15 | 0.770 | 0.128 | — |
| `Retail_Street` | Gaussian-LIC2 | 在线 | 24.37 | 0.775 | 0.121 | — |
| `Retail_Street` | **Lightning-LM 3DGS (Ours, Pure)** | 离线 | **25.29** *(+0.92 dB)* | **0.790** *(+0.015)* | **0.0672** *(-44.5%)* | 0.146 m |
| `Retail_Street` | **Lightning-LM 3DGS (Ours, Planar-Hybrid)** | 离线 | **25.26** *(+0.89 dB)* | **0.786** *(+0.011)* | **0.0736** *(-39.2%)* | **0.139 m** |

> 注：括号内增减幅均相对 **Gaussian-LIC2** 论文指标计算；`Planar-Hybrid` 相比纯 3DGS 进一步减少 **18.8%** 高斯数量（1.54M → 1.25M）并将 8 帧深度 MAE 降至 `0.139 m`。

### 在您自己的设备上调试

首先您需要知道自己的雷达类型，设置对应的fasterlio.lidar_type类型。livox系列的配置成1，Velodyne的设置成2,ouster设置成3.
如果不在以上种类，可以参考velodyne的设置方式。

比较简单的方式是先录一个ros2的数据包，将离线的建图、定位调通后，再去调试在线的情况。

您通常需要修改common.lidar_topic和common.imu_topic来设置雷达与imu的话题。

imu和雷达外参默认为零就好，我们对这个不敏感。

时间戳相关的fasterlio.time_scale是敏感的。您最好关注一下雷达点云是否带有每个点的时间戳，以及它们是否计算正确。这些代码在core/lio/pointcloud_preprocess里.

其他参数调整参考下一节。

### 云深处四足机器人

repo在这里：https://github.com/DeepRoboticsLab/lightning-lm-deep-robotics

视频：【具身智能第三期 | [Lynx M20] [SLAM] M20速腾雷达使用与二次开发，以复现lightning-lm为例】https://www.bilibili.com/video/BV12YQZBqE1b?vd_source=57f46145c37bfb96f7583c9e02081590

### 对lightning-lm进行微调

您可以在配置文件中对lightning进行微调，打开或者关闭一些功能。常见的配置项有：

- system.with_loop_closing 是否需要回环检测
- system.with_ui 是否需要3DUI
- system.with_2dui 是否需要2DUI
- system.with_g2p5 是否需要栅格地图
- system.map_path 地图的存储路径
- fasterlio.point_filter_num 点的采样数。调大后点数会少一些，计算更快，但不建议调到10以上。
- g2p5.esti_floor g2p5是否需要动态估计地面参数。如果雷达水平旋转且高度不变，可以关闭此选项.
- g2p5.grid_map_resolution 栅格地图的分辨率

### TODO

- [done] UI显示闭环后轨迹
- [done] 栅格地图保存为兼容ROS的形式
- [done] 检查栅格地图的分辨率取值是否正常
- 强制2D输出
- 额外便利性功能（打开关闭定位，重新初始化，指定位置等）

### 测试情况

1. 建图

- NCLT: pass
- VBR: pass
- Livox Multi Floor: pass
- github:
    - 斜装30度 https://github.com/gaoxiang12/lightning-lm/issues/75#issuecomment-4131131883 pass 需要关掉IMU filter
    - multi_floor 多层地图 pass 可以建图但是没法闭环
    - 纯室外 高架桥
- geely: pass
- yunshenchu
    - building1 多层室内外混合 pass
    - building2 pass
    - building3 pass
    - grass 需要把最小高度设高一些 例如0.5以上
    - road1 同上 pass

2. 定位

3. 3DGS 重建

- FAST-LIVO2 (`CBD_Building_01` / `Retail_Street`): pass（Novel 27.58 / 25.26 dB，深度 MAE 0.139 m）
- VBR (`campus_train1_04`): pass（室外 + 地面 `PlanarAtlas` + SAM3，Novel FG 23.48 dB）
- S3E (`S3E_Square_2`): pass（室外大场景 + 动态点过滤 + SAM3，深度 MAE 1.120 m）
- UoSM-Campus (`UF-01-D`): pass（Novel FG 29.18 dB）
- Oxford Spires (`new-college-01` / `keble-college-03` / `observatory-quarter-02` / `bodleian-library-02`): pass（4 序列均值 Novel FG **28.03 dB** / LPIPS **0.1489**）
- 自采机器狗 `A+小区` (625 m 双闭环): pass（支持标准 LIO 与 100 Hz 外部融合位姿 + `1280×1024` 两种模式）

## 其他

1. 将ros1数据转换至ros2
   安装 ``` pip install -i https://pypi.tuna.tsinghua.edu.cn/simple rosbags```

   转换: ```rosbags-convert --src [你的ROS1_bag文件.bag] --dst [输出ROS2bag目录]```

## 致谢

- 特别感谢浙江大学 APRIL 实验室开源与发表的 **[Gaussian-LIC](https://github.com/APRIL-ZJU/Gaussian-LIC)** 与 **[Gaussian-LIC2](https://arxiv.org/abs/2507.04004)**：本项目的 3DGS 紧耦合架构设计、C++/LibTorch/CUDA 高斯光栅化实现、深度补全思路以及公开数据集评测口径均深受 Gaussian-LIC / Gaussian-LIC2 启发并参考了其开源代码与基准设置。
- 同时感谢 [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)、[PromptDA](https://github.com/DepthAnything/PromptDA)、[FAST-LIVO2](https://github.com/hku-mars/FAST-LIVO2)、[Oxford Spires](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/)、[VBR](https://www.rvp-group.net/slam-dataset.html) 与 [S3E](https://github.com/PengYu-Team/S3E) 等优秀开源项目与公开数据集。

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=gaoxiang12/lightning-lm&type=date&legend=top-left)](https://www.star-history.com/#gaoxiang12/lightning-lm&type=date&legend=top-left)
