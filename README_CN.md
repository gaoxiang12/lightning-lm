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

## 其他

1. 将ros1数据转换至ros2
   安装 ``` pip install -i https://pypi.tuna.tsinghua.edu.cn/simple rosbags```

   转换: ```rosbags-convert --src [你的ROS1_bag文件.bag] --dst [输出ROS2bag目录]```

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=gaoxiang12/lightning-lm&type=date&legend=top-left)](https://www.star-history.com/#gaoxiang12/lightning-lm&type=date&legend=top-left)
