#!/usr/bin/env bash
# One-command ROS2 colcon build script for Lightning-LM (+ optional 3DGS module)
# Usage:
#   ./scripts/build_ros2_gs3d.sh           # Build with 3DGS enabled (CUDA + LibTorch + TensorRT)
#   ./scripts/build_ros2_gs3d.sh --cpu     # Build CPU-only (ENABLE_3DGS=OFF)
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

ENABLE_3DGS="ON"
if [[ "${1:-}" == "--cpu" || "${1:-}" == "--no-3dgs" ]]; then
    ENABLE_3DGS="OFF"
fi

source /opt/ros/humble/setup.bash
cd "${WS_DIR}"

if [[ "${ENABLE_3DGS}" == "ON" ]]; then
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
    export PATH="${CUDA_HOME}/bin:${PATH}"
    TORCH_DIR="${Torch_DIR:-/home/gaoxiang/data/gaussian_lic_repro/mamba_root/envs/gaussian_lic/lib/python3.12/site-packages/torch/share/cmake/Torch}"
    TRT_ROOT="${TENSORRT_ROOT:-/home/gaoxiang/data/gaussian_lic_repro/Software/TensorRT-10.13.3.9}"
    CUDA_ARCH="${CMAKE_CUDA_ARCHITECTURES:-120}"

    colcon build --packages-select lightning \
        --cmake-args \
        -DENABLE_3DGS=ON \
        -DTorch_DIR="${TORCH_DIR}" \
        -DTENSORRT_ROOT="${TRT_ROOT}" \
        -DCUDA_TOOLKIT_ROOT_DIR="${CUDA_HOME}" \
        -DCMAKE_CUDA_COMPILER="${CUDA_HOME}/bin/nvcc" \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
        -DTORCH_CUDA_ARCH_LIST="12.0" \
        -DCMAKE_BUILD_TYPE=Release
else
    colcon build --packages-select lightning \
        --cmake-args \
        -DENABLE_3DGS=OFF \
        -DCMAKE_BUILD_TYPE=Release
fi

echo "Build succeeded (ENABLE_3DGS=${ENABLE_3DGS}). Source with:"
echo "  source /opt/ros/humble/setup.bash && source ${WS_DIR}/install/setup.bash"

