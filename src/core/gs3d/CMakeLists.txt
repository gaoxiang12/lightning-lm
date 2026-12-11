# Independent 3DGS library for Lightning-LM (enabled via -DENABLE_3DGS=ON)

if(NOT DEFINED Torch_DIR)
    if(DEFINED ENV{Torch_DIR})
        set(Torch_DIR "$ENV{Torch_DIR}")
    elseif(EXISTS "/home/gaoxiang/data/gaussian_lic_repro/mamba_root/envs/gaussian_lic/lib/python3.12/site-packages/torch/share/cmake/Torch")
        set(Torch_DIR "/home/gaoxiang/data/gaussian_lic_repro/mamba_root/envs/gaussian_lic/lib/python3.12/site-packages/torch/share/cmake/Torch")
    endif()
endif()
find_package(Torch REQUIRED)

if(NOT DEFINED TENSORRT_ROOT)
    if(DEFINED ENV{TENSORRT_ROOT})
        set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}")
    elseif(EXISTS "/home/gaoxiang/data/gaussian_lic_repro/Software/TensorRT-10.13.3.9")
        set(TENSORRT_ROOT "/home/gaoxiang/data/gaussian_lic_repro/Software/TensorRT-10.13.3.9")
    endif()
endif()
set(TENSORRT_INCLUDE_DIR "${TENSORRT_ROOT}/include")
set(TENSORRT_LIB_DIR "${TENSORRT_ROOT}/lib")

if(NOT DEFINED CUDA_TOOLKIT_ROOT_DIR)
    if(DEFINED ENV{CUDA_HOME})
        set(CUDA_TOOLKIT_ROOT_DIR "$ENV{CUDA_HOME}")
    elseif(EXISTS "/usr/local/cuda")
        set(CUDA_TOOLKIT_ROOT_DIR "/usr/local/cuda")
    endif()
endif()
set(CUDA_INCLUDE_DIRS "${CUDA_TOOLKIT_ROOT_DIR}/include")
set(CUDA_LIB_DIR "${CUDA_TOOLKIT_ROOT_DIR}/lib64")

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120)
endif()
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(Python3 COMPONENTS Interpreter Development NumPy REQUIRED)
find_package(OpenMP)

set(TENSORRT_LIBS
    ${TENSORRT_LIB_DIR}/libnvinfer.so
    ${TENSORRT_LIB_DIR}/libnvonnxparser.so
    ${TENSORRT_LIB_DIR}/libnvinfer_plugin.so
)
if(EXISTS "${TENSORRT_LIB_DIR}/libnvparsers.so")
    list(APPEND TENSORRT_LIBS ${TENSORRT_LIB_DIR}/libnvparsers.so)
endif()

add_library(${PROJECT_NAME}.gs3d SHARED
    gs_mapping.cc
    gaussian.cpp
    ndt_anchor.cc
    ndt_transform.cu
    planar_atlas.cc
    planar_atlas_kernel.cu
    lidar_cam_sync.cc
    depth_completer.cpp
    viewer_c_api.cpp
    tinyply.cpp
    simple-knn/spatial.cu
    simple-knn/simple_knn.cu
    fused-ssim/ssim.cu
    rasterizer/renderer.cpp
    rasterizer/rasterizer.cpp
    rasterizer/rasterize_points.cu
    rasterizer/cuda_rasterizer/adam.cu
    rasterizer/cuda_rasterizer/forward.cu
    rasterizer/cuda_rasterizer/backward.cu
    rasterizer/cuda_rasterizer/rasterizer_impl.cu
)

target_include_directories(${PROJECT_NAME}.gs3d PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/thirdparty
    ${OpenCV_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIRS}
    ${PCL_INCLUDE_DIRS}
    ${GLOG_INCLUDE_DIRS}
    ${TENSORRT_INCLUDE_DIR}
    ${CUDA_INCLUDE_DIRS}
    ${Python3_INCLUDE_DIRS}
)

# Relax strict warnings on third-party CUDA/TRT kernels
target_compile_options(${PROJECT_NAME}.gs3d PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-Wno-unused-parameter;-Wno-sign-compare;-Wno-deprecated-declarations;-Wno-reorder;-Wno-pedantic>"
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--use_fast_math>"
)

target_link_libraries(${PROJECT_NAME}.gs3d PRIVATE
    ${TORCH_LIBRARIES}
    ${OpenCV_LIBS}
    ${yaml-cpp_LIBRARIES}
    ${Python3_LIBRARIES}
    glog
    ${CUDA_LIB_DIR}/libcudart.so
    ${TENSORRT_LIBS}
    $<$<BOOL:${OpenMP_CXX_FOUND}>:OpenMP::OpenMP_CXX>
)

# Embed runtime search paths for LibTorch, TensorRT, and CUDA
get_filename_component(TORCH_CMAKE_PARENT "${Torch_DIR}/../../.." ABSOLUTE)
set(GS3D_RPATHS "${TORCH_CMAKE_PARENT}/lib;${TENSORRT_LIB_DIR};${CUDA_LIB_DIR}")
file(GLOB NVIDIA_PY_LIB_DIRS "${TORCH_CMAKE_PARENT}/../nvidia/*/lib")
foreach(d ${NVIDIA_PY_LIB_DIRS})
    list(APPEND GS3D_RPATHS "${d}")
endforeach()
set_target_properties(${PROJECT_NAME}.gs3d PROPERTIES
    BUILD_RPATH "${GS3D_RPATHS}"
    INSTALL_RPATH "${GS3D_RPATHS}"
    INSTALL_RPATH_USE_LINK_PATH TRUE
)

install(TARGETS ${PROJECT_NAME}.gs3d DESTINATION lib)
