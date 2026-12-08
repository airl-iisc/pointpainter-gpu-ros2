# PointPainter-GPU-ROS2

A ROS 2 package for painting LiDAR point clouds with RGB information from camera images, which supports GPU-accelerated point painting using CUDA, with a fallback CPU implementation using OpenMP.

## Installation

Clone the repository into your ROS 2 workspace:

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
git clone <repository-url>
```

Build the package:

```bash
cd ~/ros2_ws
colcon build --packages-select pointpainter_gpu_ros2
source install/setup.bash
```

## Configuration

Before running the node, configure the sensor topic names in the launch file.

### CUDA Architecture

For GPU acceleration, configure the CUDA architecture according to your NVIDIA GPU.

In `CMakeLists.txt`, locate:

```cmake
set_target_properties(${target_name}
  PROPERTIES
  CUDA_ARCHITECTURES 86
)
```
Change `86` to the appropriate CUDA compute capability for your GPU.

## Usage

After building and sourcing the workspace, launch the node:

```bash
ros2 launch pointpainter_gpu_ros2 pointpainting_node.py
```
