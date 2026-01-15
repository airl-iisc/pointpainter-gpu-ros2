#ifndef GPU_FUSION_CUH
#define GPU_FUSION_CUH

#include <Eigen/Dense>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <cuda_runtime.h>

#include <thrust/device_vector.h>
#include <thrust/copy.h>

void gpu_colorize_pointcloud(
    const float* h_in_points,
    size_t num_points,
    const unsigned char* h_image_bgr,
    int image_width,
    int image_height,
    const Eigen::Affine3f& transform,
    float fx, float fy, float cx, float cy,  
    float k1, float k2, float p1, float p2, float k3,  
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr output_cloud);

#endif // GPU_FUSION_CUH