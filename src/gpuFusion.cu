#include "point_painting_node/gpuFusion.cuh"

// Device-side matrix multiplication for 4x4 transformation
__device__ void transform_point(
    const float* point, 
    const float* transform_matrix, 
    float* result)
{
    result[0] = transform_matrix[0] * point[0] + transform_matrix[1] * point[1] + 
                transform_matrix[2] * point[2] + transform_matrix[3];
    result[1] = transform_matrix[4] * point[0] + transform_matrix[5] * point[1] + 
                transform_matrix[6] * point[2] + transform_matrix[7];
    result[2] = transform_matrix[8] * point[0] + transform_matrix[9] * point[1] + 
                transform_matrix[10] * point[2] + transform_matrix[11];
}

__global__ void colorize_kernel(
    const float* in_points,
    unsigned char* out_colors,
    char* validity_flags,
    const unsigned char* d_image,
    const int image_width,
    const int image_height,
    const float* transform_matrix,
    const float fx, const float fy, const float cx, const float cy,
    const float k1, const float k2, const float p1, const float p2, const float k3,
    const size_t num_points)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    const float* pt_orig = &in_points[idx * 4];
    
    // Transform the point
    float pt_transformed[3];
    float point_homogeneous[4] = {pt_orig[0], pt_orig[1], pt_orig[2], 1.0f};
    transform_point(point_homogeneous, transform_matrix, pt_transformed);

    // Initialize as invalid
    validity_flags[idx] = 0;
    out_colors[idx * 3] = 0;
    out_colors[idx * 3 + 1] = 0;
    out_colors[idx * 3 + 2] = 0;

    if (pt_transformed[2] <= 0.1f) {
        return;
    }

    float x_norm = pt_transformed[0] / pt_transformed[2];
    float y_norm = pt_transformed[1] / pt_transformed[2];
    
    if (fabsf(x_norm) > 10.0f || fabsf(y_norm) > 10.0f) {
        return;
    }
    
    // Apply distortion correction
    float r2 = x_norm * x_norm + y_norm * y_norm;
    float r4 = r2 * r2;
    float r6 = r4 * r2;
    
    float x_dist = x_norm * (1.0f + k1 * r2 + k2 * r4 + k3 * r6) + 
                   2.0f * p1 * x_norm * y_norm + p2 * (r2 + 2.0f * x_norm * x_norm);
    float y_dist = y_norm * (1.0f + k1 * r2 + k2 * r4 + k3 * r6) + 
                   p1 * (r2 + 2.0f * y_norm * y_norm) + 2.0f * p2 * x_norm * y_norm;
    
    // Project to image coordinates
    int u = __float2int_rn(fx * x_dist + cx);
    int v = __float2int_rn(fy * y_dist + cy);
    
    // Check bounds and sample color
    if (u >= 0 && u < image_width && v >= 0 && v < image_height) {
        int img_idx = v * image_width * 3 + u * 3;
        out_colors[idx * 3] = d_image[img_idx];
        out_colors[idx * 3 + 1] = d_image[img_idx + 1];
        out_colors[idx * 3 + 2] = d_image[img_idx + 2];
        
        validity_flags[idx] = 1;
    }
}

void gpu_colorize_pointcloud(
    const float* h_in_points,
    size_t num_points,
    const unsigned char* h_image,
    int image_width,
    int image_height,
    const Eigen::Affine3f& transform,
    float fx, float fy, float cx, float cy,
    float k1, float k2, float p1, float p2, float k3,
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr output_cloud)
{
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    float transform_matrix[16];
    Eigen::Matrix4f transform_4x4 = transform.matrix();
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            transform_matrix[i * 4 + j] = transform_4x4(i, j);
        }
    }

    float* d_transform_matrix;
    cudaMalloc(&d_transform_matrix, sizeof(float) * 16);
    cudaMemcpyAsync(d_transform_matrix, transform_matrix, sizeof(float) * 16, 
                   cudaMemcpyHostToDevice, stream);

    float* d_in_points;
    cudaMalloc(&d_in_points, sizeof(float) * 4 * num_points);
    cudaMemcpyAsync(d_in_points, h_in_points, sizeof(float) * 4 * num_points, 
                   cudaMemcpyHostToDevice, stream);
    
    unsigned char* d_image;
    cudaMalloc(&d_image, sizeof(unsigned char) * image_width * image_height * 3);
    cudaMemcpyAsync(d_image, h_image, sizeof(unsigned char) * image_width * image_height * 3, 
                   cudaMemcpyHostToDevice, stream);

    unsigned char* d_out_colors;
    char* d_validity_flags;
    cudaMalloc(&d_out_colors, sizeof(unsigned char) * 3 * num_points);
    cudaMalloc(&d_validity_flags, sizeof(char) * num_points);

    int threadsPerBlock = 256;
    int numBlocks = (num_points + threadsPerBlock - 1) / threadsPerBlock;
    colorize_kernel<<<numBlocks, threadsPerBlock, 0, stream>>>(
        d_in_points, d_out_colors, d_validity_flags, d_image,
        image_width, image_height, d_transform_matrix,
        fx, fy, cx, cy, k1, k2, p1, p2, k3, num_points);
    
    cudaError_t kernel_error = cudaGetLastError();
    if (kernel_error != cudaSuccess) {
        fprintf(stderr, "CUDA kernel launch error: %s\n", cudaGetErrorString(kernel_error));
    }

    unsigned char* h_out_colors = (unsigned char*)malloc(sizeof(unsigned char) * 3 * num_points);
    char* h_validity_flags = (char*)malloc(sizeof(char) * num_points);
    
    cudaMemcpyAsync(h_out_colors, d_out_colors, sizeof(unsigned char) * 3 * num_points, 
                   cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_validity_flags, d_validity_flags, sizeof(char) * num_points, 
                   cudaMemcpyDeviceToHost, stream);

    cudaStreamSynchronize(stream);

    output_cloud->points.clear();
    
    size_t valid_count = 0;
    for (size_t i = 0; i < num_points; ++i) {
        if (h_validity_flags[i]) {
            valid_count++;
        }
    }
    output_cloud->points.reserve(valid_count);

    for (size_t i = 0; i < num_points; ++i) {
        if (h_validity_flags[i]) {
            pcl::PointXYZRGB pt_out;
            pt_out.x = h_in_points[i*4];
            pt_out.y = h_in_points[i*4+1];
            pt_out.z = h_in_points[i*4+2];
            pt_out.r = h_out_colors[i*3];
            pt_out.g = h_out_colors[i*3+1];
            pt_out.b = h_out_colors[i*3+2];
            output_cloud->points.push_back(pt_out);
        }
    }
    
    output_cloud->width = output_cloud->points.size();
    output_cloud->height = 1;
    output_cloud->is_dense = false;

    free(h_out_colors);
    free(h_validity_flags);
    cudaFree(d_in_points);
    cudaFree(d_out_colors);
    cudaFree(d_validity_flags);
    cudaFree(d_image);
    cudaFree(d_transform_matrix);
    cudaStreamDestroy(stream);
}