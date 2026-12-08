#ifndef FUSION_NODE_HPP_
#define FUSION_NODE_HPP_


#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include "sensor_msgs/msg/compressed_image.hpp"
#include <Eigen/Dense>
#include <chrono>
#include <omp.h>
#include <vector>
#include <mutex>
#include <variant>

#ifdef USE_CUDA
#include "point_painting_node/gpuFusion.cuh"
#endif

// Global declarations for pinned memory buffers
extern float *host_pcl_buffer_pinned;
extern unsigned char *host_image_buffer_pinned;

class FusionNode : public rclcpp::Node
{
public:
    /**
     * @brief Construct a new Fusion Node object
     */
    FusionNode();

    /**
     * @brief Destroy the Fusion Node object
     */
    ~FusionNode();

private:
    /**
     * @brief Checks if a CUDA-enabled device is available.
     * @return True if CUDA is available and compiled, false otherwise.
     */
    bool cudaAvailable();

    /**
     * @brief Loads camera intrinsic and distortion parameters from a YAML file.
     * @param file_path Path to the calibration file.
     */
    void load_camera_parameters(const std::string &file_path);

    /**
     * @brief Callback for incoming image messages. Caches the latest message.
     * @param image_msg The received image message.
     */
    void image_callback(const sensor_msgs::msg::Image::ConstSharedPtr &image_msg);
    void image_callback_compressed(const sensor_msgs::msg::CompressedImage::ConstSharedPtr &image_msg);

    /**
     * @brief Callback for incoming point cloud messages. Performs the sensor fusion.
     * @param cloud_msg The received point cloud message.
     */
    void cloud_callback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &cloud_msg);

    // ROS 2 communication members
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr publisher_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr image_sub_comp_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;

    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

    // Thread-safe storage for the latest image
    std::mutex image_mutex_;
    sensor_msgs::msg::Image::ConstSharedPtr current_image_msg_;
    sensor_msgs::msg::CompressedImage::ConstSharedPtr current_image_msg_comp;

    // Cached data for performance
    bool transform_found_{false};
    Eigen::Affine3f transform_eigen_;
    bool use_cuda_{false};

    // Camera parameters
    double fx_, fy_, cx_, cy_;
    double k1_, k2_, p1_, p2_, k3_;

    // Configurable buffer sizes
    size_t max_points_;
    int max_image_width_;
    int max_image_height_;
    bool compressed_img;
    using AnyImagePtr = std::variant<sensor_msgs::msg::Image::ConstSharedPtr, sensor_msgs::msg::CompressedImage::ConstSharedPtr>;

};

#endif // FUSION_NODE_HPP_
