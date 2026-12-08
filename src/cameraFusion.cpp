#include "point_painting_node/cameraFusion.hpp"
#include "sensor_msgs/msg/compressed_image.hpp"

// Define global pinned memory buffers
float *host_pcl_buffer_pinned = nullptr;
unsigned char *host_image_buffer_pinned = nullptr;

FusionNode::FusionNode() : Node("fusion_node")
{
    // Declare parameters
    this->declare_parameter<std::string>("image_topic", "/hdr_cam/image_raw/compressed");
    this->declare_parameter<std::string>("pointcloud_topic", "/helios/points_filtered");
    this->declare_parameter<std::string>("output_topic", "/helios_coloured_points");
    this->declare_parameter<std::string>("calibration_file", "/home/ae208_pc/Desktop/pointpainting_node/pointpainting_ws/src/pointpainter-gpu-ros2/config/orientation.yaml");
    this->declare_parameter<int>("max_points", 500000);
    this->declare_parameter<int>("max_image_width", 1920);
    this->declare_parameter<int>("max_image_height", 1080);
    this->declare_parameter<bool>("compressed_img", false);

    auto image_topic = this->get_parameter("image_topic").as_string();
    auto pointcloud_topic = this->get_parameter("pointcloud_topic").as_string();
    auto output_topic = this->get_parameter("output_topic").as_string();
    auto camera_info_file = this->get_parameter("calibration_file").as_string();
    max_points_ = this->get_parameter("max_points").as_int();
    max_image_width_ = this->get_parameter("max_image_width").as_int();
    max_image_height_ = this->get_parameter("max_image_height").as_int();
    compressed_img = this->get_parameter("compressed_img").as_bool();

    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    RCLCPP_INFO(this->get_logger(), "Subscribing to Image: %s", image_topic.c_str());
    RCLCPP_INFO(this->get_logger(), "Subscribing to PointCloud: %s", pointcloud_topic.c_str());
    RCLCPP_INFO(this->get_logger(), "Publishing to: %s", output_topic.c_str());
    RCLCPP_INFO(this->get_logger(), "Using camera info file: %s", camera_info_file.c_str());
    RCLCPP_INFO(this->get_logger(), "Max points: %zu, Max image size: %dx%d",
                max_points_, max_image_width_, max_image_height_);

    load_camera_parameters(camera_info_file);

    use_cuda_ = true;
#ifdef USE_CUDA
    if (use_cuda_)
    {
        RCLCPP_INFO(this->get_logger(), "CUDA available - using GPU acceleration");
        cudaError_t err = cudaMallocHost(&host_pcl_buffer_pinned, sizeof(float) * 4 * max_points_);
        if (err != cudaSuccess)
        {
            RCLCPP_ERROR(this->get_logger(), "Failed to allocate pinned memory for point cloud: %s", cudaGetErrorString(err));
            use_cuda_ = false;
        }

        err = cudaMallocHost(&host_image_buffer_pinned, sizeof(unsigned char) * max_image_height_ * max_image_width_ * 3);
        if (err != cudaSuccess)
        {
            RCLCPP_ERROR(this->get_logger(), "Failed to allocate pinned memory for image: %s", cudaGetErrorString(err));
            use_cuda_ = false;
            if (host_pcl_buffer_pinned)
            {
                cudaFreeHost(host_pcl_buffer_pinned);
                host_pcl_buffer_pinned = nullptr;
            }
        }
    }
#endif
    if (!use_cuda_)
    {
        RCLCPP_INFO(this->get_logger(), "CUDA not available - using OpenMP CPU acceleration");
    }

    publisher_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(output_topic, 1);

    if(compressed_img)
	{
    image_sub_comp_ = this->create_subscription<sensor_msgs::msg::CompressedImage>(
        image_topic,
        rclcpp::SensorDataQoS(),
        std::bind(&FusionNode::image_callback_compressed, this, std::placeholders::_1));
    }
    else {
        image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        image_topic,
        rclcpp::SensorDataQoS(),
        std::bind(&FusionNode::image_callback, this, std::placeholders::_1));
    }

    cloud_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
        pointcloud_topic,
        rclcpp::SensorDataQoS(),
        std::bind(&FusionNode::cloud_callback, this, std::placeholders::_1));
}

FusionNode::~FusionNode()
{
#ifdef USE_CUDA
    if (host_pcl_buffer_pinned)
        cudaFreeHost(host_pcl_buffer_pinned);
    if (host_image_buffer_pinned)
        cudaFreeHost(host_image_buffer_pinned);
#endif
}

bool FusionNode::cudaAvailable()
{
#ifdef USE_CUDA
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess || deviceCount == 0)
    {
        return false;
    }
    return true;
#else
    return false;
#endif
}

void FusionNode::load_camera_parameters(const std::string &file_path)
{
    try
    {
        cv::FileStorage fs(file_path, cv::FileStorage::READ);
        if (!fs.isOpened())
        {
            throw std::runtime_error("Could not open camera info file: " + file_path);
        }
        cv::Mat camera_matrix, dist_coeffs;
        fs["cameraMatrix"] >> camera_matrix;
        fs["distCoeffs"] >> dist_coeffs;
        fs.release();

        fx_ = camera_matrix.at<double>(0, 0);
        fy_ = camera_matrix.at<double>(1, 1);
        cx_ = camera_matrix.at<double>(0, 2);
        cy_ = camera_matrix.at<double>(1, 2);
        k1_ = dist_coeffs.at<double>(0);
        k2_ = dist_coeffs.at<double>(1);
        p1_ = dist_coeffs.at<double>(2);
        p2_ = dist_coeffs.at<double>(3);
        k3_ = dist_coeffs.at<double>(4);

        RCLCPP_INFO(this->get_logger(), "Successfully loaded camera parameters.");
        RCLCPP_INFO(this->get_logger(), "Camera params: fx=%.2f, fy=%.2f, cx=%.2f, cy=%.2f", fx_, fy_, cx_, cy_);
        RCLCPP_INFO(this->get_logger(), "Distortion: k1=%.6f, k2=%.6f, k3=%.6f, p1=%.6f, p2=%.6f", k1_, k2_, k3_, p1_, p2_);
    }
    catch (const std::exception &e)
    {
        RCLCPP_FATAL(this->get_logger(), "Failed to load camera info file: %s. Shutting down.", e.what());
        rclcpp::shutdown();
    }
}

void FusionNode::image_callback_compressed(const sensor_msgs::msg::CompressedImage::ConstSharedPtr &image_msg)
{
    std::lock_guard<std::mutex> lock(image_mutex_);
    // RCLCPP_INFO(this->get_logger(), "Image received: %dx%d, format: %s", 
    //         image_msg->image.size(), image_msg->format.c_str());
    current_image_msg_comp = image_msg;
}

void FusionNode::image_callback(const sensor_msgs::msg::Image::ConstSharedPtr &image_msg)
{
    std::lock_guard<std::mutex> lock(image_mutex_);
    // RCLCPP_INFO(this->get_logger(), "Image received: %dx%d, format: %s", 
    //         image_msg->image.size(), image_msg->format.c_str());
    current_image_msg_ = image_msg;
}

void FusionNode::cloud_callback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &cloud_msg)
{
    std::unique_lock<std::mutex> lock(image_mutex_);
    if ((compressed_img && !current_image_msg_comp) || (!compressed_img && !current_image_msg_))
    {
        RCLCPP_WARN_ONCE(this->get_logger(), "Waiting for first image to be received...");
        return;
    }
    AnyImagePtr image_msg;
    std_msgs::msg::Header image_header;

    if (compressed_img) {
        image_msg = current_image_msg_comp;
        image_header = current_image_msg_comp->header;
    } else {
        image_msg = current_image_msg_;
        image_header = current_image_msg_->header;
    }
    lock.unlock();

    auto total_start_time = std::chrono::high_resolution_clock::now();

    if (!transform_found_)
    {
        try
        {
            auto transform_stamped = tf_buffer_->lookupTransform(
                image_header.frame_id, cloud_msg->header.frame_id,
                image_header.stamp, rclcpp::Duration::from_seconds(0.1));

            Eigen::Affine3d temp_transform = tf2::transformToEigen(transform_stamped);
            transform_eigen_ = temp_transform.cast<float>();
            transform_found_ = true;

            RCLCPP_INFO(this->get_logger(), "Transform from %s to %s found and cached.",
                        cloud_msg->header.frame_id.c_str(), image_header.frame_id.c_str());
        }
        catch (const tf2::TransformException &ex)
        {
            RCLCPP_WARN(this->get_logger(), "Could not transform %s to %s: %s",
                        cloud_msg->header.frame_id.c_str(), image_header.frame_id.c_str(), ex.what());
            return;
        }
    }

    auto pre_conv_start_time = std::chrono::high_resolution_clock::now();
    cv_bridge::CvImagePtr cv_ptr;
    cv::Mat image_rgb;
    try
    {
        cv_ptr = std::visit([](const auto& msg) {
            return cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::RGB8);
        }, image_msg);

        image_rgb = cv_ptr->image;
    }
    catch (cv_bridge::Exception &e)
    {
        RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
        return;
    }

    if (image_rgb.empty())
    {
        RCLCPP_ERROR(this->get_logger(), "Image decompression resulted in empty image");
        return;
    }
    if (image_rgb.cols > max_image_width_ || image_rgb.rows > max_image_height_)
    {
        RCLCPP_WARN(this->get_logger(), "Image size (%dx%d) exceeds buffer capacity (%dx%d). Dropping frame.",
                    image_rgb.cols, image_rgb.rows, max_image_width_, max_image_height_);
        return;
    }

    size_t num_points = cloud_msg->width * cloud_msg->height;
    if (num_points > max_points_)
    {
        RCLCPP_ERROR(this->get_logger(), "Point cloud size (%zu) exceeds buffer capacity (%zu). Dropping frame.",
                     num_points, max_points_);
        return;
    }

    int x_offset = -1, y_offset = -1, z_offset = -1, intensity_offset = -1;
    for (const auto &field : cloud_msg->fields)
    {
        if (field.name == "x")
            x_offset = field.offset;
        else if (field.name == "y")
            y_offset = field.offset;
        else if (field.name == "z")
            z_offset = field.offset;
        else if (field.name == "intensity")
            intensity_offset = field.offset;
    }

    if (x_offset == -1 || y_offset == -1 || z_offset == -1)
    {
        RCLCPP_ERROR(this->get_logger(), "Required XYZ fields not found in point cloud");
        return;
    }

    auto pre_conv_end_time = std::chrono::high_resolution_clock::now();

    pcl::PointCloud<pcl::PointXYZRGB>::Ptr output_cloud(new pcl::PointCloud<pcl::PointXYZRGB>);
    auto fusion_start_time = std::chrono::high_resolution_clock::now();

#ifdef USE_CUDA
    if (use_cuda_)
    {
        const unsigned char *raw_data = cloud_msg->data.data();
        const size_t point_step = cloud_msg->point_step;

        for (size_t i = 0; i < num_points; ++i)
        {
            const unsigned char *point_data = raw_data + i * point_step;
            host_pcl_buffer_pinned[i * 4 + 0] = *reinterpret_cast<const float *>(point_data + x_offset);
            host_pcl_buffer_pinned[i * 4 + 1] = *reinterpret_cast<const float *>(point_data + y_offset);
            host_pcl_buffer_pinned[i * 4 + 2] = *reinterpret_cast<const float *>(point_data + z_offset);
            host_pcl_buffer_pinned[i * 4 + 3] = (intensity_offset != -1) ? *reinterpret_cast<const float *>(point_data + intensity_offset) : 0.0f;
        }

        memcpy(host_image_buffer_pinned, image_rgb.data, sizeof(unsigned char) * image_rgb.total() * image_rgb.elemSize());

        gpu_colorize_pointcloud(
            host_pcl_buffer_pinned, num_points, host_image_buffer_pinned,
            image_rgb.cols, image_rgb.rows, transform_eigen_,
            static_cast<float>(fx_), static_cast<float>(fy_), static_cast<float>(cx_), static_cast<float>(cy_),
            static_cast<float>(k1_), static_cast<float>(k2_), static_cast<float>(p1_), static_cast<float>(p2_), static_cast<float>(k3_),
            output_cloud);
    }
    else
#endif
    {
        const unsigned char *raw_data = cloud_msg->data.data();
        const size_t point_step = cloud_msg->point_step;
        std::vector<pcl::PointXYZI> parsed_points(num_points);

        for (size_t i = 0; i < num_points; ++i)
        {
            const unsigned char *point_data = raw_data + i * point_step;
            parsed_points[i].x = *reinterpret_cast<const float *>(point_data + x_offset);
            parsed_points[i].y = *reinterpret_cast<const float *>(point_data + y_offset);
            parsed_points[i].z = *reinterpret_cast<const float *>(point_data + z_offset);
            parsed_points[i].intensity = (intensity_offset != -1) ? *reinterpret_cast<const float *>(point_data + intensity_offset) : 0.0f;
        }

        std::vector<pcl::PointCloud<pcl::PointXYZRGB>> thread_local_clouds(omp_get_max_threads());
        const pcl::PointXYZI *input_points = parsed_points.data();

#pragma omp parallel for
        for (size_t i = 0; i < num_points; ++i)
        {
            const auto &pt_orig = input_points[i];
            Eigen::Vector3f pt_transformed = transform_eigen_ * Eigen::Vector3f(pt_orig.x, pt_orig.y, pt_orig.z);

            if (pt_transformed.z() <= 0.1)
                continue;

            float x_norm = pt_transformed.x() / pt_transformed.z();
            float y_norm = pt_transformed.y() / pt_transformed.z();
            if (std::abs(x_norm) > 10.0 || std::abs(y_norm) > 10.0)
                continue;

            float r2 = x_norm * x_norm + y_norm * y_norm;
            float r4 = r2 * r2;
            float r6 = r4 * r2;
            float x_dist = x_norm * (1 + k1_ * r2 + k2_ * r4 + k3_ * r6) + 2 * p1_ * x_norm * y_norm + p2_ * (r2 + 2 * x_norm * x_norm);
            float y_dist = y_norm * (1 + k1_ * r2 + k2_ * r4 + k3_ * r6) + p1_ * (r2 + 2 * y_norm * y_norm) + 2 * p2_ * x_norm * y_norm;

            int u = static_cast<int>(fx_ * x_dist + cx_ + 0.5f);
            int v = static_cast<int>(fy_ * y_dist + cy_ + 0.5f);

            if (u >= 0 && u < image_rgb.cols && v >= 0 && v < image_rgb.rows)
            {
                const cv::Vec3b &color = image_rgb.at<cv::Vec3b>(v, u);
                pcl::PointXYZRGB pt_out;
                pt_out.x = pt_orig.x;
                pt_out.y = pt_orig.y;
                pt_out.z = pt_orig.z;
                pt_out.r = color[2];
                pt_out.g = color[1];
                pt_out.b = color[0];
                thread_local_clouds[omp_get_thread_num()].points.push_back(pt_out);
            }
        }

        size_t total_points = 0;
        for (const auto &cloud : thread_local_clouds)
            total_points += cloud.points.size();
        output_cloud->points.reserve(total_points);
        for (const auto &cloud : thread_local_clouds)
        {
            output_cloud->points.insert(output_cloud->points.end(), cloud.points.begin(), cloud.points.end());
        }
    }

    auto fusion_end_time = std::chrono::high_resolution_clock::now();

    auto pub_start_time = std::chrono::high_resolution_clock::now();
    sensor_msgs::msg::PointCloud2 output_msg;
    pcl::toROSMsg(*output_cloud, output_msg);
    output_msg.header = cloud_msg->header;
    publisher_->publish(output_msg);
    auto pub_end_time = std::chrono::high_resolution_clock::now();

    auto total_end_time = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double, std::milli> pre_conv_duration = pre_conv_end_time - pre_conv_start_time;
    std::chrono::duration<double, std::milli> fusion_duration = fusion_end_time - fusion_start_time;
    std::chrono::duration<double, std::milli> pub_duration = pub_end_time - pub_start_time;
    std::chrono::duration<double, std::milli> total_duration = total_end_time - total_start_time;

    RCLCPP_DEBUG(this->get_logger(), "--- Processing Times (ms) [%s] ---", use_cuda_ ? "CUDA" : "OpenMP");
    RCLCPP_DEBUG(this->get_logger(), "Host Pre-Fusion:  %.2f", pre_conv_duration.count());
    RCLCPP_DEBUG(this->get_logger(), "Fusion:           %.2f", fusion_duration.count());
    RCLCPP_DEBUG(this->get_logger(), "Publishing:       %.2f", pub_duration.count());
    RCLCPP_DEBUG(this->get_logger(), "Total Callback:   %.2f", total_duration.count());
    RCLCPP_DEBUG(this->get_logger(), "Output points:    %zu", output_cloud->points.size());
}

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);

    auto node = std::make_shared<FusionNode>();

    // Use a MultiThreadedExecutor to allow callbacks to run on different threads,
    // which is beneficial for handling concurrent sensor data.
    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    executor.spin();

    rclcpp::shutdown();
    return 0;
}
