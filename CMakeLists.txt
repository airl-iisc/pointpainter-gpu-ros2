cmake_minimum_required(VERSION 3.15)

project(point_painting_node
LANGUAGES CXX)

set(target_name fuse_points)

# Default to C99
if(NOT CMAKE_C_STANDARD)
set(CMAKE_C_STANDARD 99)
endif()

# Default to C++14
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 14)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(PCL 1.8 REQUIRED)
find_package(OpenCV 4.5 REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(pcl_ros REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenMP REQUIRED)
find_package(CUDA QUIET)

option(FORCE_CPU_ONLY "Force CPU-only build even if CUDA is available" OFF)

if(FORCE_CPU_ONLY)
    set(CUDA_FOUND OFF)
endif()

if(CUDA_FOUND)
  message(NOTICE "\n** FOR THE HOOMAN **\n Building FusionNode with CUDA support \n")
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_definitions(-DUSE_CUDA)
  add_executable(${target_name} src/cameraFusion.cpp src/gpuFusion.cu)
  target_link_libraries(${target_name} ${OpenCV_LIBRARIES} ${PCL_LIBRARIES} Eigen3::Eigen CUDA::cudart OpenMP::OpenMP_CXX)
  ament_target_dependencies(${target_name}  rclcpp
                                          std_msgs
                                          std_srvs
                                          sensor_msgs
                                          cv_bridge
                                          tf2_ros
                                          tf2_eigen
                                          pcl_conversions
                                          pcl_ros
                                          CUDAToolkit
                                          )
  target_include_directories(${target_name}
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:include>
  )

  set_target_properties(${target_name}
    PROPERTIES
    CUDA_ARCHITECTURES 86
  )

else()
  message(NOTICE "\n**FOR THE HOOMAN**\n Building FusionNode with OpenMP (CPU-only) support\n")
  add_executable(${target_name} src/cameraFusion.cpp)
  target_link_libraries(${target_name} ${OpenCV_LIBRARIES} ${PCL_LIBRARIES} Eigen3::Eigen OpenMP::OpenMP_CXX)
  ament_target_dependencies(${target_name}  rclcpp
                                          std_msgs
                                          std_srvs
                                          sensor_msgs
                                          cv_bridge
                                          tf2_ros
                                          tf2_eigen
                                          pcl_conversions
                                          pcl_ros
                                          )
endif()

install(TARGETS
  ${target_name}
    DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

install(
  DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
