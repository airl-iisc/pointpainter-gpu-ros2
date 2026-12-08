import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode


def generate_launch_description():
    pkg_arena_camera = get_package_share_directory('point_painting_node')

    multi_cam_config = os.path.join(
        pkg_arena_camera,
        'config',
        'orientation.yaml'
    )

    log_level_arg = DeclareLaunchArgument(
        'log_level',
        default_value='info',
        description='Logging level for the container (debug, info, warn, error, fatal)'
    )
    log_level = LaunchConfiguration('log_level')

    point_painting_node = Node(
        package='point_painting_node',
        executable='fuse_points',  # make sure this matches your entrypoint
        name='point_painting_node',
        output='screen',
        parameters=[{'calibration_file': multi_cam_config,
                     'image_topic': "/hdr_cam/image_raw/compressed",
                     'pointcloud_topic': "/helios/points",
                     'output_topic': "/coloured_points",
                     'compressed_img': True}],
        arguments=['--ros-args', '--log-level', log_level],
    )

    return LaunchDescription([
        log_level_arg,
        point_painting_node
    ])
