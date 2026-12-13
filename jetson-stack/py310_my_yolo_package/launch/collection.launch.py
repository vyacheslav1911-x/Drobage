"""Start the Python 3.10 camera and Gemini/NanoTrack collection coordinator."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('enable_yolo_fallback', default_value='false'),
        DeclareLaunchArgument('scan_interval', default_value='15.0'),
        Node(package='my_yolo_package', executable='oak_camera_node', name='camera'),
        Node(package='my_yolo_package', executable='collection_node', name='inference',
             output='screen', parameters=[{
                 'enable_yolo_fallback': ParameterValue(
                     LaunchConfiguration('enable_yolo_fallback'), value_type=bool),
                 'scan_interval': ParameterValue(LaunchConfiguration('scan_interval'), value_type=float),
             }]),
    ])
