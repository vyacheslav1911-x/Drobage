# Docker 1 — Navigation, mission, and arm

This directory contains the main ROS 2 Jazzy workspace from `leo_jazzy`. The [mission manager](../manager_ws_src), [LD19 driver](../ldlidar_src), and [RoArm workspace](../robot_eblan_src) are saved alongside it. The [frontier explorer](../exploration_src) is a separate alternative to the mission manager’s built-in exploration.

## Launch files

| Launch file | What it starts |
| --- | --- |
| [launch_all.launch.py](navigation_package/launch/launch_all.launch.py) | BNO085 IMU and hardware, then localization, Nav2, the Leo approach controller, and the mission manager |
| [launch_hardware.launch.py](navigation_package/launch/launch_hardware.launch.py) | LD19 LiDAR and the adapter from `/merged_odom` to `/odometry` |
| [launch_lidar.launch.py](navigation_package/launch/launch_lidar.launch.py) | SLAM Toolbox, the EKF, and the static IMU transform |
| [launch_nav2.launch.py](navigation_package/launch/launch_nav2.launch.py) | Nav2 planner, controller, navigator, behavior server, and lifecycle manager |
| [launch_arm.launch.py](../robot_eblan_src/roarm_moveit_config/launch/launch_arm.launch.py) | MoveIt, the pickup node, and the RoArm serial driver. Start this separately for pickup. |

The [EKF configuration](navigation_package/share/config/ekf_node.yaml) takes position and forward velocity from `/odometry` and expects yaw rate on `/imu_bno/data`. Its `odom → base_link` transform helps SLAM Toolbox place LiDAR scans into `/map`. Nav2 uses that map and live `/scan` observations to plan and avoid obstacles. The rover must supply upstream `/merged_odom` and receive `/cmd_vel`.

For pickup, [Docker 2](../py310_my_yolo_package) supplies target position and verification. The Leo controller pauses navigation, approaches the target, and signals the arm when the base stops.

## Restore notes

The launch files reference original container paths such as `/Drobage_jazzy/src`, `/robot_eblan/src`, `/ldlidar_ros2_binning/src`, and `/joanna/bno085_node.py`. Restore those paths or update the launch files in your rebuilt workspace. The IMU script and installed dependencies need a separate backup. Before a hardware run, check the IMU topic name, the ROS domain shared with the rover and vision nodes, and serial device assignments. The saved defaults are `/dev/ttyUSB0` for the LiDAR and `/dev/ttyUSB1` for the arm.

This is a source snapshot. It needs the original container image or a rebuilt environment to run.
