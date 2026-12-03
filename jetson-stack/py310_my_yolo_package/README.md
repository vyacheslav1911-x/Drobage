# Docker 2 — OAK-D vision and target tracking

This directory contains the Python 3.10 vision package from `leo_jazzy_py310`. Its [launch file](launch/launch_yolo_package.launch.py) starts three ROS nodes.

| Node | Role |
| --- | --- |
| [Camera](my_yolo_package/oak_camera_node.py) | Publishes OAK-D color, camera calibration, metric depth, and a separate disparity stream |
| [Inference](my_yolo_package/inference_node.py) | Uses YOLO to find a candidate and NanoTrack to follow it. Checks the box against YOLO again after 50 tracking updates. |
| [Visualizer](my_yolo_package/visualizer_node.py) | Uses the tracked box and stereo disparity to estimate forward distance, lateral error, and target coordinates |

The Leo controller in [Docker 1](../Drobage_jazzy_src) supplies `/centered` and consumes `/garbage_verified`, `/detection`, `/forward_distance`, and `/side_error`. The arm uses `/object_coords` for the pickup target. The current inference code can report `/garbage_verified` between periodic YOLO checks while tracking succeeds.

## Restore notes

The [model files](share/models) include the default `best.pt` and both NanoTrack ONNX weights. The inference node references them under `/Drobage_jazzy_310/src/my_yolo_package/share/models`. Recreate that path or update the references in a rebuilt workspace. Restore the Python 3.10 ROS environment, DepthAI, CUDA-compatible PyTorch and Ultralytics, and an OpenCV build with `TrackerNano`. The container needs access to the OAK-D over USB and ROS discovery with Docker 1.

This is a source and model snapshot. It needs the original container image or a rebuilt environment to run.
