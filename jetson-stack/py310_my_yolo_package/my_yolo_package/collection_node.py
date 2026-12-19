"""Coordinate the existing mission manager and arm using timestamped RGB-D frames."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from queue import Queue, Empty, Full
from threading import Event, Lock
import math
import os
import time
from functools import partial

import cv2
import message_filters
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, Twist
from nav_msgs.msg import Odometry
from PIL import Image as PILImage
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from vision_msgs.msg import Detection2D, Detection2DArray

from .detection_worker import DetectionWorker
from .trash_detection import GeminiDetector, YoloFallbackDetector, select_candidate


class LazyDetector:
    """Construct clients inside the worker so startup errors follow the retry policy."""
    def __init__(self, factory):
        self.factory = factory
        self.client = None

    def detect(self, frame):
        if self.client is None:
            self.client = self.factory()
        return self.client.detect(frame)


def distance(depth, box):
    x, y, xx, yy = box
    if not (0 <= x < xx <= depth.shape[1] and 0 <= y < yy <= depth.shape[0]):
        return None
    # Prefer the interior of the box to reduce background samples near its edges.
    dx, dy = (xx - x) // 4, (yy - y) // 4
    roi = depth[y+dy:yy-dy, x+dx:xx-dx]
    samples = roi[np.isfinite(roi) & (roi > 0)]
    return float(np.median(samples)) if samples.size >= max(4, roi.size // 2) else None


def overlap(a, b):
    area = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return area / max(1, (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])-area)


class TrackingSession:
    """One detection snapshot and its ordered stream of synchronized frames."""

    def __init__(self, capacity):
        self.frames = Queue(maxsize=capacity)
        self.cancelled = Event()
        self.lock = Lock()
        self.latest = None

    def track(self, make_tracker, snapshot, box, threshold, max_gap_ns):
        tracker = make_tracker()
        x, y, right, bottom = box
        tracker.init(snapshot[1], (x, y, right-x, bottom-y))
        previous = snapshot[0]
        while not self.cancelled.is_set():
            try:
                frame = self.frames.get(timeout=0.1)
            except Empty:
                continue
            if not 0 < frame[0] - previous <= max_gap_ns:
                raise ValueError('Gap in tracking frames')
            previous = frame[0]
            ok, rect = tracker.update(frame[1])
            if not ok or not tracker.getTrackingScore() >= threshold:
                raise ValueError('Lost NanoTrack target')
            x, y, w, h = map(int, rect)
            box = (x, y, x+w, y+h)
            if not (0 <= x < x+w <= frame[1].shape[1] and
                    0 <= y < y+h <= frame[1].shape[0]):
                raise ValueError('Invalid tracking box')
            with self.lock:
                self.latest = (frame, box)


class Collection(Node):
    def __init__(self):
        super().__init__('inference')
        param = lambda name, default: self.declare_parameter(name, default).value
        self.interval = param('scan_interval', 15.0)
        self.threshold = param('tracking_threshold', 0.65)
        models = os.path.join(get_package_share_directory('my_yolo_package'), 'models')
        fallback = None
        if param('enable_yolo_fallback', False):
            fallback = LazyDetector(partial(YoloFallbackDetector, os.path.join(models, 'best.pt'), classes=[1, 16, 17]))
        self.worker = DetectionWorker(LazyDetector(GeminiDetector), fallback=fallback)
        self.params = cv2.TrackerNano_Params()
        self.params.backbone = os.path.join(models, 'nanotrack_backbone_sim.onnx')
        self.params.neckhead = os.path.join(models, 'nanotrack_head_sim.onnx')
        self.prefer_cuda = param('prefer_cuda', True)
        self.buffer_bytes = int(param('tracking_buffer_mib', 192) * 1024**2)
        self.max_gap_ns = int(param('max_tracking_gap_s', 0.15) * 1e9)
        self.live_age_ns = int(param('max_tracking_age_s', 0.15) * 1e9)
        self.recheck = param('approach_recheck_s', 3.0)
        self.executor_pool = ThreadPoolExecutor(max_workers=2)
        self.recent = deque(maxlen=16)
        self.correction = self.correction_future = None
        self.correction_frame = self.reference_box = None
        self.session = self.tracking_future = None
        self.use_cuda = False
        if self.prefer_cuda:
            try:
                targets = cv2.dnn.getAvailableTargets(cv2.dnn.DNN_BACKEND_CUDA)
                self.use_cuda = cv2.dnn.DNN_TARGET_CUDA in targets
            except (AttributeError, cv2.error):
                pass
        self.get_logger().info('NanoTrack backend requested: ' + ('CUDA' if self.use_cuda else 'CPU'))
        self.phase = 'explore'
        self.next_scan = time.monotonic() + self.interval
        self.generation = 0
        self.frame = self.snapshot = self.box = None
        self.label = None
        self.processed = -1
        self.paused = False
        self.pause_time = self.still_since = self.odom_time = -math.inf
        self.bridge = CvBridge()
        self.pubs = {name: self.create_publisher(kind, name, 1) for name, kind in [
            ('cancel_nav', Bool), ('resume_exploration', Bool), ('stop', Bool),
            ('detection', Bool), ('cmd_vel', Twist), ('object_coords', Point),
            ('detections', Detection2DArray), ('annotated_image', Image)]}
        self.create_subscription(Bool, 'collection_nav_paused', self.pause_ack, 1)
        self.create_subscription(Odometry, 'odometry', self.odometry, 1)
        self.create_subscription(Bool, 'executing_xyz', self.arm, 1)
        self.rgb = message_filters.Subscriber(self, Image, 'image_raw')
        self.depth = message_filters.Subscriber(self, Image, 'image_depth')
        self.sync = message_filters.TimeSynchronizer([self.rgb, self.depth], 4)
        self.sync.registerCallback(self.images)
        self.timer = self.create_timer(0.1, self.tick)

    def images(self, rgb, depth):
        stamp = rgb.header.stamp
        key = stamp.sec * 10**9 + stamp.nanosec
        if self.frame and key <= self.frame[0]:
            return
        color = self.bridge.imgmsg_to_cv2(rgb, 'bgr8')
        metres = self.bridge.imgmsg_to_cv2(depth, '32FC1')
        if color.shape[:2] == metres.shape:
            self.frame = (key, color, metres, rgb.header)
            if self.session is not None:
                self.recent.append(self.frame)
                try:
                    if self.correction is not None:
                        self.correction.frames.put_nowait(self.frame)
                    self.session.frames.put_nowait(self.frame)
                except Full:
                    self.get_logger().warn('Tracking buffer full')
                    self.finish()

    def odometry(self, msg):
        v = msg.twist.twist
        now = time.monotonic()
        if abs(v.linear.x) < .02 and abs(v.linear.y) < .02 and abs(v.angular.z) < .03:
            if now-self.odom_time > .5 or self.still_since == -math.inf:
                self.still_since = now
        else:
            self.still_since = -math.inf
        self.odom_time = now

    def pause_ack(self, msg):
        self.paused = msg.data
        self.pause_time = time.monotonic()

    def flag(self, topic, value):
        self.pubs[topic].publish(Bool(data=value))

    def drive(self, forward=0., turn=0.):
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = forward, turn
        self.pubs['cmd_vel'].publish(cmd)

    def clear_tracking(self):
        if self.correction is not None:
            self.correction.cancelled.set()
        self.correction = self.correction_future = None
        self.correction_frame = self.reference_box = None
        self.recent.clear()
        if self.session is not None:
            self.session.cancelled.set()
        self.session = self.tracking_future = None
        self.snapshot = None

    def make_tracker(self):
        params = cv2.TrackerNano_Params()
        params.backbone = self.params.backbone
        params.neckhead = self.params.neckhead
        params.backend = cv2.dnn.DNN_BACKEND_CUDA if self.use_cuda else cv2.dnn.DNN_BACKEND_OPENCV
        params.target = cv2.dnn.DNN_TARGET_CUDA if self.use_cuda else cv2.dnn.DNN_TARGET_CPU
        return cv2.TrackerNano_create(params)

    def start_correction(self, frame, box):
        # The reference box and detector input belong to precisely the same exposure.
        if not any(item[0] == frame[0] for item in self.recent):
            return
        capacity = self.buffer_bytes // (frame[1].nbytes + frame[2].nbytes)
        session = TrackingSession(capacity)
        for item in self.recent:
            if item[0] > frame[0]:
                session.frames.put_nowait(item)
        generation = self.generation + 1
        if self.worker.start(generation, PILImage.fromarray(frame[1][:,:,::-1])):
            self.generation = generation
            self.correction = session
            self.correction_frame = frame
            self.reference_box = box

    def update_correction(self, now):
        if self.correction_future is None:
            result = self.worker.poll()
            if result is None:
                return
            if result.error or result.generation != self.generation:
                raise ValueError('Correction request failed or expired')
            matches = [(overlap(self.reference_box, c.box), c) for c in result.result.candidates
                       if c.label == self.label and overlap(self.reference_box, c.box) >= .3]
            if not matches:
                raise ValueError('Correction could not confirm target')
            target = max(matches, key=lambda match: match[0])[1]
            self.correction_future = self.executor_pool.submit(
                self.correction.track, self.make_tracker, self.correction_frame, target.box,
                self.threshold, self.max_gap_ns)
            self.correction_deadline = now + 3.0
        if self.correction_future.done():
            self.correction_future.result()
            raise ValueError('Correction tracker ended')
        with self.correction.lock:
            latest = self.correction.latest
        if latest:
            stamp = latest[0][0]
            age = self.get_clock().now().nanoseconds - stamp
            if stamp >= self.processed and 0 <= age <= self.live_age_ns:
                if distance(latest[0][2], latest[1]) is None:
                    raise ValueError('Corrected box has invalid depth')
                self.session.cancelled.set()
                self.session, self.tracking_future = self.correction, self.correction_future
                self.correction = self.correction_future = None
                self.correction_frame = self.reference_box = None
                self.processed = -1
                self.next_recheck = now + self.recheck
                return
        if now > self.correction_deadline:
            raise ValueError('Correction replay did not catch up')

    def arm(self, msg):
        if msg.data:
            self.clear_tracking()
            self.phase = 'picking'
        elif self.phase == 'picking':
            self.finish()

    def finish(self):
        self.clear_tracking()
        self.drive()
        self.flag('stop', False)
        self.flag('detection', False)
        self.flag('resume_exploration', True)
        self.phase = 'explore'
        self.box = self.label = None
        self.next_scan = time.monotonic() + self.interval

    def settle(self, purpose):
        self.clear_tracking()
        self.phase, self.purpose = 'settle', purpose
        self.settle_start = time.monotonic()
        self.flag('stop', False)
        self.flag('detection', False)
        self.drive()

    def fresh(self):
        return self.frame and 0 <= self.get_clock().now().nanoseconds-self.frame[0] < 500_000_000

    def tick(self):
        try:
            self.step()
        except Exception as exc:
            self.get_logger().error(f'Collection failed: {exc}')
            self.finish()

    def step(self):
        now = time.monotonic()
        if self.phase == 'explore':
            self.worker.poll()  # Discard a completed request from an abandoned scan.
            if now >= self.next_scan:
                self.flag('cancel_nav', True)
                self.settle('search')
            return
        if self.phase == 'picking':
            self.drive()
            self.flag('stop', False)
            return
        # The mission manager acknowledges only after the Nav2 goal has ended.
        if not self.paused or now-self.pause_time > .5:
            self.flag('cancel_nav', True)
            self.drive()
            self.flag('stop', False)
            return
        if self.phase == 'settle':
            self.worker.poll()  # Drain any abandoned approach correction.
            self.drive()
            if now-self.odom_time > .5 or self.still_since == -math.inf:
                return
            if now-max(self.still_since, self.settle_start) < .5 or not self.fresh():
                return
            self.capture_time = now
            self.snapshot = self.frame
            self.generation += 1
            if self.worker.start(self.generation, PILImage.fromarray(self.snapshot[1][:,:,::-1])):
                frame_bytes = self.snapshot[1].nbytes + self.snapshot[2].nbytes
                capacity = self.buffer_bytes // frame_bytes
                if capacity < 1:
                    raise ValueError('Tracking buffer too small for one frame')
                self.session = TrackingSession(capacity)
                self.phase = 'request'
            return
        if self.phase == 'request':
            self.drive()
            # Motion during a cloud request invalidates the association with its snapshot.
            if now-self.odom_time > .5 or self.still_since > self.capture_time or self.still_since == -math.inf:
                self.finish()
                return
            result = self.worker.poll()
            if result:
                self.accept(result, now)
            return
        if self.tracking_future.done():
            try:
                self.tracking_future.result()
            except cv2.error:
                if self.use_cuda:
                    self.use_cuda = False
                    self.get_logger().warn('OpenCV tracking error; next attempt uses CPU')
                raise
            self.finish()
            return
        if not self.fresh():
            self.finish()
            return
        if self.correction is not None:
            self.update_correction(now)
        with self.session.lock:
            latest = self.session.latest
        if latest is None or self.get_clock().now().nanoseconds - latest[0][0] > self.live_age_ns:
            self.drive()
            self.flag('stop', False)
            if now > self.catchup_deadline:
                self.finish()
            return
        frame, box = latest
        if frame[0] == self.processed:
            return
        if self.processed == self.snapshot[0]:
            self.next_recheck = now + self.recheck
        self.processed = frame[0]
        self.catchup_deadline = now + 3.0
        z = distance(frame[2], box)
        if z is None:
            self.finish()
            return
        self.box = box
        self.observe(box, z, frame)
        x, y, right, bottom = box
        error = (x + right)/2 - frame[1].shape[1]/2
        close = abs(error) <= 20 and z <= .4
        if self.phase == 'ready' and close:
            self.drive()
            self.flag('stop', True)  # Existing arm requires repeated pick-ready ticks.
        elif close:
            self.settle('verify')
        else:
            self.phase = 'track'
            if self.correction is None and self.recheck > 0 and now >= self.next_recheck:
                self.start_correction(frame, box)
            self.flag('stop', False)
            if abs(error) > 20:
                self.drive(turn=-math.copysign(.1, error))
            else:
                self.drive(forward=.1)

    def accept(self, result, now):
        self.get_logger().info(f'Detector {result.source or "error"}: {result.elapsed_seconds:.2f}s, {result.attempts} Gemini attempt(s)')
        if result.error or result.generation != self.generation:
            self.get_logger().warn(result.error or 'Expired request')
            self.finish()
            return
        _, rgb, depth, _ = self.snapshot
        candidates = result.result.candidates
        if self.purpose == 'verify' and self.box:
            # Reacquisition must match the last target, even when another item is nearer.
            candidates = [c for c in candidates if overlap(self.box, c.box) >= .3 and c.label == self.label]
        distances = {i: distance(depth, c.box) for i,c in enumerate(candidates)}
        target = select_candidate(candidates, rgb.shape[1], rgb.shape[0], distances=distances)
        if target is None:
            self.finish()
            return
        self.box, self.label = target.box, target.label
        self.processed = self.snapshot[0]
        self.tracking_future = self.executor_pool.submit(
            self.session.track, self.make_tracker, self.snapshot, target.box,
            self.threshold, self.max_gap_ns)
        self.catchup_deadline = now + 3.0
        self.next_recheck = now + self.recheck
        self.phase = 'ready' if self.purpose == 'verify' else 'track'

    def observe(self, box, z, frame):
        x,y,xx,yy = box
        u,v = (x+xx)/2, (y+yy)/2
        # Preserve xyz_control's forward/lateral/height convention and camera offsets.
        point = Point(x=z, y=(u-313.368)*z/457.798, z=max(0., .05-(v-224.113)*z/456.957))
        self.pubs['object_coords'].publish(point)
        self.flag('detection', True)
        det = Detection2D()
        det.header = frame[3]
        det.bbox.center.position.x, det.bbox.center.position.y = u,v
        det.bbox.size_x, det.bbox.size_y = float(xx-x),float(yy-y)
        self.pubs['detections'].publish(Detection2DArray(header=det.header, detections=[det]))
        preview = frame[1].copy()
        cv2.rectangle(preview, (x,y), (xx,yy), (0,255,0), 2)
        msg = self.bridge.cv2_to_imgmsg(preview, 'bgr8')
        msg.header = det.header
        self.pubs['annotated_image'].publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = Collection()
    try:
        rclpy.spin(node)
    finally:
        node.drive()
        node.flag('stop', False)
        node.clear_tracking()
        node.executor_pool.shutdown(wait=True)
        node.worker.close()
        node.destroy_node()
        rclpy.shutdown()
