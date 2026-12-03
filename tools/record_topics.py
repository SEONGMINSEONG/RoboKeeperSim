#!/usr/bin/env python3
"""심 평가용 경량 레코더: objects(공 검출), 정답 공, target_angle, keeper 각을 JSONL 로 저장. 사용: record_topics.py out.jsonl [초]"""
import json, sys, time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, DurabilityPolicy
from std_msgs.msg import Float64, String
from geometry_msgs.msg import PointStamped


class Rec(Node):
    def __init__(self, path):
        super().__init__('sim_recorder')
        self.f = open(path, 'w')
        self.create_subscription(PointStamped, '/ground_truth/ball', lambda m: self.w('gt_ball', m.header.stamp, dict(x=m.point.x, y=m.point.y, z=m.point.z)), 10)
        self.create_subscription(Float64, '/ground_truth/keeper_angle', lambda m: self.w('gt_keeper', None, dict(deg=m.data)), 10)
        self.create_subscription(Float64, '/robokeeper/infer/target_angle_deg', lambda m: self.w('target', None, dict(deg=m.data)), 10)
        self.create_subscription(String, '/sim/events', self.on_event, 10)
        self.create_subscription(String, '/robokeeper/infer/mlp_status', lambda m: self.w('mlp_status', None, dict(s=m.data)), 10)
        try:
            from autoware_auto_perception_msgs.msg import DetectedObjects
            self.create_subscription(DetectedObjects, '/robokeeper/ball_detection/objects', self.on_obj, qos_profile_sensor_data)
            self.create_subscription(DetectedObjects, '/robokeeper/ball_detection/objects', self.on_obj, 10)
        except ImportError:
            pass
        # record_point 는 best-effort(latest), ready_point 는 latched(reliable+transient_local) 로 실기 레코더가 낸다
        self.create_subscription(PointStamped, '/robokeeper/recorder/record_point',
                                 lambda m: self.w('record_point', m.header.stamp, dict(x=m.point.x, y=m.point.y, z=m.point.z)), qos_profile_sensor_data)
        self.create_subscription(PointStamped, '/robokeeper/recorder/ready_point',
                                 lambda m: self.w('ready_point', m.header.stamp, dict(x=m.point.x, y=m.point.y, z=m.point.z)),
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(String, '/robokeeper/recorder/events', lambda m: self.w('rec_event', None, dict(s=m.data[:300])), 10)
        self.seen = set()

    def on_event(self, m):
        d = json.loads(m.data)
        d['ev'] = d.pop('kind', None)
        d['t_wall_pub'] = d.pop('t_wall', None)
        self.w('event', None, d)

    def on_obj(self, m):
        key = (m.header.stamp.sec, m.header.stamp.nanosec)
        if key in self.seen:
            return
        self.seen.add(key)
        objs = [dict(x=o.kinematics.pose_with_covariance.pose.position.x, y=o.kinematics.pose_with_covariance.pose.position.y,
                     z=o.kinematics.pose_with_covariance.pose.position.z) for o in m.objects]
        self.w('objects', m.header.stamp, dict(n=len(objs), objs=objs))

    def w(self, kind, stamp, d):
        rec = dict(kind=kind, t_wall=time.time(), **d)
        if stamp is not None:
            rec['stamp'] = stamp.sec + stamp.nanosec * 1e-9
        self.f.write(json.dumps(rec) + '\n')
        self.f.flush()


def main():
    rclpy.init()
    n = Rec(sys.argv[1])
    dur = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
    t0 = time.time()
    while rclpy.ok() and time.time() - t0 < dur:
        rclpy.spin_once(n, timeout_sec=0.1)
    n.f.close()
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
