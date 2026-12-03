#!/usr/bin/env python3
"""/lidar1/points, /lidar2/points (및 임의 토픽) 수신 주기와 헤더 간격, 두 라이다 위상차를 잰다. 사용: topic_rates.py [초]"""
import sys, time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
import numpy as np


class R(Node):
    def __init__(self, topics):
        super().__init__('topic_rates')
        self.t = {k: [] for k in topics}
        self.h = {k: [] for k in topics}
        for k in topics:
            self.create_subscription(PointCloud2, k, lambda m, k=k: self.cb(k, m), qos_profile_sensor_data)
            self.create_subscription(PointCloud2, k, lambda m, k=k: None, 10)

    def cb(self, k, m):
        self.t[k].append(time.time())
        self.h[k].append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)


def main():
    dur = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
    topics = sys.argv[2:] or ['/lidar1/points', '/lidar2/points', '/dual_lidar/points_20hz']
    rclpy.init()
    n = R(topics)
    t0 = time.time()
    while time.time() - t0 < dur:
        rclpy.spin_once(n, timeout_sec=0.1)
    for k in topics:
        t, h = np.array(n.t[k]), np.array(n.h[k])
        if len(t) < 2:
            print(f'{k}: {len(t)} msgs'); continue
        print(f'{k}: {len(t)} msgs, recv {len(t)/(t[-1]-t[0]):.2f} Hz, header dt mean {np.diff(h).mean()*1e3:.1f} ms sd {np.diff(h).std()*1e3:.1f}, recv-header {np.mean(t-h)*1e3:.0f} ms')
    a, b = np.array(n.h.get('/lidar1/points', [])), np.array(n.h.get('/lidar2/points', []))
    if len(a) > 2 and len(b) > 2:
        d = np.array([((b - x)[np.argmin(np.abs(b - x))]) % 0.1 for x in a])
        print(f'lidar2-lidar1 header phase (mod 100 ms): mean {np.mean(d)*1e3:.1f} ms sd {np.std(d)*1e3:.1f}')
    n.destroy_node(); rclpy.shutdown()


if __name__ == '__main__':
    main()
