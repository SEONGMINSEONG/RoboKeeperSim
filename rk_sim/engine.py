"""시뮬레이션 엔진: 씬 + 두 Airy + 공 + 키퍼를 하나의 시뮬레이션 시계로 돈다.

프레임 일정: lidar1 은 t = k*0.1, lidar2 는 t = k*0.1 + phase(기본 0.05). 각 프레임은 100 ms 스윕이고
센서 모델이 chunk 마다 scene_update(t) 를 불러 공·몸통을 그 시각 포즈로 옮긴다 (움직임 왜곡 재현).
결과 프레임은 콜백(on_frame)으로 넘긴다. ROS 발행은 ros_bridge 가 담당하고 엔진은 ROS 비의존.
"""
import numpy as np

from . import rgl, scene as sc, airy
from .ball import Ball, BallParams
from .keeper import KeeperModel

DEFAULT_MOUNTS = {
    # 실기 active_dual_lidar_calibration.yaml (base_link 기준)
    'lidar1': dict(xyz=[0.0, 0.19, 0.05], rpy=[0.0, 0.0, 0.0], frame='airy1_link', sensor_id=1),
    'lidar2': dict(xyz=[0.004201279999114283, -0.18870097375652406, 0.04245934872732144],
                   rpy=[0.009391437767053822, 0.000956327653796718, 0.004774611179757409], frame='airy2_link', sensor_id=2),
}


class Engine:
    def __init__(self, pattern_npz, scene_params=None, mounts=None, phase_s=None, sensor_kw=None, timing=None, timing_enabled=True,
                 ball_params=None, keeper=None, seed=0):
        rgl.configure_logging()
        self.scene = sc.Scene(scene_params)
        mounts = mounts or DEFAULT_MOUNTS
        from .timing import TimingModel
        self.timing = timing if isinstance(timing, TimingModel) else TimingModel(timing, seed=seed, enabled=timing_enabled)
        kw = dict(chunk_blocks=15, range_noise_sd=0.01, beam_div_deg=0.2, ring_offsets=self.timing.ring_offsets)
        kw.update(sensor_kw or {})
        self.sensors = {}
        for key, m in mounts.items():
            T = airy.pose_xyz_rpy(m['xyz'], m['rpy'])
            self.sensors[key] = airy.AirySensor(airy.AiryPattern(pattern_npz, key), T, m['sensor_id'], m['frame'],
                                                seed=seed + m['sensor_id'], **kw)
        self.phase = {'lidar1': 0.0, 'lidar2': self.timing.phase if phase_s is None else phase_s}
        self.period = self.timing.period
        self.ball_params = ball_params or BallParams(floor_z=self.scene.p['floor_z'])
        self.ball = None
        self.keeper = keeper or KeeperModel()
        self.t = 0.0
        self.next_frame = {k: self.phase[k] for k in self.sensors}
        self.rng = np.random.default_rng(seed)
        self.events = []
        self.kicker = None
        self.kicker_t0, self.kicker_c0, self._kicker_frame = None, 0.0, -1
        self.net_x = self.scene.p['goal_x'] - 1.0        # 골망: 이 x 를 지나면 공을 치운다 (벽을 뚫고 날아가지 않게)

    # ---- 물체 제어 ----
    def launch_ball(self, pos, vel, spin=(0, 0, 0), t0=None, knuckle=None):
        self.ball = Ball(pos, vel, spin, self.ball_params, t0=self.t if t0 is None else t0, knuckle=knuckle)
        self.ball.collider = self._collide_body

    BODY_RESTITUTION = 0.55       # 몸통(패드)에 맞은 공의 법선 반발 계수 (가정)
    BODY_FRICTION = 0.75          # 접선 속도 유지 비율 (가정)

    def _collide_body(self, pos, vel):
        """공(구) ↔ 키퍼 몸통(상자, 피벗 기준 회전) 충돌: 밀어내고 법선 속도 반사. 몸통 포즈는 마지막 scene_update 값."""
        p = self.scene.p
        R = self.scene.T_body[:3, :3]
        q = R.T @ (pos - self.scene.pivot)                               # 몸통 좌표계
        lo = np.array([-p['body_depth'] / 2, -p['body_width'] / 2, -p['pivot_height']])
        hi = np.array([p['body_depth'] / 2, p['body_width'] / 2, p['body_length'] - p['pivot_height']])
        r = p['ball_radius']
        if np.any(q < lo - r) or np.any(q > hi + r):
            return pos, vel, False
        c = np.clip(q, lo, hi)
        d = q - c
        dist = float(np.linalg.norm(d))
        if dist >= r:
            return pos, vel, False
        if dist > 1e-9:
            n_b = d / dist
            push = r - dist
        else:                                                            # 중심이 상자 안: 가장 얕은 면으로
            pen = np.minimum(q - lo, hi - q)
            i = int(np.argmin(pen))
            n_b = np.zeros(3)
            n_b[i] = 1.0 if (hi[i] - q[i]) < (q[i] - lo[i]) else -1.0
            push = pen[i] + r
        n = R @ n_b
        pos = pos + n * push
        vn = float(np.dot(vel, n))
        if vn < 0.0:
            vt = vel - vn * n
            vel = vt * self.BODY_FRICTION - vn * self.BODY_RESTITUTION * n
        return pos, vel, True
        self.events.append(('launch', self.t, dict(pos=list(map(float, pos)), vel=list(map(float, vel)))))

    def place_ball(self, pos):
        self.ball = None
        self.scene.set_ball(pos)

    def remove_ball(self):
        self.ball = None
        self.scene.hide_ball()

    def command_keeper(self, angle_deg, t_cmd=None):
        return self.keeper.command(angle_deg, self.t if t_cmd is None else t_cmd)

    # ---- 키커 ----
    def set_kicker(self, placed, t_anim0=None, t_clip0=0.0):
        """placed: mocap.Placed. t_anim0 None 이면 정지(클립 t_clip0 프레임), 아니면 엔진 시각 t_anim0 에 클립 t_clip0 부터 재생."""
        self.kicker = placed
        self.kicker_t0, self.kicker_c0 = t_anim0, float(t_clip0)
        self._kicker_frame = -1
        self.scene.ensure_kicker(placed.radius)
        self._update_kicker(self.t, force=True)

    def start_kicker(self, t_anim0, t_clip0):
        self.kicker_t0, self.kicker_c0 = float(t_anim0), float(t_clip0)

    def clear_kicker(self):
        self.kicker = None
        self.scene.hide_kicker()

    def kicker_clip_time(self, t_abs):
        if self.kicker is None:
            return None
        if self.kicker_t0 is None:
            return self.kicker_c0
        return self.kicker_c0 + (t_abs - self.kicker_t0)

    def _update_kicker(self, t_abs, force=False):
        if getattr(self, 'kicker', None) is None:
            return
        tc = self.kicker_clip_time(t_abs)
        f = self.kicker.frame_index(tc)
        if f != self._kicker_frame or force:
            self._kicker_frame = f
            self.scene.set_kicker_pose(self.kicker.pose(tc))

    def scene_update(self, t_abs):
        """센서 chunk 시각마다 호출: 공·몸통·키커를 t_abs 의 포즈로."""
        if self.ball is not None:
            self.scene.set_ball(self.ball.pos_at(t_abs))
        self.scene.set_keeper_angle(self.keeper.advance_to(t_abs))
        self._update_kicker(t_abs)

    # ---- 시간 진행 ----
    def next_event_time(self):
        return min(self.next_frame.values())

    def step_to_next_frame(self):
        """다음 프레임 하나를 만들어 (key, frame) 반환. 엔진 시각은 그 프레임의 스윕 끝까지 간다."""
        key = min(self.next_frame, key=self.next_frame.get)
        t0 = self.next_frame[key]
        s = self.sensors[key]
        fr = s.capture(t0, scene_update=self.scene_update)
        self.next_frame[key] = t0 + self.period
        # 실기 타이밍: 헤더 지터, 앞/뒤 블록 결손, 헤더 이동, 발행 지연
        ev = self.timing.frame_events(key)
        fr.drop_head, fr.drop_tail = ev['drop_head'], ev['drop_tail']
        if fr.drop_head:
            fr.xyz[:fr.drop_head] = np.nan; fr.distance[:fr.drop_head] = np.nan
            fr.intensity[:fr.drop_head] = np.nan; fr.entity[:fr.drop_head] = 0
        if fr.drop_tail:
            fr.xyz[-fr.drop_tail:] = np.nan; fr.distance[-fr.drop_tail:] = np.nan
            fr.intensity[-fr.drop_tail:] = np.nan; fr.entity[-fr.drop_tail:] = 0
        fr.t_header = t0 + self.timing.jitter() + ev['header_shift_blocks'] * s.p.block_dt
        fr.t_emit = t0 + self.timing.publish_delay(key)
        self.t = max(self.t, t0 + s.p.frame_period)
        if self.ball is not None and self.ball.pos_at(self.t)[0] < self.net_x:
            self.events.append(('net', self.t, dict(pos=list(map(float, self.ball.pos_at(self.t))))))
            self.remove_ball()
        elif self.ball is not None and self.ball.pos_at(self.t)[0] > self.scene.p.get('wall_front_x', 12.3) + 1.0:
            self.remove_ball()                                            # 튕겨 나가 전방 벽 밖으로
        return key, fr

    def run_until(self, t_end, on_frame):
        while self.next_event_time() < t_end:
            key, fr = self.step_to_next_frame()
            on_frame(key, fr)
        # 센서 프레임이 없어도 물체 상태는 t_end 까지 전진
        self.scene_update(t_end)
        self.t = t_end

    # ---- 정답 ----
    def ground_truth(self, t_abs):
        gt = dict(t=t_abs, keeper_angle_deg=self.keeper.angle)
        if self.ball is not None:
            gt['ball_center'] = self.ball.pos_at(t_abs).tolist()
            gt['ball_vel'] = self.ball.vel.tolist()
        return gt

    def destroy(self):
        for s in self.sensors.values():
            s.destroy()
        self.scene.destroy()
