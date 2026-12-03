"""실기 bag 에서 잰 듀얼 Airy 타이밍 모델 (config/airy_timing.json, tools/analyze_bag_timing.py 로 측정).

프레임마다: 헤더(스윕 시작) 시각 지터, 앞쪽 블록 결손(10프레임마다 41블록, 일부는 헤더 이동), 끝 1블록 결손,
드라이버 발행 지연(헤더 + ~117 ms), 블록 안 링 발사 오프셋(8링 x 12그룹).
"""
import json
import os

import numpy as np

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config', 'airy_timing.json')


class TimingModel:
    def __init__(self, cfg=None, seed=0, enabled=True):
        if cfg is None:
            cfg = DEFAULT_PATH
        if isinstance(cfg, str):
            cfg = json.load(open(cfg))
        self.c = cfg
        self.enabled = enabled
        self.rng = np.random.default_rng(seed)
        self.period = float(cfg.get('period_s', 0.1))
        self.phase = float(cfg.get('phase_s', 0.05))
        self.block_dt = float(cfg.get('block_dt_s', 111.1031e-6))
        self.jitter_sd = float(cfg.get('period_jitter_sd_s', 0.0)) if enabled else 0.0
        self.count = {}
        self.drop_phase = {}
        dh = cfg.get('drop_head') or {}
        self.drop_every = int(dh.get('every_n_frames', 0)) if enabled else 0
        self.drop_blocks = int(dh.get('blocks', 41))
        self.drop_jitter = dh.get('blocks_jitter', [0, 0])
        self.header_shift_prob = float(dh.get('header_shift_prob', 0.0))
        self.drop_tail_prob = float(cfg.get('drop_tail_prob', 0.0)) if enabled else 0.0
        gs = int(cfg.get('ring_group_size', 8))
        go = np.asarray(cfg.get('ring_group_offset_us', [0.0]), float) * 1e-6
        self.ring_offsets = np.repeat(go, gs)[:96] if enabled else np.zeros(96)
        if len(self.ring_offsets) < 96:
            self.ring_offsets = np.pad(self.ring_offsets, (0, 96 - len(self.ring_offsets)), mode='edge')

    def publish_delay(self, key):
        """헤더 → 드라이버 발행까지 지연 [s]"""
        pd = self.c.get('publish_delay_s') or {}
        p = pd.get(key) or pd.get('default') or {'mean': 0.1, 'sd': 0.0, 'min': 0.1, 'max': 0.1}
        if not self.enabled:
            return float(p['mean'])
        return float(np.clip(self.rng.normal(p['mean'], p['sd']), p['min'], p['max']))

    def frame_events(self, key):
        """프레임 하나의 결손·헤더 이동 결정. 반환 dict(drop_head, drop_tail, header_shift_blocks)"""
        n = self.count.get(key, 0)
        self.count[key] = n + 1
        ev = dict(drop_head=0, drop_tail=0, header_shift_blocks=0)
        if self.drop_every > 0:
            if key not in self.drop_phase:
                self.drop_phase[key] = int(self.rng.integers(self.drop_every))
            if (n + self.drop_phase[key]) % self.drop_every == 0:
                lo, hi = self.drop_jitter
                ev['drop_head'] = self.drop_blocks + int(self.rng.integers(lo, hi + 1))
                if self.rng.random() < self.header_shift_prob:
                    ev['header_shift_blocks'] = ev['drop_head']
        if self.drop_tail_prob > 0 and self.rng.random() < self.drop_tail_prob:
            ev['drop_tail'] = 1
        return ev

    def jitter(self):
        return float(self.rng.normal(0.0, self.jitter_sd)) if self.jitter_sd > 0 else 0.0
