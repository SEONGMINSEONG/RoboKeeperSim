"""Recorded Airy timing profiles with explicit sensor-header time references.

Receipt delay describes header -> receipt at the real interleaver, approximated
by simulator publication. It is not driver-only or network-only latency.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

CONFIG_DIR = Path(__file__).resolve().parent.parent / 'config'
DEFAULT_PATH = str(CONFIG_DIR / 'airy_timing.json')
PROFILE_PATHS = {
    'historical_20261110': CONFIG_DIR / 'airy_timing_historical_20261110.json',
    'recent_20261201': CONFIG_DIR / 'airy_timing_recent_20261201.json',
}
AVAILABLE_PROFILES = tuple(PROFILE_PATHS)


class TimingModel:
    def __init__(self, cfg=None, seed=0, enabled=True, profile=None):
        if cfg is not None and profile is not None:
            raise ValueError('Specify cfg or profile, not both')
        if profile is not None:
            if profile not in PROFILE_PATHS:
                raise ValueError(f'Unknown timing profile: {profile}')
            cfg = PROFILE_PATHS[profile]
        elif cfg is None:
            cfg = DEFAULT_PATH
        if isinstance(cfg, (str, Path)):
            with open(cfg) as source:
                cfg = json.load(source)
        self.c = cfg
        self.profile = cfg.get('profile_name', profile or 'custom')
        self.enabled = bool(enabled)
        self.seed = int(seed)
        self._streams = {}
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

    def _rng(self, key, component):
        """Stable streams independent of Python hash randomization and sensor order."""
        name = (str(key), component)
        if name not in self._streams:
            digest = hashlib.sha256(f'{key}\0{component}'.encode()).digest()[:16]
            entropy = [self.seed, *np.frombuffer(digest, dtype='<u4').tolist()]
            self._streams[name] = np.random.default_rng(np.random.SeedSequence(entropy))
        return self._streams[name]

    def _samples(self, key):
        return (self.c.get('frame_samples_s') or {}).get(key)

    def publish_delay(self, key):
        """Seconds header -> observed receipt (publication approximation).

        Use stamp_frame to preserve the measured pairing with header residuals.
        """
        pd = self.c.get('publish_delay_s') or {}
        p = pd.get(key) or pd.get('default') or {'mean': 0.1, 'sd': 0.0, 'min': 0.1, 'max': 0.1}
        if not self.enabled:
            return float(p['mean'])
        rng = self._rng(key, 'delay')
        samples = self._samples(key)
        if samples:
            return float(samples[int(rng.integers(len(samples)))][1])
        return float(np.clip(rng.normal(p['mean'], p['sd']), p['min'], p['max']))

    def frame_events(self, key):
        """Return per-frame drops and a possible header shift, in blocks."""
        rng = self._rng(key, 'drops')
        n = self.count.get(key, 0)
        self.count[key] = n + 1
        ev = dict(drop_head=0, drop_tail=0, header_shift_blocks=0)
        if self.drop_every > 0:
            if key not in self.drop_phase:
                self.drop_phase[key] = int(rng.integers(self.drop_every))
            if (n + self.drop_phase[key]) % self.drop_every == 0:
                lo, hi = self.drop_jitter
                ev['drop_head'] = self.drop_blocks + int(rng.integers(lo, hi + 1))
                if rng.random() < self.header_shift_prob:
                    ev['header_shift_blocks'] = ev['drop_head']
        if self.drop_tail_prob > 0 and rng.random() < self.drop_tail_prob:
            ev['drop_tail'] = 1
        return ev

    def jitter(self, key='default'):
        """Header residual around nominal sweep schedule, seconds."""
        if not self.enabled:
            return 0.0
        samples = self._samples(key)
        rng = self._rng(key, 'header')
        if samples:
            return float(samples[int(rng.integers(len(samples)))][0])
        return float(rng.normal(0.0, self.jitter_sd)) if self.jitter_sd > 0 else 0.0

    def stamp_frame(self, key, t0, block_dt=None):
        """Atomically sample a frame, preserving measured header/delay pairs.

        Call once per frame (advances this sensor's event counter). ``t0`` is the
        nominal sweep time used for geometry; t_emit = t_header + sampled delay.
        """
        ev = self.frame_events(key)
        samples = self._samples(key)
        if self.enabled and samples:
            rng = self._rng(key, 'paired')
            residual, delay = map(float, samples[int(rng.integers(len(samples)))])
        else:
            residual, delay = self.jitter(key), self.publish_delay(key)
        dt = self.block_dt if block_dt is None else float(block_dt)
        header = float(t0) + residual + ev['header_shift_blocks'] * dt
        return dict(**ev, t_header=header, t_emit=header + delay, publish_delay_s=delay)
