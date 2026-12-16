"""Offline-only teacher and labelled scan sequences for the point policy."""
from bisect import insort
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import torch

from .common import ROOT
from .p2_input import observe
from .scan_data import _compact, samples

MODEL = 'spatial_best_20260922.json'


def load_base():
    """Load the workspace feature implementation and three-MLP teacher only for distillation."""
    ws = Path(os.environ.get('RKSIM_WS', Path(ROOT).parent / 'Robokeeper_ws'))
    root = ws / 'src/inference/robokeeper_infer_mlp'
    package = root / 'robokeeper_infer_mlp'
    weights = root / 'models' / MODEL
    if not weights.exists():
        raise FileNotFoundError(f'RKSIM_WS 설정 필요 · {weights}')
    name = '_rksim_ws_mlp'
    for part in ('__init__', 'features', 'core'):
        key = name if part == '__init__' else name + '.' + part
        spec = importlib.util.spec_from_file_location(key, package / (part + '.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    model = module.Model(weights)
    model.digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    return model


def trajectory(rec):
    """Replay the free-flight simulator with the original 1 ms physics grid."""
    from rk_sim.ball import Ball, BallParams, DEFAULT_BALL_RADIUS

    plan = rec.plan
    params = BallParams(radius=plan.get('ball_radius', DEFAULT_BALL_RADIUS),
                        floor_z=plan.get('floor_z', 0.))
    return Ball(plan['pos'], plan['vel'], plan['spin_vec'], params=params,
                t0=rec.t_launch, knuckle=plan.get('knuckle'))


def prepare(rec, frames, teacher):
    """Build student point inputs and separate supervision for one shot.

    The teacher sees simulated positions sampled at actual return times from
    sweeps already delivered. Its labels never enter the point feature tensor.
    """
    ball = trajectory(rec) if teacher is not None else None
    history, rows = [], []
    prev = None
    for t, key, transform, frame in sorted(frames, key=lambda f: f[0]):
        if t >= rec.t_cross:
            break
        points, idx = observe(frame, transform, key)
        is_ball = (frame.entity.ravel() == 6) & frame.hit.ravel()
        labels = torch.zeros(len(points), dtype=torch.float32)
        labels[:len(idx)] = torch.from_numpy(is_ball[idx])
        stamps = frame.timestamp.ravel()
        moving = stamps[is_ball & (stamps > rec.t_launch) & (stamps <= t)]
        scores = None
        if ball is not None and len(moving):
            # One real acquisition timestamp per delivered sweep. Keep late
            # arrivals in chronological order without revising earlier labels.
            k = len(moving) // 2
            stamp = float(np.partition(moving, k)[k])
            while ball.t < stamp:
                ball.step(.001)
            insort(history, stamp)
            path = [rec.plan['pos'], *(ball.state_at(s)[0] for s in history)]
            scores = torch.as_tensor(teacher.predict(path), dtype=torch.float32)
        rows.append(dict(points=points, ball=labels, dt=0. if prev is None else t-prev, t=t,
                         scores=scores, flight=t >= rec.t_launch, raw=len(moving)))
        prev = t
    return rows
