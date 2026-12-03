#!/usr/bin/env python3
"""KeeperVec 와 rk_sim.keeper.KeeperModel (DEFEND 구간) 응답 비교."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from rk_sim.keeper import KeeperModel  # noqa: E402
from rl.keeper_vec import KeeperVec  # noqa: E402

rng = np.random.default_rng(0)
seqs = [[(0.0, 70.0)], [(0.0, -40.0), (0.15, 30.0)], [(0.05, 20.0), (0.1, 60.0), (0.2, -75.0)]]
for _ in range(20):
    k = int(rng.integers(1, 5)); ts = np.sort(rng.uniform(0, 0.5, k)); seqs.append([(float(t), float(rng.uniform(-75, 75))) for t in ts])
worst = 0.0
for s in seqs:
    km = KeeperModel(); kv = KeeperVec(1)
    for t, a in s:
        km.advance_to(t); kv.advance_to(t)
        km.command(a, t); kv.command([True], a, t)
    for T in np.arange(0.05, 1.0, 0.05):
        km.advance_to(T); kv.advance_to(T)
        worst = max(worst, abs(km.angle - kv.angle[0]))
print(f'명령 순서 {len(seqs)}개, 최대 각도 차 {worst:.4f}°')
