"""RL·인지 학습 공통: 레인지 이미지 크롭(센서별 전방 448 블록 × 하위 48 링), 데이터 형식.

크롭 열은 배열 인덱스가 아니라 블록 방위각 순서(전방 ±89°, +y 쪽이 먼저)로 고정한다. 실기 드라이버의 앞 블록 결손(drop_head)은
조직화 배열에서 NaN 행이라 열 위치가 밀리지 않는다(실기 배치 때는 방위각 기준 열 배정이 필요 — docs/e2e_model_proposal.md §3).
"""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATTERN = os.path.join(ROOT, 'config', 'airy_pattern.npz')
N_COLS, N_ROWS = 448, 48
SENSORS = ('lidar1', 'lidar2')


def crop_index(pattern_npz=PATTERN):
    """센서별 (blocks[448], rings[48]) 인덱스와 셀 방향 (48, 448, 3) (센서 좌표)."""
    from rk_sim import airy
    out = {}
    for key in SENSORS:
        p = airy.AiryPattern(pattern_npz, key)
        az = np.degrees(np.arctan2(p.dir[..., 1], p.dir[..., 0]))
        baz = np.nanmedian(az, 1)
        cand = np.where(np.abs(baz) < 90)[0]
        cand = cand[np.argsort(np.abs(baz[cand]))][:N_COLS]
        blocks = cand[np.argsort(-baz[cand])]                    # +y(좌) → −y(우)
        rel = np.nanmedian(np.degrees(p.elev), 0)
        rings = np.argsort(rel)[:N_ROWS][::-1]                     # 위(44°) → 아래(0.6°)
        dirs = p.dir[np.ix_(blocks, rings)].transpose(1, 0, 2).astype(np.float32)   # (48, 448, 3)
        out[key] = dict(blocks=blocks.astype(np.int32), rings=rings.astype(np.int32), dirs=dirs,
                        az=baz[blocks].astype(np.float32), elev=rel[rings].astype(np.float32))
    return out


CROP_NPZ = os.path.join(ROOT, 'rl', 'crop_index.npz')


def save_crop_index(fn=CROP_NPZ):
    """crop_index + 블록 시각 + base_link←센서 변환을 파일로 (학습 환경에서 RGL 없이 쓰기 위함)."""
    from rk_sim import airy
    from rk_sim.engine import DEFAULT_MOUNTS
    ci = crop_index()
    d = {}
    for k in SENSORS:
        p = airy.AiryPattern(PATTERN, k)
        m = DEFAULT_MOUNTS[k]
        for n, v in ci[k].items():
            d[f'{k}_{n}'] = v
        d[f'{k}_block_t'] = np.asarray(p.block_times(), np.float64)[ci[k]['blocks']]
        d[f'{k}_T'] = airy.pose_xyz_rpy(m['xyz'], m['rpy'])
    np.savez(fn, **d)
    return fn


def load_crop_index(fn=CROP_NPZ):
    z = np.load(fn)
    return {k: dict(blocks=z[f'{k}_blocks'], rings=z[f'{k}_rings'], dirs=z[f'{k}_dirs'], block_t=z[f'{k}_block_t'], T=z[f'{k}_T'])
            for k in SENSORS}
