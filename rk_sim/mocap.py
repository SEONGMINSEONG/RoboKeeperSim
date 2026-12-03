"""CMU ASF/AMC 모션캡처 파서 + 전진 운동학 → 뼈 분절(시작·끝·반지름) 시퀀스.

좌표: ASF 는 y 위. 여기서는 (x, y, z) 그대로 읽은 뒤 sim 좌표(x 앞, y 왼, z 위)로 바꾸는 일은 KickClip 이 한다.
"""
import os
import re

import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CMU_DIR = os.path.join(ROOT, 'assets', 'mocap', 'cmu')
INCH = 0.0254

# 분절 반지름(m): 라이다에 보이는 두께. 몸통은 굵게, 팔다리는 가늘게
RADIUS = dict(root=0.0, lhipjoint=0.07, rhipjoint=0.07, lfemur=0.085, rfemur=0.085, ltibia=0.06, rtibia=0.06,
              lfoot=0.045, rfoot=0.045, ltoes=0.035, rtoes=0.035, lowerback=0.13, upperback=0.14, thorax=0.14,
              lowerneck=0.055, upperneck=0.055, head=0.10, lclavicle=0.05, rclavicle=0.05, lhumerus=0.05, rhumerus=0.05,
              lradius=0.04, rradius=0.04, lwrist=0.035, rwrist=0.035, lhand=0.035, rhand=0.035, lfingers=0.02, rfingers=0.02,
              lthumb=0.0, rthumb=0.0)


def _rot(order, angles_deg):
    """ASF 'XYZ' 순서의 오일러(도) → 회전행렬. ASF 는 X 먼저 적용 → R = Rz Ry Rx."""
    R = np.eye(3)
    for ax, a in zip(order.lower(), angles_deg):
        R = Rot.from_euler(ax, a, degrees=True).as_matrix() @ R
    return R


def parse_asf(path):
    txt = open(path).read()
    units = dict(re.findall(r':units\s+((?:.|\n)*?):root', txt)[0].split()[i:i + 2] for i in range(0, 6, 2)) if ':units' in txt else {}
    length_scale = 1.0 / float(units.get('length', 1.0)) * INCH
    root_sec = re.search(r':root((?:.|\n)*?):bonedata', txt).group(1)
    order = re.search(r'order\s+([^\n]+)', root_sec).group(1).split()
    axis_order = re.search(r'axis\s+(\w+)', root_sec).group(1)
    bones = {'root': dict(name='root', dir=np.zeros(3), length=0.0, C=np.eye(3), dof=[d.lower() for d in order])}
    for blk in re.findall(r'begin((?:.|\n)*?)end', txt.split(':bonedata')[1].split(':hierarchy')[0]):
        d = {}
        for ln in blk.strip().splitlines():
            parts = ln.split()
            if not parts:
                continue
            d.setdefault(parts[0], []).extend(parts[1:])
        name = d['name'][0]
        ax = [float(x) for x in d['axis'][:3]]
        axo = d['axis'][3] if len(d['axis']) > 3 else 'XYZ'
        bones[name] = dict(name=name, dir=np.array([float(x) for x in d['direction']]), length=float(d['length'][0]) * length_scale,
                           C=_rot(axo, ax), dof=[x.lower() for x in d.get('dof', [])])
    children = {}
    hier = txt.split(':hierarchy')[1]
    for ln in hier.splitlines():
        parts = ln.split()
        if len(parts) >= 2 and parts[0] not in ('begin', 'end'):
            children.setdefault(parts[0], []).extend(parts[1:])
    return dict(bones=bones, children=children, length_scale=length_scale, root_axis=_rot(axis_order, [0, 0, 0]))


def parse_amc(path):
    frames = []
    cur = None
    for ln in open(path):
        ln = ln.strip()
        if not ln or ln.startswith('#') or ln.startswith(':'):
            continue
        if ln.isdigit():
            cur = {}
            frames.append(cur)
            continue
        parts = ln.split()
        cur[parts[0]] = [float(x) for x in parts[1:]]
    return frames


def fk(asf, frame):
    """한 프레임 → {bone: (start xyz, end xyz)} (ASF 좌표, m)."""
    bones, children, ls = asf['bones'], asf['children'], asf['length_scale']
    out = {}
    rv = frame['root']
    rdof = bones['root']['dof']
    pos = np.zeros(3)
    ang = [0, 0, 0]
    for k, v in zip(rdof, rv):
        if k == 'tx': pos[0] = v * ls
        elif k == 'ty': pos[1] = v * ls
        elif k == 'tz': pos[2] = v * ls
        elif k == 'rx': ang[0] = v
        elif k == 'ry': ang[1] = v
        elif k == 'rz': ang[2] = v
    Rroot = _rot('xyz', ang)
    stack = [('root', Rroot, pos)]
    out['root'] = (pos, pos)
    while stack:
        name, Rp, pp = stack.pop()
        for ch in children.get(name, []):
            b = bones[ch]
            a = [0.0, 0.0, 0.0]
            vals = frame.get(ch, [])
            for k, v in zip(b['dof'], vals):
                a['xyz'.index(k[1])] = v
            Rl = b['C'] @ _rot('xyz', a) @ b['C'].T
            Rg = Rp @ Rl
            end = pp + Rg @ (b['dir'] * b['length'])
            out[ch] = (pp, end)
            stack.append((ch, Rg, end))
    return out


class Clip:
    """뼈 분절 시퀀스. seg[f, i] = (start(3), end(3)); names[i]; radius[i]. 좌표는 sim (x 앞, y 왼, z 위), 바닥 z=0, 120 Hz."""

    def __init__(self, asf_path, amc_path, fps=120.0):
        cache = os.path.join(os.path.dirname(amc_path), 'cache', os.path.basename(amc_path)[:-4] + '.npz')
        if os.path.isfile(cache) and os.path.getmtime(cache) >= os.path.getmtime(amc_path):
            z = np.load(cache)
            seg, names = z['seg'], list(z['names'])
        else:
            asf = parse_asf(asf_path)
            frames = parse_amc(amc_path)
            names = [n for n in asf['bones'] if n != 'root' and RADIUS.get(n, 0.0) > 0]
            seg = np.zeros((len(frames), len(names), 2, 3))
            for f, fr in enumerate(frames):
                o = fk(asf, fr)
                for i, n in enumerate(names):
                    seg[f, i] = o[n]
            # ASF: y 위, z 앞(대개), x 오른쪽 → sim: x 앞 = z_asf, y 왼 = -x_asf, z 위 = y_asf
            seg = seg[..., [2, 0, 1]] * np.array([1, -1, 1])
            seg[..., 2] -= seg[..., 2].min()           # 바닥 = 가장 낮은 점
            try:
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                np.savez_compressed(cache, seg=seg.astype(np.float32), names=np.array(names))
            except OSError:
                pass
        self.seg, self.names, self.fps = np.asarray(seg, float), names, fps
        self.radius = np.array([RADIUS[n] for n in names])
        self.n = len(self.seg)
        self._analyze()

    def _analyze(self):
        """차는 발·접촉 프레임·진행 방향: 발끝 수평 속도가 최대인 프레임."""
        best = None
        for side in 'lr':
            i = self.names.index(side + 'toes')
            p = self.seg[:, i, 1]
            v = np.gradient(p, 1.0 / self.fps, axis=0)
            sp = np.hypot(v[:, 0], v[:, 1])
            f = int(np.argmax(sp))
            if best is None or sp[f] > best[0]:
                best = (float(sp[f]), side, f, v[f])
        self.foot_speed, self.foot, self.f_contact, vc = best
        self.forward = np.array([vc[0], vc[1], 0.0])
        self.forward /= np.linalg.norm(self.forward)
        self.t_contact = self.f_contact / self.fps
        self.duration = self.n / self.fps
        self.contact_toe = self.seg[self.f_contact, self.names.index(self.foot + 'toes'), 1].copy()
        self.height = float(self.seg[..., 2].max())

    def frame_index(self, t):
        return int(np.clip(round(t * self.fps), 0, self.n - 1))

    def frame_at(self, t):
        return self.seg[self.frame_index(t)]


class Placed:
    """클립을 월드에 놓은 것: 거울(왼발)·키 배율·회전·이동. pose(t) → (n, 2, 3) 월드."""

    def __init__(self, clip, contact_xy, floor_z, forward_xy, height=None, mirror=False):
        self.clip = clip
        self.mirror = bool(mirror)
        self.scale = (float(height) / clip.height) if height else 1.0
        fwd = clip.forward[:2] * (np.array([1, -1]) if self.mirror else 1)
        tgt = np.asarray(forward_xy, float)[:2]
        tgt = tgt / np.linalg.norm(tgt)
        ang = np.arctan2(tgt[1], tgt[0]) - np.arctan2(fwd[1], fwd[0])
        c, s_ = np.cos(ang), np.sin(ang)
        self.R = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
        toe = clip.contact_toe * np.array([1, -1 if self.mirror else 1, 1]) * self.scale
        toe_w = self.R @ toe
        self.t = np.array([contact_xy[0] - toe_w[0], contact_xy[1] - toe_w[1], float(floor_z)])
        self.radius = clip.radius * (self.scale ** 0.5)
        self.height = clip.height * self.scale
        self.t_contact = clip.t_contact
        self.duration = clip.duration

    def pose(self, t):
        seg = self.clip.frame_at(t) * self.scale
        if self.mirror:
            seg = seg * np.array([1, -1, 1])
        return seg @ self.R.T + self.t

    def frame_index(self, t):
        return self.clip.frame_index(t)


EXCLUDE = {'10_04'}          # 발 속도 4.8 m/s, 접촉이 클립 끝 — 킥으로 쓰기 부적합


def list_clips():
    out = []
    for fn in sorted(os.listdir(CMU_DIR)) if os.path.isdir(CMU_DIR) else []:
        if fn.endswith('.amc') and fn[:-4] not in EXCLUDE:
            out.append((os.path.join(CMU_DIR, fn.split('_')[0] + '.asf'), os.path.join(CMU_DIR, fn)))
    return out


def clip_names():
    return [os.path.basename(a)[:-4] for _, a in list_clips()]


_CACHE = {}


def preload():
    for n in clip_names():
        load(n)


def load(idx_or_name):
    clips = list_clips()
    if isinstance(idx_or_name, str):
        k = [i for i, (_, a) in enumerate(clips) if os.path.basename(a).startswith(idx_or_name)][0]
    else:
        k = int(idx_or_name) % len(clips)
    if k not in _CACHE:
        _CACHE[k] = Clip(*clips[k])
    return _CACHE[k]
