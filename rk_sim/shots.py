"""슛 프로파일: 수준(속도 분포)과 회전 유형(축·크기·너클). 문헌 근거는 docs/shot_profiles.md.

속도는 출발 속도의 x 성분 [m/s] (전체 속도와 ~4 % 차이). 문헌값은 대부분 '최대 인스텝 킥'(레이더/고속 영상)이라
경기 중 슛은 그보다 느릴 수 있어 평균을 조금 낮게 두고 폭을 넓혔다. 모두 조정 가능(ui 슛 탭).
"""
import numpy as np

I = dict(child=0xf1ae, grad=0xf501, user=0xf007, trophy=0xf091, sliders=0xf1de, wind=0xf72e, arrow_r=0xf061,
         rotate=0xf2f1, arrow_d=0xf063, arrow_u=0xf062, dice=0xf522)

# 수준: 속도 정규분포(평균, 표준편차)와 절단 범위, 회전 크기 배율
LEVELS = {
    'u12':     dict(ko='초등 (U12)', icon=I['child'], speed=(15.0, 2.5, 10.0, 20.0), spin_scale=0.6,
                    src='11~12세 클럽 선수 레이더 평균 62 km/h(17 m/s), 54~71 km/h; U11 48.5 km/h'),
    'hs':      dict(ko='고등 (U15~U19)', icon=I['grad'], speed=(23.0, 3.0, 16.0, 30.0), spin_scale=0.85,
                    src='15~19세 최대 80~103 km/h; U15 91~100, U17 101~107, U19 107~111 km/h (페널티 지점, Rađa 2019)'),
    'amateur': dict(ko='성인 아마추어', icon=I['user'], speed=(24.0, 3.0, 17.0, 31.0), spin_scale=0.9,
                    src='아마추어 인스텝 96 km/h(26.7 m/s), 경험자 94.7 km/h'),
    'pro':     dict(ko='프로', icon=I['trophy'], speed=(28.0, 3.0, 20.0, 35.0), spin_scale=1.2,
                    src='프로 인스텝 106 km/h(29.6 m/s), 프로가 아마추어보다 +5.1 m/s (2026); 월드컵 공 Cd 35 m/s 기준'),
    'custom':  dict(ko='직접 (범위)', icon=I['sliders'], speed=None, spin_scale=1.0, src='속도 최소~최대 균일'),
}
LEVEL_ORDER = ['u12', 'hs', 'amateur', 'pro', 'custom']

# 회전 유형: 축('side' z축, 'top'/'back' 진행 방향에 수직한 수평축), 크기 범위 [rad/s] (프로 배율 1.0 기준), 너클 여부
SPINS = {
    'knuckle':  dict(ko='무회전 (너클)', icon=I['wind'], axis='random', rate=(0.0, 8.0), knuckle=True,
                     src='무회전 킥은 회전 ≤ 1 rev/s, 비정상 측력으로 흔들림(Asai·Hong). 너클 효과는 ~15 m/s 이상에서 커짐'),
    'straight': dict(ko='직선 인스텝', icon=I['arrow_r'], axis='back', rate=(10.0, 28.0), knuckle=False,
                     src='직선 킥 평균 22.6 rad/s (세미프로, ~20 m/s)'),
    'curve':    dict(ko='감아차기 (사이드스핀)', icon=I['rotate'], axis='side', rate=(30.0, 80.0), knuckle=False,
                     src='커브 킥 36.4 rad/s (세미프로), 프로 프리킥 63~106 rad/s'),
    'topspin':  dict(ko='톱스핀 (떨어짐)', icon=I['arrow_d'], axis='top', rate=(25.0, 60.0), knuckle=False,
                     src='드롭 슛; 문헌 직접값 없음 → 커브 킥 범위를 전용'),
    'backspin': dict(ko='백스핀 (떠오름)', icon=I['arrow_u'], axis='back', rate=(25.0, 60.0), knuckle=False,
                     src='칩/리프트 슛; 문헌 직접값 없음 → 커브 킥 범위를 전용'),
}
SPIN_ORDER = ['knuckle', 'straight', 'curve', 'topspin', 'backspin']
KNUCKLE = dict(cl=0.18, freq_hz=(1.5, 4.0), v_on=12.0, v_full=22.0)     # 측력 계수 진폭, 흔들림 주파수, 속도 램프


def pick(rng, order, enabled, forced):
    if forced in order:
        return forced
    pool = [k for k in order if enabled.get(k, True)] or order
    return pool[int(rng.integers(len(pool)))]


def sample_speed(rng, level, s):
    lv = LEVELS[level]
    if lv['speed'] is None:
        return float(rng.uniform(s['speed_min'], s['speed_max']))
    m, sd, lo, hi = lv['speed']
    return float(np.clip(rng.normal(m, sd), lo, hi))


def sample_spin(rng, spin, level, rate=None):
    """반환 dict(type, rate[rad/s], vec[3], knuckle dict|None). rate 를 주면 그 크기로."""
    sp = SPINS[spin]
    scale = LEVELS[level]['spin_scale']
    lo, hi = sp['rate']
    r = float(rate) if rate is not None else float(rng.uniform(lo, hi) * scale)
    r = abs(r)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    if sp['axis'] == 'side':
        vec = np.array([0.0, 0.0, sign * r])
    elif sp['axis'] == 'top':
        vec = np.array([0.0, -r, 0.0])          # ω×v (v=−x): ω_y<0 → 아래로
    elif sp['axis'] == 'back':
        vec = np.array([0.0, r, 0.0])
    else:                                       # random (너클): 작은 임의축
        v = rng.normal(size=3)
        vec = v / max(np.linalg.norm(v), 1e-9) * r
    kn = None
    if sp['knuckle']:
        kn = dict(cl=KNUCKLE['cl'], freq=float(rng.uniform(*KNUCKLE['freq_hz'])), phi=[float(rng.uniform(0, 2 * np.pi)) for _ in range(2)],
                  v_on=KNUCKLE['v_on'], v_full=KNUCKLE['v_full'])
    return dict(type=spin, rate=r, vec=[float(x) for x in vec], knuckle=kn, sign=sign)


def label(level, spin, rate=None):
    s = f'{LEVELS[level]["ko"]} · {SPINS[spin]["ko"]}'
    if rate is not None and not SPINS[spin]['knuckle']:
        s += f' {rate:.0f} rad/s'
    return s
