"""Read-only terminal view and validation plateau rule for continuous PPO."""
import json
import os
from pathlib import Path
import shutil
from statistics import mean
import sys
import time

INTERVAL = 128
VALIDATION_SHOTS = 24
PATIENCE = 8
MIN_SHOTS = 1024


def history(path, limit=None):
    if not path.is_file():
        return []
    rows = []
    with path.open('rb') as f:
        if limit:
            # Do not rescan a long training log on every redraw.
            f.seek(max(0, path.stat().st_size - limit*8192))
        for line in f:
            try:
                rows.append(json.loads(line))
            except (ValueError, UnicodeError):
                continue  # partial write or first partial line
    return rows[-limit:] if limit else rows


def plateau(rows, patience=PATIENCE, minimum=MIN_SHOTS):
    """Only distinct, equally sized fixed-seed motor validations count."""
    if not rows:
        return dict(stale=0, converged=False, stable=False, patience=patience, minimum=minimum)
    data = {}
    for r in rows:
        if r.get('simulated_motor') and r['shots'] == rows[-1]['shots']:
            data[r['trained_shots']] = r
    best_hits = best_reward = -float('inf')
    stale = 0
    for r in data.values():
        improved = r['correct'] > best_hits or r['mean_reward'] > best_reward + .25
        if improved:
            best_hits = max(best_hits, r['correct'])
            best_reward = max(best_reward, r['mean_reward'])
        stale = 0 if improved else stale + 1
    window = list(data.values())[-patience:]
    half = patience // 2
    def shift(key):
        return abs(mean(r[key] for r in window[:half]) - mean(r[key] for r in window[half:]))
    stable = (len(window) == patience and shift('correct') <= 1 and shift('mean_reward') <= 1.
              and all(r.get('emitted', 1) > 0 for r in window))
    return dict(stale=stale, patience=patience, minimum=minimum, stable=stable,
                converged=bool(stable and stale >= patience and rows[-1]['trained_shots'] >= minimum))


def chart(values, width, height):
    if not values:
        return ['  데이터 대기 중']
    if len(values) > width:
        values = [mean(values[i*len(values)//width:(i+1)*len(values)//width]) for i in range(width)]
    lo, hi = min(values), max(values)
    if hi == lo:
        hi, lo = hi+1, lo-1
    grid = [[' ']*len(values) for _ in range(height)]
    for x, v in enumerate(values):
        y = round((hi-v)/(hi-lo)*(height-1))
        if x:
            for k in range(min(prev, y)+1, max(prev, y)):
                grid[k][x] = '│'
        grid[y][x] = '●'
        prev = y
    return [f'{hi-i*(hi-lo)/(height-1):6.1f} │'+''.join(line) for i, line in enumerate(grid)]


def render(root, width=84, height=26):
    def read(name):
        path = root / name
        return json.loads(path.read_text()) if path.exists() else {}
    stats = read('progress.json')
    rows = history(root/'training.jsonl', 320)
    checks = [v for v in history(root/'validation.jsonl', 128) if v.get('simulated_motor')]
    recent = rows[-100:]
    state = stats.get('state', 'waiting')
    if state in ('starting', 'training', 'validating', 'tuning', 'resizing') and not Path('/proc',str(stats.get('pid'))).exists():
        state = 'inactive'
    names = dict(starting='준비', tuning='병렬 속도 측정 중', resizing='병렬 축소 중', training='학습 중', validating='검증 중', stopped='정지',
                 converged='검증 정체로 종료', error='오류', inactive='실행 종료', waiting='대기')
    lines = [f"RoboKeeperSim   PPO  │  {names.get(state,state)}   ·   {stats.get('workers',1)}개 환경   ·   {stats.get('time','')}",
             f"누적 {stats.get('shots',0):,}슛   업데이트 {stats.get('updates',0):,}회   이번 실행 {stats.get('count',0):,}슛"]
    if 'batch_size' in stats:
        lines.append(f"환경 한도 {stats['worker_limit']}개   PPO 배치 {stats['batch_size']}슛   병렬 축소 {stats['reductions']}회")
    if stats.get('benchmark'):
        rates = stats['benchmark']
        best = max(rates, key=rates.get)
        lines.append(f"초기 측정 최고 {best}개 환경에서 {rates[best]:.3f} 슛/초")
    if state == 'validating':
        progress = read('validation_progress.json')
        lines.append(f"고정 슛 재시뮬레이션    {progress.get('done',0)}/{progress.get('shots','—')}슛")
    if state == 'error':
        lines.append("오류 상세 정보는 background.log에서 확인하세요.")
    if recent:
        acc = mean(float(r['first_correct']) for r in recent)
        lines.append(f"최근 {len(recent)}슛   첫 정답 {acc:.1%}   평균 보상 {mean(r['reward'] for r in recent):+.2f}   변경 {mean(r['changes'] for r in recent):.2f}회/슛")
    w = max(10, min(width-11, 112))
    h = max(3, min(8, (height-14)//2))
    vals = [r['reward'] for r in rows]
    lines += ['', '훈련 보상  ·  8슛 이동평균   과거 → 최근']
    lines += chart([mean(vals[max(0,i-7):i+1]) for i in range(len(vals))], w, h)
    lines += ['', '고정 검증  ·  평균 보상']
    lines += chart([v['mean_reward'] for v in checks], w, h)
    if checks:
        d = checks[-1]
        lines.append(f"검증 {d['trained_shots']}슛 시점   첫 정답 {d['correct']}/{d['shots']}   보상 {d['mean_reward']:+.2f}   스캔 정답 {d.get('scan_accuracy') or 0:.1%}")
    if stats.get('patience'):
        lines.append(f"개선 정체 {stats['stale']}/{stats['patience']}회   최소 {stats['minimum']}슛   안정성 {'충족' if stats['stable'] else '확인 중'}")
    lines.append('Ctrl+C  화면 닫기  ·  백그라운드 학습은 유지됩니다')
    return '\n'.join(lines)


if __name__ == '__main__':
    root = Path(os.environ['RKSIM_RESULTS'])/'continuous'
    interactive = sys.stdout.isatty() and '--once' not in sys.argv
    try:
        if interactive:
            print('\033[?1049h\033[?25l', end='')
        while True:
            screen = render(root, *shutil.get_terminal_size((84, 26)))
            if not interactive:
                print(screen)
                break
            print('\033[H' + '\033[K\n'.join(screen.splitlines()) + '\033[J', end='', flush=True)
            time.sleep(2)
    except KeyboardInterrupt:
        pass
    finally:
        if interactive:
            print('\033[?25h\033[?1049l', end='', flush=True)
