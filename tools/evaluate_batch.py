#!/usr/bin/env python3
"""run_batch.py 의 JSONL 을 슛별로 잘라 evaluate_shot 의 지표를 계산하고 표로 요약한다.
사용: evaluate_batch.py results/batch_001.jsonl [--json out.json]"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_shot import screen_angle_deg, zone_of, blocked, floor_z_from_plan, BALL_R  # noqa: E402


def split_shots(recs):
    shots, cur = {}, None
    for r in recs:
        if r['kind'] == 'event' and r.get('ev') == 'shot_place':
            cur = r['shot_id']
            shots[cur] = dict(plan=r['plan'], recs=[])
        if cur is not None:
            shots[cur]['recs'].append(r)
        if r['kind'] == 'event' and r.get('ev') == 'shot_end':
            cur = None
    return shots


def eval_shot(shot):
    recs, plan = shot['recs'], shot['plan']
    launch = next((r for r in recs if r['kind'] == 'event' and r.get('ev') == 'launch'), None)
    if launch is None:
        return dict(status='no_launch')
    t0 = launch['t_launch_wall']
    cross = plan['cross']
    floor_z = floor_z_from_plan(plan)
    gt_angle = screen_angle_deg(cross[1], cross[2], floor_z)
    gt_zone = zone_of(gt_angle)
    t_cross = t0 + plan['t_cross']
    status = []
    for r in recs:
        if r['kind'] == 'mlp_status':
            try:
                d = json.loads(r['s']); d['t_wall'] = r['t_wall']; status.append(d)
            except ValueError:
                pass
    cmds = [s for s in status if s.get('command_angle') is not None and s.get('point') and s['t_wall'] >= t0]
    before_cross = [s for s in cmds if s['t_wall'] <= t_cross + 0.02]
    keeper = [(r['t_wall'], r['deg']) for r in recs if r['kind'] == 'gt_keeper']
    out = dict(status='ok', gt_zone=gt_zone, gt_angle=round(gt_angle, 1), cross_y=round(cross[1], 2), cross_h=round(cross[2] - floor_z, 2),
               speed=round(plan['speed_x'], 1), t_cross=round(plan['t_cross'], 3))
    out['n_cmds'] = len(cmds)
    out['first_cmd_s'] = round(cmds[0]['t_wall'] - t0, 3) if cmds else None
    out['first_zone'] = cmds[0].get('output_section') if cmds else None
    last = before_cross[-1] if before_cross else None
    out['zone_at_cross'] = last.get('output_section') if last else None
    out['zone_correct'] = (out['zone_at_cross'] == gt_zone) if last else False
    out['zone_err'] = (abs(out['zone_at_cross'] - gt_zone) if last else None)
    if keeper:
        k_at = min(keeper, key=lambda kv: abs(kv[0] - t_cross))
        blk, geo = blocked(cross[1], cross[2], k_at[1], floor_z, float(plan.get('ball_radius', BALL_R)))
        out.update(keeper_at_cross=round(k_at[1], 1), blocked=blk, clearance=round(geo['clearance'], 3))
    ready = any(r['kind'] == 'ready_point' for r in recs)
    recpts = sum(1 for r in recs if r['kind'] == 'record_point')
    out.update(p1_ready=ready, record_points=recpts)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jsonl')
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.jsonl)]
    shots = split_shots(recs)
    rows = {k: eval_shot(v) for k, v in shots.items()}
    hdr = f"{'id':>3} {'gtZ':>3} {'gt°':>6} {'y':>6} {'h':>5} {'v':>5} | {'P1':>3} {'rec':>3} {'cmd':>3} {'1st_s':>6} {'Z1':>3} {'Zx':>3} {'ok':>3} | {'kpr°':>6} {'blk':>3} {'clr':>6}"
    print(hdr); print('-' * len(hdr))
    ok = blk = n = 0
    for k, r in rows.items():
        if r['status'] != 'ok':
            print(f'{k:>3} {r["status"]}'); continue
        n += 1; ok += bool(r['zone_correct']); blk += bool(r.get('blocked'))
        print(f"{k:>3} {r['gt_zone']:>3} {r['gt_angle']:>6} {r['cross_y']:>6} {r['cross_h']:>5} {r['speed']:>5} | "
              f"{'Y' if r['p1_ready'] else '-':>3} {r['record_points']:>3} {r['n_cmds']:>3} {str(r['first_cmd_s']):>6} {str(r['first_zone']):>3} "
              f"{str(r['zone_at_cross']):>3} {'Y' if r['zone_correct'] else '-':>3} | {str(r.get('keeper_at_cross')):>6} {'Y' if r.get('blocked') else '-':>3} {str(r.get('clearance')):>6}")
    if n:
        print(f'\nshots {n}: zone correct {ok}/{n} ({100*ok/n:.0f}%), blocked {blk}/{n} ({100*blk/n:.0f}%)')
    if a.json:
        json.dump(rows, open(a.json, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
