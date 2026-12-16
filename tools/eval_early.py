#!/usr/bin/env python3
"""Evaluate movement onset and continuous zone commands from causal ROI point streams."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean, median
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rl.p2 import Trainer, predict_command, score_commands
from rl.p2_input import observe


def _shot(net, rec, frames):
    actions, times = [], []
    hidden = first = None
    started = False
    for t, key, transform, frame in frames:
        if t >= rec.t_cross:
            break
        if (times and t < times[-1]) or t + 1e-9 < frame.t_emit:
            raise ValueError('Scans must arrive in chronological order after publication')
        points, idx = observe(frame, transform, key)
        zone, hidden = predict_command(net, points, hidden, started)
        started = started or bool(zone)
        actions.append(int(zone))
        times.append(float(t))

        # Scoring only. A raw return outside the input ROI cannot establish onset.
        if first is None and t > rec.t_launch:
            moving = (frame.hit.ravel()[idx] & (frame.entity.ravel()[idx] == 6)
                      & (frame.timestamp.ravel()[idx] > rec.t_launch))
            if moving.any():
                first = len(actions) - 1

    return _result(rec, actions, times, first)


def _result(rec, actions, times, first):
    truth = int(rec.gt_zone)
    result = score_commands(actions, first, truth)
    issued = next((i for i, z in enumerate(actions) if z), None)

    def ms(i, start):
        return round((times[i] - float(start)) * 1000, 6) if i is not None else None

    comparable = issued is not None and first is not None
    result.update(actions=actions, first=first, issued=issued, commands=sum(map(bool, actions)),
                  onset_ms=ms(first, rec.t_launch), command_ms=ms(issued, rec.t_launch),
                  latency_ms=ms(issued, times[first]) if comparable else None,
                  delay_scans=max(0, issued - first) if comparable else None,
                  first_error=abs(actions[issued] - truth) if issued is not None else None)
    return dict(shot=int(rec.id), truth=truth, learned=result)


def _summary(rows):
    n = len(rows)

    def stat(key, func=median):
        values = [r[key] for r in rows if r[key] is not None]
        return func(values) if values else None

    correct = sum(bool(r['first_correct']) for r in rows)
    changes = sum(r['changes'] for r in rows)
    pairs = sum(max(0, r['commands'] - 1) for r in rows)
    scans = sum(r['scan_count'] for r in rows)
    hits = sum(r['scan_correct'] for r in rows)
    emitted = sum(r['emitted'] for r in rows)
    counts = {k: sum(r['outcome'] == k for r in rows) for k in ('early', 'late', 'wrong', 'missing')}
    on_time = sum(r['first'] is not None and r['first'] == r['issued'] for r in rows)
    # Include premature, silent and unobservable shots in the first-scan denominator.
    return dict(shots=n, **counts, correct=correct, accuracy=correct / n,
                no_onset=sum(r['first'] is None for r in rows), on_time=on_time,
                timing_accuracy=on_time / n,
                scan_correct=hits, scan_count=scans, scan_accuracy=hits / scans if scans else None,
                emitted=emitted, command_rate=emitted / scans if scans else None,
                changes=changes, changes_per_shot=changes / n,
                change_rate=changes / pairs if pairs else None,
                changed_shots=sum(r['changes'] > 0 for r in rows),
                first_error=stat('first_error', mean),
                onset_ms=stat('onset_ms'), command_ms=stat('command_ms'),
                latency_ms=stat('latency_ms'), delay_scans=stat('delay_scans', mean),
                mean_reward=stat('reward', mean))


@torch.inference_mode()
def evaluate(net, records):
    """Replay chronological scans, resetting the policy exactly once per shot."""
    training = net.training
    net.eval()
    try:
        rows = [_shot(net, rec, frames) for rec, frames in records]
    finally:
        net.train(training)
    if not rows:
        raise ValueError('No shots to evaluate')
    return dict(summary={'learned': _summary([r['learned'] for r in rows])}, shots=rows)


@torch.inference_mode()
def evaluate_live(trainer, seed, shots, stop=lambda: False):
    """Regenerate each LiDAR sweep after applying prior commands from this policy."""
    import numpy as np
    from rl.p2 import condition
    from rk_sim.runner import ShotSequencer, make_engine

    if not trainer.evaluate or trainer.count:
        raise ValueError('Live evaluation requires a fresh frozen evaluator')
    c = condition(seed)
    engine = make_engine(c, seed=seed)
    rows = []
    try:
        seq = ShotSequencer(engine, c, np.random.default_rng(seed), log=lambda _: None,
                            prediction_only=True)
        seq.start_series(shots)
        while len(rows) < shots:
            if stop():
                return None
            key, frame = engine.step_to_next_frame()
            seq.on_frame(key, frame)
            trainer.frame(seq, key, frame)
            if trainer.count > len(rows):
                row = _result(seq.rec, *trainer.last_sequence)
                row['keeper_deg'] = round(engine.ground_truth(seq.rec.t_cross)['keeper_angle_deg'], 3)
                rows.append(row)
                if getattr(trainer, 'validation_progress', False):
                    tmp = trainer.root/'validation_progress.tmp'
                    tmp.write_text(json.dumps(dict(done=len(rows), shots=shots)))
                    tmp.replace(trainer.root/'validation_progress.json')
            seq.tick()
    finally:
        engine.destroy()
    return dict(summary={'learned': _summary([r['learned'] for r in rows])}, shots=rows,
                simulated_motor=True)


def main():

    root = Path(os.environ.get('RKSIM_RESULTS') or Path.home() / 'RoboKeeperSim_results')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=root / 'continuous')
    parser.add_argument('--seed', type=int, default=92001)
    parser.add_argument('--shots', type=int, default=24)
    parser.add_argument('--out', type=Path, help='Save summary and per-shot commands as JSON')
    args = parser.parse_args()
    if args.shots <= 0:
        parser.error('--shots must be positive')
    trainer = Trainer(args.model_dir, evaluate=True, write_log=False)
    try:
        result = evaluate_live(trainer, args.seed, args.shots)
        result.update(seed=args.seed, trained_shots=trainer.total)
    finally:
        trainer.close()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result['summary'], indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
