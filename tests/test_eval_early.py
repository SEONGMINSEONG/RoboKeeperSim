"""CPU checks for continuous commands, GT isolation and graceful headless stop."""
import json
import signal
from types import SimpleNamespace as NS

import numpy as np
import pytest

torch = pytest.importorskip('torch')
from tools import eval_early, train_early


def shot(times, *, label=6):
    rec = NS(id=1, gt_zone=12, t_launch=1., t_cross=1.4)
    frames = []
    for t in times:
        f = NS(xyz=np.array([[7., 0., .3]]), timestamp=np.array([t-.01]), t_emit=t,
               entity=np.array([label]), hit=np.ones(1, bool), ring=np.zeros(1))
        frames.append((t, 'lidar1', np.eye(4), f))
    return rec, frames


def replay(monkeypatch, actions, records):
    def scripted(net, points, hidden, started):
        assert not net.training and not torch.is_grad_enabled()
        index = 0 if hidden is None else hidden
        assert started == any(actions[:index])
        return actions[index], index + 1

    monkeypatch.setattr(eval_early, 'predict_command', scripted)
    policy = torch.nn.Module()
    result = eval_early.evaluate(policy, records)
    assert policy.training
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    return result


def test_first_scan_and_each_following_command_count(monkeypatch):
    report = replay(monkeypatch, [0, 12, 2, 12], [shot([.9, 1.07, 1.15, 1.26, 1.4]), shot([])])
    row = report['shots'][0]['learned']
    assert row['actions'] == [0, 12, 2, 12] and row['changes'] == 2
    assert row['first'] == 1 and row['first_zone'] == 12 and row['first_correct']
    s = report['summary']['learned']
    assert s['accuracy'] == .5 and s['missing'] == 1
    assert s['command_ms'] == 70 and s['latency_ms'] == 0
    assert s['scan_count'] == 3 and s['scan_accuracy'] == pytest.approx(2/3)
    assert s['command_rate'] == 1 and s['change_rate'] == 1


def test_label_changes_cannot_trigger_or_suppress_commands(monkeypatch):
    report = replay(monkeypatch, [0, 12, 12], [shot([.9, 1.1, 1.2]), shot([.9, 1.1, 1.2], label=8)])
    first, second = [s['learned'] for s in report['shots']]
    assert first['actions'] == second['actions']
    assert first['first_correct'] and second['outcome'] == 'early'
    assert second['first'] is None and second['latency_ms'] is None
    assert report['summary']['learned']['accuracy'] == .5


def test_onset_uses_only_roi_returns_and_silence_counts_in_denominator(monkeypatch):
    rec, frames = shot([1.03, 1.1, 1.2, 1.3])
    frames[0][-1].xyz[0, 0] = 9.2  # true return, outside input ROI
    report = replay(monkeypatch, [0, 0, 10, 12], [(rec, frames)])
    s = report['summary']['learned']
    assert s['late'] == 1 and s['delay_scans'] == 1 and s['latency_ms'] == 100
    assert s['accuracy'] == 0 and s['first_error'] == 2
    assert s['scan_accuracy'] == pytest.approx(1/3)
    assert s['command_rate'] == pytest.approx(2/3)


def test_unsorted_input_is_rejected(monkeypatch):
    with pytest.raises(ValueError, match='chronological'):
        replay(monkeypatch, [0, 0], [shot([1.1, 1.05])])


def test_headless_sigterm_flushes_without_validation(tmp_path, monkeypatch):
    events = []

    class Resume:
        seed, count, total, loss = 1, 0, 80, None

        def status(self):
            return dict(shots=self.total, updates=10, n=self.count, accuracy='—', scan_accuracy='—',
                        early=0, late=0, missing=0, changes=0)

        def frame(self, *args):
            self.total += 1
            self.count += 1
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)

        def save(self):
            events.append(('save', self.total))

        def close(self):
            events.append('close')

    simulator = NS(step_to_next_frame=lambda: ('lidar1', None), destroy=lambda: events.append('destroy'))
    seq = NS(start_series=lambda n: None, on_frame=lambda *_: None, tick=lambda: None)
    monkeypatch.setattr(train_early, 'Trainer', lambda root: Resume())
    monkeypatch.setattr(train_early, 'make_engine', lambda *a, **kw: simulator)
    monkeypatch.setattr(train_early, 'ShotSequencer', lambda *a, **kw: seq)
    monkeypatch.setattr(train_early, 'validate', lambda *a: pytest.fail('validation disabled'))
    original = signal.getsignal(signal.SIGTERM)
    train_early.run(tmp_path, shots=8, validation_shots=0, interval=1)
    assert signal.getsignal(signal.SIGTERM) == original
    assert events == [('save', 81), 'close', 'destroy']
    assert json.loads((tmp_path/'progress.json').read_text())['state'] == 'stopped'


def test_validation_uses_packaged_warm_then_latest_and_preserves_best(tmp_path, monkeypatch):
    trainer = NS(net=torch.nn.Module(), root=tmp_path, path=tmp_path/'latest.pt', total=0,
                 initial_path=tmp_path/'continuous_warm.pt')
    trainer.initial_path.write_bytes(b'warm')
    stats = dict(shots=10, correct=2, accuracy=.2, mean_reward=1.)
    monkeypatch.setattr(train_early, 'Trainer', lambda *a, **kw: NS(close=lambda: None))
    monkeypatch.setattr(eval_early, 'evaluate_live', lambda *args: {'summary': {'learned': dict(stats)}})
    train_early.validate(trainer, 10)
    best = tmp_path/'best.pt'
    assert best.read_bytes() == b'warm'
    trainer.total = 8
    trainer.path.write_bytes(b'updated')
    stats.update(correct=3, accuracy=.3)
    train_early.validate(trainer, 10)
    assert best.read_bytes() == b'updated'
    trainer.total = 16
    trainer.path.write_bytes(b'worse')
    stats.update(correct=1, accuracy=.1)
    train_early.validate(trainer, 10)
    assert best.read_bytes() == b'updated'
    assert json.loads((tmp_path/'best.json').read_text())['trained_shots'] == 8


def test_plateau_needs_stability_and_distinct_matching_checks():
    from tools.train_monitor import plateau
    rows = [dict(trained_shots=i*128, correct=6, mean_reward=4., shots=24, simulated_motor=True)
            for i in range(9)]
    assert not plateau(rows[:-1]+[rows[-2]])['converged']
    assert plateau(rows)['converged']
    assert not plateau(rows, minimum=1200)['converged']
    for change in (dict(correct=7), dict(mean_reward=4.26), dict(shots=12),
                   dict(simulated_motor=False), dict(emitted=0)):
        assert not plateau(rows[:-1]+[dict(rows[-1], **change)])['converged']
    assert not plateau(rows[:5]+[dict(r, mean_reward=-5.) for r in rows[5:]])['converged']


def test_capacity_reserves_desktop_headroom_and_handles_missing_driver(monkeypatch):
    from tools import rollouts
    monkeypatch.setattr(rollouts.os, 'sched_getaffinity', lambda _: set(range(8)))
    monkeypatch.setattr(rollouts.subprocess, 'check_output', lambda *a, **k: '3350')
    assert rollouts.capacity() == 2
    monkeypatch.setattr(rollouts.subprocess, 'check_output', lambda *a, **k: '2100')
    assert rollouts.capacity() == 1


def test_monitor_without_data_and_partial_line(tmp_path):
    from tools.train_monitor import render
    assert '데이터 대기' in render(tmp_path)
    (tmp_path/'training.jsonl').write_text('{"reward":-10,"first_correct":false,"changes":2}\n{"reward"')
    screen = render(tmp_path)
    assert '평균 보상 -10.00' in screen and '●' in screen


def test_default_unbounded_run_stops_at_validated_plateau(tmp_path, monkeypatch):
    class Learner:
        seed, count, total, loss = 3, 0, 1024, None
        def status(self):
            return dict(shots=self.total, updates=128, n=self.count, accuracy='—', scan_accuracy='—',
                        early=0, late=0, missing=0, changes=0)
        def save(self):
            pass
        def close(self):
            pass

    def validate(learner, *args):
        row = dict(simulated_motor=True, trained_shots=learner.total, shots=24, correct=7, mean_reward=3., emitted=160)
        with (tmp_path/'validation.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')

    seq = NS(start_series=lambda n: None, on_frame=lambda *_: None, tick=lambda: None)
    learner = Learner()
    def step(*args):
        learner.total += 1
        learner.count += 1
        assert learner.count <= 8
    learner.frame = step
    monkeypatch.setattr(train_early, 'validate', validate)
    monkeypatch.setattr(train_early, 'Trainer', lambda _: learner)
    monkeypatch.setattr(train_early, 'ShotSequencer', lambda *a, **kw: seq)
    monkeypatch.setattr(train_early, 'make_engine', lambda *a, **kw: NS(
        step_to_next_frame=lambda: ('lidar2', None), destroy=lambda: None))
    train_early.run(tmp_path, interval=1, validation_shots=24)
    state = json.loads((tmp_path/'progress.json').read_text())
    assert state['state'] == 'converged' and state['stale'] == learner.count == 8
