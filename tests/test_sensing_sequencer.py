"""Production shot scheduling against the real temporal engine, without GPU."""
import importlib
import importlib.util
from pathlib import Path
import sys
import types

import numpy as np
import pytest

from sensing_fixtures import engine

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runner(monkeypatch):
    # Replace only scene geometry allocation; execution, ballistics and recorder
    # sequencing below are the unmodified production module, not AST copies.
    package = types.ModuleType('_sequencer_fixture')
    package.__path__ = [str(ROOT/'rk_sim')]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    for name in ('engine', 'ball', 'keeper', 'evaluate', 'shots', 'mocap'):
        monkeypatch.setitem(sys.modules, f'{package.__name__}.{name}', importlib.import_module(f'rk_sim.{name}'))
    scene = types.ModuleType(f'{package.__name__}.scene')
    scene.DEFAULT_PARAMS = engine().scene.p
    monkeypatch.setitem(sys.modules, scene.__name__, scene)
    spec = importlib.util.spec_from_file_location(f'{package.__name__}.runner', ROOT/'rk_sim/runner.py')
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def sequencer(runner, e):
    cond = runner.merge_cond(runner.DEFAULT_COND, dict(shot=dict(kicker=False),
                            keeper=dict(source='ideal', ideal_delay=.0374)))
    seq = runner.ShotSequencer(e, cond, np.random.default_rng(1), log=lambda *args: None)
    plan = dict(pos=[8., 0., .29], vel=[-20., 0., 1.], t_cross=.4,
                cross=[0., -.5, .8], y=-.5, h=1.01, speed=20., spin=0.,
                label='test', aim=[0., -.5, .8])
    seq.place(plan)
    seq.kick()
    return seq


def test_launch_never_uses_an_overlapping_past_scan_start(runner):
    e = engine()
    e.scene_update(.1)
    assert e.next_event_time() < e.t
    seq = sequencer(runner, e)
    assert seq.rec.t_launch == e.t == .1
    assert e.ball.t0 == .1
    assert e.ground_truth(.05).get('ball_center') is None


def test_ideal_command_occurs_at_exact_scheduled_time_between_frame_ticks(runner):
    e = engine()
    seq = sequencer(runner, e)
    e.scene_update(.05)
    assert len(seq.rec.cmds) == 1
    assert seq.rec.cmds[0][0] == .0374
    assert seq.rec.row()['first_cmd_s'] == .037
    seq.tick()
    assert len(seq.rec.cmds) == 1


def test_aborted_shot_does_not_receive_its_old_scheduled_command(runner):
    e = engine()
    seq = sequencer(runner, e)
    seq.abort()
    e.scene_update(.1)
    assert e.keeper.last_target_t is None


def test_crossing_keeper_angle_is_sampled_at_cross_not_chunk_endpoint(runner):
    e = engine()
    seq = sequencer(runner, e)
    e.scene_update(.41)
    assert seq.rec.keeper_at_cross == e.ground_truth(.4)['keeper_angle_deg']


@pytest.mark.parametrize('profile', ['historical_20261110', 'recent_20261201'])
def test_sensor_profile_is_propagated_to_engine_factory(runner, monkeypatch, profile):
    captured = {}
    def factory(pattern, **kwargs):
        captured.update(kwargs)
        return engine(profile=kwargs['timing_profile'])
    monkeypatch.setattr(runner, 'Engine', factory)
    cond = runner.merge_cond(runner.DEFAULT_COND, dict(shot=dict(kicker=False), sensor=dict(timing_profile=profile)))
    result = runner.make_engine(cond)
    assert result.timing.profile == profile
    assert captured['timing_profile'] == profile
