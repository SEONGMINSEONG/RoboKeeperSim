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


def sequencer(runner, e, prediction_only=False):
    cond = runner.merge_cond(runner.DEFAULT_COND, dict(shot=dict(kicker=False),
                            keeper=dict(source='ideal', ideal_delay=.0374)))
    seq = runner.ShotSequencer(e, cond, np.random.default_rng(1), log=lambda *args: None,
                               prediction_only=prediction_only)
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


@pytest.mark.parametrize('floor,radius', [(-.21, .105), (0., .105), (-.35, .15)])
def test_planned_shot_stays_on_floor_until_kicked(runner, floor, radius):
    e = engine()
    e.scene.p.update(floor_z=floor, ball_radius=radius)
    e.ball_params.floor_z, e.ball_params.radius = floor, radius
    cond = runner.merge_cond(runner.DEFAULT_COND, dict(shot=dict(
        kicker=False, x0_jitter=0., y0_jitter=0., z0=.29)))
    assert 'z0' not in cond['shot']
    seq = runner.ShotSequencer(e, cond, np.random.default_rng(1), log=lambda *args: None)
    plan = seq.plan_shot([0., .8, 15., 0.])
    assert plan is not None
    assert plan['pos'] == pytest.approx([8.5, 0., floor + radius])
    assert plan['floor_z'] == floor
    assert seq.place(plan)
    e.scene_update(.2)
    assert e.ground_truth(.2)['ball_center'][2] - radius == pytest.approx(floor)
    assert seq.kick()
    assert e.ball.pos[2] - radius == pytest.approx(floor)
    e.scene_update(.21)
    assert e.ball.pos[2] > floor + radius


@pytest.fixture
def scenario_runner(runner, monkeypatch):
    # Only GPU allocations are replaced; scenario loading and shot solving are real.
    import rk_sim
    scene = sys.modules[runner.__package__ + '.scene']
    monkeypatch.setitem(sys.modules, 'rk_sim.scene', scene)
    monkeypatch.setattr(rk_sim, 'scene', scene, raising=False)
    spec = importlib.util.spec_from_file_location('_ground_scenario_fixture', ROOT/'tools/run_sim.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def factory(pattern, scene_params=None, **kwargs):
        e = engine()
        e.scene.p.update(scene_params or {})
        e.ball_params.floor_z = e.scene.p['floor_z']
        e.ball_params.radius = e.scene.p['ball_radius']
        return e

    monkeypatch.setattr(module, 'Engine', factory)
    return module


@pytest.mark.parametrize('name', ['static_ball', 'shot_from_placement', 'shot_center'])
def test_ground_scenarios_follow_changed_floor_and_radius(scenario_runner, name):
    import yaml
    cfg = yaml.safe_load((ROOT/'scenarios'/f'{name}.yaml').read_text())
    cfg['scene'] = dict(floor_z=-.3, ball_radius=.14)
    e, plan = scenario_runner.setup_engine(cfg, None)
    assert plan['ball_radius'] == pytest.approx(.14)
    if plan['mode'] == 'shot':
        assert plan['pos'][2] == pytest.approx(-.16)
    if plan['mode'] == 'static' or cfg['ball'].get('place_before'):
        assert e.ground_truth(0.)['ball_center'][2] == pytest.approx(-.16)


def test_scenario_preserves_explicit_airborne_position(scenario_runner):
    e, _ = scenario_runner.setup_engine(dict(ball=dict(mode='static', pos=[5., 0., 1.])), None)
    assert e.ground_truth(0.)['ball_center'] == pytest.approx([5., 0., 1.])


def test_default_static_scenario_starts_on_floor(scenario_runner):
    e, _ = scenario_runner.setup_engine({}, None)
    assert e.ground_truth(0.)['ball_center'] == pytest.approx([8.5, 0., .105])


@pytest.mark.parametrize('position', [[8.5, 0.], [8.5, 0., float('nan')]])
def test_scenario_rejects_invalid_positions(scenario_runner, position):
    with pytest.raises(ValueError, match='finite coordinates'):
        scenario_runner.setup_engine(dict(ball=dict(pos=position)), None)


def test_prediction_only_ignores_manual_commands_collision_and_block_score(runner):
    e = engine()
    seq = sequencer(runner, e, prediction_only=True)
    seq.manual(60)
    e.scene_update(.41)
    assert e.ball.collider is None and not seq.rec.cmds
    assert e.keeper.last_target_t is None and seq.rec.keeper_at_cross is None
    seq._finish_shot()
    assert seq.rec.done and seq.n_done == 1 and not seq.met.shots
    assert seq.rec.blocked is None and seq.rec.clearance is None


def test_prediction_stream_drives_sim_motor_and_returns_without_extra_policy_commands(runner):
    e = engine()
    seq = sequencer(runner, e, prediction_only=True)
    events = []
    seq.events = lambda kind, data: events.append((kind, data))
    for i, z in enumerate([4, 4, 5]):
        seq.on_prediction(seq.rec.t_launch + .05*i, z)
    assert [v[2] for v in seq.rec.cmds] == [4, 4, 5]
    assert [v['zone'] for k, v in events if k == 'zone_command'] == [4, 4, 5]
    assert e.keeper.last_target_t == pytest.approx(.1)
    e.scene_update(.2)
    assert e.keeper.target == runner.ZONE_ANGLE[5]
    assert 0 < e.scene.keeper_angle < 37.5
    assert e.ball.collider is None
    assert e.ground_truth(.015)['keeper_angle_deg'] == 0.
    e.scene_update(.405)
    seq.tick()
    assert e.keeper.last_target_t == pytest.approx(.405)
    e.scene_update(.5)
    seq.tick()
    assert e.keeper.target == 0. and e.keeper.last_target_t == pytest.approx(.405)
    assert len(seq.rec.cmds) == 3 and seq.rec.blocked is None
    e.scene_update(1.2)
    assert abs(e.keeper.angle) < 1.


def test_policy_command_on_rounded_publication_tick_never_rewinds(runner):
    e = engine()
    seq = sequencer(runner, e, prediction_only=True)
    e.schedule_observation(.0503, lambda: seq.on_prediction(.0503, 12))
    e.scene_update(.15)
    assert .0503 <= e.keeper.last_target_t <= .0513
    assert e.keeper.angle < 0 and e.keeper.state == 'DEFEND'
    assert seq.rec.cmds[0][0] == pytest.approx(.0503)


@pytest.mark.parametrize("empirical,radius,expected", [
    (False, None, .105), (True, None, .69 / (2 * np.pi)), (False, .12, .12),
])
def test_app_uses_measured_physics_with_active_geometry(runner, monkeypatch, empirical, radius, expected):
    captured = {}

    def factory(pattern, **kwargs):
        captured.update(kwargs)
        return engine()

    monkeypatch.setattr(runner, 'Engine', factory)
    cond = runner.merge_cond(runner.DEFAULT_COND, dict(
        shot=dict(kicker=False), sensor=dict(empirical_ball=empirical), scene=dict(floor_z=0.)))
    if radius is not None:
        cond['scene']['ball_radius'] = radius
    runner.make_engine(cond)
    params = captured['ball_params']
    assert params.mass == .4 and params.restitution == .79
    assert params.single_bounce and callable(params.floor_impact)
    assert params.floor_z == captured['scene_params']['floor_z'] == 0.
    assert params.radius == captured['scene_params']['ball_radius'] == pytest.approx(expected)
    assert cond['scene']['ball_radius'] == (radius or .105)
