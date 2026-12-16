"""Keep historical evaluations stable while new recordings use the registered floor."""
import ast
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
from rl import oracle
import evaluate_batch
import evaluate_shot


def test_floor_aware_batch_preserves_old_recording_height_and_angle():
    def shot(z, floor=None):
        plan = dict(cross=[0., .2, z], t_cross=.5, speed_x=10.)
        if floor is not None:
            plan['floor_z'] = floor
        return dict(plan=plan, recs=[dict(kind='event', ev='launch', t_launch_wall=1.),
                                    dict(kind='gt_keeper', t_wall=1.5, deg=0.)])
    old = evaluate_batch.eval_shot(shot(.79))
    new = evaluate_batch.eval_shot(shot(1., 0.))
    for key in ('gt_angle', 'gt_zone', 'cross_h', 'blocked', 'clearance'):
        assert old[key] == new[key]
    assert old['cross_h'] == 1.
    assert evaluate_shot.floor_z_from_plan({}) == -.21
    with pytest.raises(ValueError, match='finite'):
        evaluate_shot.floor_z_from_plan(dict(floor_z=float('nan')))


def test_oracle_uses_per_shot_floor_but_live_geometry_uses_new_floor():
    assert oracle.GEO.floor_z == 0.
    def shot(z, floor=None):
        meta = dict(plan={})
        if floor is not None:
            meta['floor_z'] = floor
        return SimpleNamespace(meta=meta, frames=np.zeros((0, 12)), t_launch=0., t_cross=.5,
                               cross=np.array([0., .2, z]), pos=lambda t: np.zeros((len(t), 3)),
                               level='hs', spin='straight', speed=10.)
    old = oracle.run_shot(shot(.79), np.random.default_rng(1))
    new = oracle.run_shot(shot(1., 0.), np.random.default_rng(1))
    assert old['gt_angle'] == pytest.approx(new['gt_angle'])
    assert old['blocked'] == new['blocked']
    assert oracle.geometry_for_floor(-.3).pivot_z == pytest.approx(-.04)


def numerical_code(name, definitions):
    # Exercise the real NumPy paths when optional PyTorch is unavailable.
    tree = ast.parse((ROOT / 'rl' / name).read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in definitions]
    assert len(nodes) == len(definitions)
    scope = dict(np=np, GEO=oracle.GEO, geometry_for_floor=oracle.geometry_for_floor)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ROOT / 'rl' / name), 'exec'), scope)
    return scope


def test_prediction_geometry_metadata_preserves_legacy_and_new_evaluations(tmp_path):
    code = numerical_code('decide.py', {'Episodes', 'blocked_vec', 'ang_stats'})
    def episodes(z, floor=None):
        p = np.array([[1., .2, z, .4, .01, .01, .01]])
        y = np.array([[1., .2, z, .4]])
        m = np.array([[0, 0, .1, 0, .5, .2, z, .4, 3, 5, 0, 1]])
        fn = tmp_path / ('old.npz' if floor is None else 'new.npz')
        np.savez(fn, P=p, Y=y, M=m, **({} if floor is None else dict(floor_z=floor)))
        return code['Episodes'](fn)
    old, new = episodes(.79), episodes(1., 0.)
    assert old.geo.floor_z == -.21
    assert new.geo.floor_z == 0.
    assert old.gt_ang == pytest.approx(new.gt_ang)
    for ep in (old, new):
        angles, _ = code['ang_stats'](ep.P[:, 0], ep.geo)
        assert angles == pytest.approx(ep.gt_ang)
        assert code['blocked_vec'](ep.cy, ep.cz, ep.gt_ang, ep.geo).all()
    assert new.subset([0]).geo.floor_z == 0.


def test_tracking_build_rejects_mixed_floor_before_writing(tmp_path):
    code = numerical_code('track.py', {'build'})
    dets = tmp_path / 'dets.npz'
    np.savez(dets, dets=np.zeros((0, 14)))
    code.update(chunks=lambda _: ['a'], load_chunk=lambda _: [SimpleNamespace(meta=dict(floor_z=0.)),
                                                            SimpleNamespace(meta=dict(floor_z=-.21))])
    args = SimpleNamespace(dets=dets, data=tmp_path, out=tmp_path / 'events.npz')
    with pytest.raises(ValueError, match='different floor'):
        code['build'](args)
    assert not args.out.exists()


def test_tracking_checkpoint_rejects_cross_floor_weights_before_loading():
    code = numerical_code('track.py', {'load_track_checkpoint'})
    loaded = []
    net = SimpleNamespace(load_state_dict=loaded.append)
    code['load_track_checkpoint'](net, {'old_weights': 1}, -.21)
    code['load_track_checkpoint'](net, dict(floor_z=0., state_dict={'new_weights': 1}), 0.)
    assert loaded == [{'old_weights': 1}, {'new_weights': 1}]
    with pytest.raises(ValueError, match='floor mismatch'):
        code['load_track_checkpoint'](net, {'old_weights': 1}, 0.)
    assert len(loaded) == 2


def test_recorded_radius_changes_contact_without_reinterpreting_old_shots():
    radius = .69 / (2 * np.pi)
    old, _ = evaluate_shot.blocked(.383, 1., 0., floor_z=0.)
    new, _ = evaluate_shot.blocked(.383, 1., 0., floor_z=0., ball_radius=radius)
    assert not old and new
    def shot(r=None):
        plan = dict(cross=[0., .383, 1.], t_cross=.5, speed_x=10., floor_z=0.)
        if r is not None:
            plan['ball_radius'] = r
        return dict(plan=plan, recs=[dict(kind='event', ev='launch', t_launch_wall=1.),
                                   dict(kind='gt_keeper', t_wall=1.5, deg=0.)])
    assert not evaluate_batch.eval_shot(shot())['blocked']
    assert evaluate_batch.eval_shot(shot(radius))['blocked']
    with pytest.raises(ValueError, match='ball_radius'):
        evaluate_shot.blocked(.383, 1., 0., ball_radius=float('nan'))
