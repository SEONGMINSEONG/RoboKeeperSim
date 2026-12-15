"""Empirical ball response does not change TF, the SDK grid, or simulation time."""
import os
from pathlib import Path

import numpy as np
import pytest

from rk_sim.ball import BallParams
from rk_sim.ball_response import BallResponse, RADIUS
from rk_sim.keeper import KeeperModel
from rk_sim.world import WorldTimeline

ROOT = Path(__file__).resolve().parents[1]


def test_vector_history_matches_single_firing_queries_across_events():
    world = WorldTimeline(KeeperModel(), BallParams(), None)
    world.place_ball([8.5, 0., RADIUS])
    world.schedule(.033, lambda: world.launch_ball([8.5, 0., RADIUS], [-12., 0., 3.], (0, 0, 0)))
    world.schedule(.087, world.remove_ball)
    world.advance_to(.1)
    times = np.array([.04, .03299, .087, .033, .071038, .04, .1, .0])
    centers, grounded = world.ball_samples(times)
    expected = [world.sample(t).get('ball_center', [np.nan]*3) for t in times]
    np.testing.assert_allclose(centers, expected, atol=1e-12)
    np.testing.assert_array_equal(grounded, times < .033)
    with pytest.raises(ValueError):
        world.ball_samples([.1001])


def test_ball_response_uses_relative_geometry_and_preserves_empty_channels():
    model = BallResponse(1)
    v = np.tile([8.5, 0., .06], (4, 1))
    u = np.array([[1., 0., 0.], [1., .03, 0.], [1., 0., .02], [1., 0., 0.]])
    u /= np.linalg.norm(u, axis=1)[:, None]
    p, d = model.predict(v, u, np.array([1, 1, 2, 9]), 1, np.ones(4, bool))
    assert p[0] > .9 and p[1] < .01 and p[2] > .9 and p[3] == 0
    assert d[2] < d[0] < 8.5
    p, d = model.predict(v, u, np.arange(4), 1, np.zeros(4, bool))
    assert np.isfinite(d).all() and p[0] > p[1]


@pytest.mark.skipif(os.environ.get('RKSIM_GPU_TESTS') != '1', reason='Explicit GPU run required')
@pytest.mark.parametrize('backend', ['cpp', 'python'])
def test_empirical_capture_and_occlusion(backend):
    from rk_sim.engine import Engine
    from rk_sim.scene import BALL, WALL
    from rk_sim.airy_geometry import sdk_points
    opts = dict(empirical_ball=True, backend=backend)
    with pytest.raises(ValueError):
        Engine(ROOT/'config/airy_pattern.npz', scene_params={'ball_radius': .15}, sensor_kw=opts)
    e = Engine(ROOT/'config/airy_pattern.npz', sensor_kw=opts, timing_enabled=False)
    try:
        e.place_ball([8.5, 0., RADIUS])
        for _ in range(2):
            key, fr = e.step_to_next_frame()
            sensor = e.sensors[key]
            hit = fr.entity == BALL
            assert hit.any() and set(np.where(hit)[1]) <= {1, 2}
            xyz, _, ok = sdk_points(fr.distance, sensor.p.azimuth_units, sensor.p.calibration)
            np.testing.assert_array_equal(fr.hit, ok)
            np.testing.assert_array_equal(xyz, fr.xyz)
            before = fr.timestamp.copy()
            # A nearer surface on all rays must prevent any ball return.
            fr.distance[:] = 2.
            fr.entity[:] = WALL
            e.ball_response.apply(sensor, fr, np.broadcast_to([8.5, 0., RADIUS], (hit.size, 3)), np.ones(hit.size, bool))
            assert (fr.entity == WALL).all() and (fr.distance == 2.).all()
            np.testing.assert_array_equal(before, fr.timestamp)
            fr.entity[hit] = BALL
            e.ball_response.apply(sensor, fr, np.full((hit.size, 3), np.nan), np.zeros(hit.size, bool))
            assert not fr.hit[hit].any() and not fr.entity[hit].any()
        e.remove_ball()
        e.step_to_next_frame()
        assert not (e.step_to_next_frame()[1].entity == BALL).any()
    finally:
        e.destroy()


def test_flight_range_contrast_is_local_to_low_channels_and_interpolates():
    model = BallResponse(42)
    channel = np.array([1, 2, 1, 2, 1, 2, 1, 2, 13, 95])
    d = np.array([4., 4., 5., 5., 4.5, 4.5, 1.4, 1.4, 4., 4.])
    height = np.full_like(d, .2)
    contrast = model._low_range_residual(d, height, channel, 1)
    np.testing.assert_allclose(contrast[4:6], (contrast[:2]+contrast[2:4])/2)
    assert -.11 < contrast[4]-contrast[5] < -.04
    assert np.all(contrast[6:] == 0)
    other = model._low_range_residual(d, height, channel, 2)
    assert abs(other[4]-other[5]) < .025
    np.testing.assert_array_equal(model._low_range_residual(d, height+.4, channel, 1), 0.)
    np.testing.assert_allclose(model._low_range_residual(d, height+.15, channel, 1),
                               .5*contrast, atol=1e-12)


def test_flight_support_and_range_are_independent_of_other_firings():
    from rk_sim.airy_geometry import load_calibration
    model = BallResponse(5)
    for sid in (1, 2):
        ch = np.arange(96)
        el = np.deg2rad(load_calibration(f'lidar{sid}')['vertical_deg'])
        u = np.c_[np.cos(el), np.zeros_like(el), np.sin(el)]
        v = np.tile([3.25, 0., .16], (len(ch), 1))
        ground = np.zeros(len(ch), bool)
        all_p, all_r = model.predict(v, u, ch, sid, ground)
        subset = np.array([1, 3, 5, 8, 12, 13, 95])
        p, r = model.predict(v[subset], u[subset], ch[subset], sid, ground[subset])
        np.testing.assert_allclose(p, all_p[subset])
        np.testing.assert_allclose(r, all_r[subset])
        assert np.isfinite(all_r).all() and (all_p[2:5] > .3).all()


@pytest.mark.skipif(os.environ.get('RKSIM_GPU_TESTS') != '1', reason='Explicit GPU run required')
def test_training_generator_calibrates_by_default_and_keeps_shot_fixed(tmp_path, monkeypatch):
    import sys
    from rl import gen_shots
    from rl.data import chunks, chunk_response_id

    def generate(folder, *options, seed=31):
        monkeypatch.setattr(sys, 'argv', ['gen_shots.py', '--out', str(folder), '--n', '1',
                                         '--seed', str(seed), *options])
        gen_shots.main()
        return chunks(folder)[0]

    on = generate(tmp_path/'on')
    off = generate(tmp_path/'off', '--no-empirical-ball')
    assert chunk_response_id(on) == gen_shots.response_id(True)
    assert chunk_response_id(off) == 'raycast'
    with np.load(on) as a, np.load(off) as b:
        np.testing.assert_array_equal(a['traj'], b['traj'])
        np.testing.assert_array_equal(a['frames'][:, :5], b['frames'][:, :5])
        assert a['shots'] == b['shots']
        ball = a['ent'] == 6
        assert ball.any() and np.all(a['dist'][ball] % 5 == 0)
        np.testing.assert_array_equal(ball.sum((1, 2)), a['frames'][:, 7])
        assert np.any(ball != (b['ent'] == 6))
    with pytest.raises(ValueError, match='different geometry or ball response'):
        generate(tmp_path/'on', '--no-empirical-ball', seed=32)


def test_flight_noise_preserves_variance_and_stays_in_one_channel():
    from rk_sim.ball_response import _flight_noise
    # Filtering basis vectors exposes all weights, including truncated end rows.
    slots = np.repeat(96*np.arange(15), 2) + np.tile([1, 2], 15)
    def weights(d):
        return np.stack([_flight_noise(slots, e, np.full(len(slots), d))
                         for e in np.eye(len(slots))], axis=1)
    near, far = weights(2.), weights(7.)
    for w in (near, far):
        np.testing.assert_allclose(np.linalg.norm(w, axis=1), 1.)
        np.testing.assert_array_equal(w[::2, 1::2], 0.)
        np.testing.assert_array_equal(w[1::2, ::2], 0.)
    assert near[14] @ near[16] > far[14] @ far[16] > 0.
    np.testing.assert_allclose(_flight_noise(np.array([7]), np.array([.003]), np.array([2.])), .003)


def test_low_contrast_is_local_and_changes_depth_across_channels():
    from rk_sim.airy_geometry import load_calibration
    model = BallResponse(0)
    c = np.array([2, 6, 13, 2, 2, 2])
    d = np.array([3.25, 3.25, 3.25, 1.5, 5.5, 3.25])
    h = np.array([.16, .16, .16, .16, .16, .45])
    angle = np.radians(load_calibration('lidar1')['vertical_deg'])[c]
    y = d*np.sin(angle-np.arcsin(h/d))/RADIUS
    delta = model._row_contrast(d, h, c, y, 1)
    assert delta[0]-delta[1] > .02
    np.testing.assert_array_equal(delta[2:], 0.)


def test_elevated_stripe_profile_is_pointwise_and_changes_curvature():
    model = BallResponse(0)
    x = np.tile([-.7, 0., .7], 3)
    c = np.repeat([5, 23, 95], 3)
    v = np.tile([3., .1, 1.2], (len(x), 1))
    d = np.linalg.norm(v, axis=1)
    y = np.full_like(x, .3)
    for sid in (1, 2):
        all_r = model._stripe_residual(d, v, c, x, y, sid)
        assert np.max(abs(np.diff(all_r.reshape(-1, 3), n=2, axis=1))) > .001
        for k in [slice(0, 1), slice(1, None, 2)]:
            np.testing.assert_allclose(model._stripe_residual(d[k], v[k], c[k], x[k], y[k], sid), all_r[k])


def test_low_stripes_flatten_smoothly_only_beyond_three_metres():
    model = BallResponse(0)
    d = np.repeat([2., 3., 5., 7.], 3)
    v = np.c_[np.sqrt(d*d-.2**2), np.zeros_like(d), np.full_like(d, .2)]
    x = np.tile([-.8, 0., .8], 4)
    correction = model._stripe_residual(d, v, np.full(len(d), 2), x, np.zeros_like(x), 1)
    bow = np.diff(correction.reshape(-1, 3), n=2, axis=1).ravel()/2
    np.testing.assert_array_equal(bow[:2], 0.)
    assert -.02 < bow[3] < bow[2] < 0.
    np.testing.assert_allclose(bow[2], .5*bow[3])
