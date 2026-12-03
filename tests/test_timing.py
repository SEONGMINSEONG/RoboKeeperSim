"""Offline source-based timing contracts; no ROS, GPU or physical devices."""
import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rk_sim.timing import AVAILABLE_PROFILES, TimingModel

spec = importlib.util.spec_from_file_location('fit_timing_profile', ROOT / 'tools/fit_timing_profile.py')
fit_tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit_tool)


def draw(model, sensor, n=1000):
    return [model.stamp_frame(sensor, i * model.period) for i in range(n)]


@pytest.mark.parametrize('profile', AVAILABLE_PROFILES)
def test_seed_and_sensor_interleaving_do_not_change_samples(profile):
    separated = TimingModel(profile=profile, seed=401)
    expected = {key: draw(separated, key, 100) for key in ('lidar1', 'lidar2')}
    interleaved = TimingModel(profile=profile, seed=401)
    actual = {key: [] for key in expected}
    for i in range(100):
        for key in ('lidar2', 'lidar1'):
            actual[key].append(interleaved.stamp_frame(key, i * interleaved.period))
    assert actual == expected
    assert draw(TimingModel(profile=profile, seed=402), 'lidar1', 100) != expected['lidar1']


def test_header_shift_uses_header_relative_delay_not_sweep_relative_delay():
    cfg = dict(period_s=.1, phase_s=.05,
               drop_head=dict(every_n_frames=1, blocks=41, blocks_jitter=[0, 0], header_shift_prob=1),
               publish_delay_s={'lidar1': dict(mean=.111, sd=0, min=.111, max=.111)})
    event = TimingModel(cfg=cfg).stamp_frame('lidar1', 10., block_dt=.0001111031)
    assert event['t_header'] == pytest.approx(10. + 41 * .0001111031)
    assert event['t_emit'] - event['t_header'] == pytest.approx(.111)
    assert event['t_emit'] > 10. + .111


def test_recent_samples_preserve_header_delay_pairing():
    cfg = dict(frame_samples_s={'lidar1': [[-.001, .120], [.001, .110]]},
               publish_delay_s={'lidar1': dict(mean=.115, sd=.005, min=.110, max=.120)})
    events = draw(TimingModel(cfg=cfg, seed=71), 'lidar1', 200)
    pairs = [(event['t_header'] - i * .1, event['publish_delay_s']) for i, event in enumerate(events)]
    assert all(any(np.allclose(pair, valid, rtol=0, atol=1e-12) for valid in cfg['frame_samples_s']['lidar1']) for pair in pairs)
    assert np.corrcoef(np.asarray(pairs).T)[0, 1] == pytest.approx(-1.)


def test_recent_profile_matches_measured_within_session_timing():
    model = TimingModel(profile='recent_20261201', seed=20261203)
    headers = {}
    for sensor in ('lidar1', 'lidar2'):
        samples = draw(model, sensor, 10000)
        hdr = np.array([e['t_header'] for e in samples])
        headers[sensor] = hdr
        periods = np.diff(hdr)
        delays = np.array([e['t_emit'] - e['t_header'] for e in samples])
        measured = model.c['publish_delay_s'][sensor]
        assert periods.mean() == pytest.approx(model.period, abs=1e-7)
        # Measured per-session period sd is 39.8-48.6us. Bootstrap residuals
        # remove trend and preserve its marginal scale, not serial ordering.
        assert 36e-6 < periods.std() < 50e-6
        assert delays.mean() == pytest.approx(measured['mean'], abs=8e-5)
        assert delays.std() == pytest.approx(measured['sd'], abs=8e-5)
        assert delays.min() >= measured['min'] - 1e-12
        assert delays.max() <= measured['max'] + 1e-12
        assert all(e['drop_head'] == e['drop_tail'] == 0 for e in samples)
    # Add phase as Engine does; do not subtract headers from different shots.
    delta = headers['lidar2'] + model.phase - headers['lidar1']
    assert delta.mean() == pytest.approx(model.phase, abs=5e-6)
    evidence = model.c['evidence']
    assert evidence['rows'] == 432
    assert evidence['raw_cloud_dropout']['status'] == 'unknown'
    assert evidence['ring_and_block_timing']['status'] == 'borrowed_historical_assumption'


def test_historical_profile_remains_distinct_and_default():
    default = TimingModel(seed=5)
    historical = TimingModel(profile='historical_20261110', seed=5)
    recent = TimingModel(profile='recent_20261201', seed=5)
    assert default.profile == historical.profile == 'historical_20261110'
    assert draw(default, 'lidar1') == draw(historical, 'lidar1')
    old_events = draw(TimingModel(profile='historical_20261110'), 'lidar1')
    assert sum(e['drop_head'] > 0 for e in old_events) == 100
    assert any(e['header_shift_blocks'] > 0 for e in old_events)
    assert recent.drop_every == 0
    assert historical.period == .1
    assert historical.phase == .05005


def test_disabled_removes_randomness_and_drops_but_preserves_mean_latency():
    model = TimingModel(profile='historical_20261110', enabled=False)
    event = model.stamp_frame('lidar1', .1)
    assert event['t_header'] == .1
    assert event['drop_head'] == event['drop_tail'] == 0
    assert event['publish_delay_s'] == .117
    assert np.all(model.ring_offsets == 0)


def test_profile_selection_errors_are_actionable():
    with pytest.raises(ValueError, match='Unknown timing profile'):
        TimingModel(profile='made-up')
    with pytest.raises(ValueError, match='cfg or profile'):
        TimingModel(cfg={}, profile='recent_20261201')


def test_profile_fit_excludes_session_gaps_and_is_reproducible():
    rows = []
    for session, start in [('a', 1000.), ('b', 9000.)]:
        for sensor, phase in [(1, 0.), (2, .05)]:
            for i in range(30):
                header = start + i * .1 + phase
                rows.append(dict(session=session, sensor=sensor, sensor_stamp=header,
                                 receipt_stamp=header + .116, publish_stamp=header + .118))
    profile = fit_tool.fit_profile(rows)
    assert profile == fit_tool.fit_profile(copy.deepcopy(rows))
    assert profile['period_s'] == pytest.approx(.1, abs=1e-12)
    assert profile['phase_s'] == pytest.approx(.05, abs=1e-11)
    assert profile['evidence']['pooled_within_session_period_s']['n'] == 116
    assert profile['evidence']['pooled_within_session_period_s']['max'] < .101
    assert profile['publish_delay_s']['lidar1']['mean'] == pytest.approx(.116, abs=1e-12)


def test_profile_fit_rejects_nonmonotonic_or_empty_evidence():
    with pytest.raises(ValueError, match='No frame-info'):
        fit_tool.fit_profile([])
    rows = [dict(session='a', sensor=1, sensor_stamp=t, receipt_stamp=t+.1, publish_stamp=t+.11) for t in (1., 1.1, 1.)]
    with pytest.raises(ValueError, match='strictly increasing'):
        fit_tool.fit_profile(rows)


def test_committed_recent_profile_is_reproduced_from_saved_measurements():
    path = ROOT/'tests/data/recent_frame_info.csv'
    saved = json.loads((ROOT/'config/airy_timing_recent_20261201.json').read_text())
    source = dict(filename=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  note='Export of saved shot bags; source sessions and per-session sample spans below.')
    with path.open(newline='') as handle:
        rebuilt = fit_tool.fit_profile(list(csv.DictReader(handle)), source=source)
    assert rebuilt == saved
