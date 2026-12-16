import numpy as np
import pytest
from rk_sim.ball import BallParams, Ball, solve_shot, simulate_shot
from rk_sim.indoor400 import indoor_params, bounce, GAUGE_BAR


def test_params_and_drop():
    p = indoor_params(0.0)
    assert p.mass == 0.4 and p.radius == 0.105 and 1.19 < p.rho < 1.21
    assert BallParams().mass == 0.43
    assert GAUGE_BAR == pytest.approx(0.4137, abs=0.0001)


@pytest.mark.parametrize("height,observed", [(1.0, [0.681, 0.532]), (2.0, [0.953, 0.750, 0.598])])
@pytest.mark.parametrize("step", [0.001, 0.0005])
def test_measured_rebound_intervals(height, observed, step):
    # Tape marks approximate the release center. Observations are impact onsets.
    p = indoor_params()
    b = Ball([0.0, 0.0, p.floor_z + height], [0.0, 0.0, 0.0], params=p)
    times = []
    while len(times) <= len(observed) and b.t < 4.0:
        b.step(step)
        assert b.pos[2] >= p.floor_z + p.radius
        if b.bounces > len(times):
            times.append(b.t)
    assert len(times) == len(observed) + 1
    assert np.diff(times) == pytest.approx(observed, abs=0.018)


def test_impulses():
    p = indoor_params(0.0)
    rng = np.random.default_rng(42)
    for _ in range(200):
        v = rng.uniform(-25.0, 25.0, 3)
        v[2] = -abs(v[2])
        w = rng.uniform(-100.0, 100.0, 3)

        def energy():
            return v @ v + (2.0 / 3.0) * p.radius**2 * (w @ w)

        e0 = energy()
        vz = v[2]
        bounce(v, w, p)
        assert energy() <= e0 + 1.0e-10
        assert v[2] == pytest.approx(-vz * p.restitution)


@pytest.mark.parametrize("indoor", [False, True])
def test_contact(indoor):
    p = indoor_params(0.0) if indoor else BallParams(floor_z=0.0)
    b = Ball([0.0, 0.0, p.radius], [-12.0, 0.0, -1.0], params=p)
    b.step(0.001)
    assert b.bounces == 1
    assert bool(b.spin[1] < 0) == indoor
    assert b.vel[2] > 0


def test_shot():
    p = indoor_params(0.0)
    x = [8.5, 0, p.radius]
    target = [0.0, 0.4, 0.9]
    plan = solve_shot(x, target, 15.0, params=p)
    assert plan["ok"]
    flight = simulate_shot(x, plan["vel"], params=p)
    assert np.linalg.norm(flight["cross"] - target) < 0.008


@pytest.mark.parametrize(
    "speed,height", [(10.0, 0.12), (12.0, 0.25), (15.0, 0.15), (22.0, 0.12), (25.0, 0.12)]
)
def test_one_bounce_is_one_upward_launch(speed, height):
    p = indoor_params()
    start = [8.5, 0.0, p.floor_z + p.radius]
    target = [0.0, 0.5, p.floor_z + height]
    plan = solve_shot(start, target, speed, params=p, mode="bounce")
    assert plan["ok"] and plan["vel"][2] > 0
    flight = simulate_shot(start, plan["vel"], params=p)
    assert flight["bounces"] == 1 and not flight["ball"].rolling
    assert np.linalg.norm(flight["cross"] - target) < 0.008


def test_unreachable_bounce_not_direct():
    p = indoor_params(0.0)
    plan = solve_shot([8.5, 0.0, p.radius], [0.0, 0.0, 1.6], 25.0, params=p, mode="bounce")
    assert not plan["ok"]
