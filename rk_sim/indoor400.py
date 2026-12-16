"""Indoor football for the 21 cm RoboKeeper build. All quantities are SI."""

import math
from .ball import BallParams

MASS_KG = 0.400
RADIUS_M = 0.105
CIRCUMFERENCE_M = 0.68  # independent measurement, not a second geometry
TEMPERATURE_C = 20.0
RELATIVE_HUMIDITY = 0.50
PRESSURE_PA = 101325.0
GAUGE_PSI = 6.0  # measured gauge pressure, metadata for this ball and floor
GAUGE_BAR = GAUGE_PSI * 0.06894757293
# Effective normal restitution from 1 m and 2 m drops, 2026-12-16.
# Mean first-cycle estimates 0.805 and 0.782. Instantaneous contact model.
RESTITUTION = 0.79
CD = 0.25


def air_density():
    # Approximation for moist air using saturation pressure at 20 deg C.
    vapor_pa = RELATIVE_HUMIDITY * 2338.8
    kelvin = TEMPERATURE_C + 273.15
    return ((PRESSURE_PA - vapor_pa) / 287.05 + vapor_pa / 461.5) / kelvin


def indoor_params(floor_z=0.0, radius=RADIUS_M):
    """Use the effective indoor coefficients with the active scene geometry."""
    params = BallParams(
        radius=radius,
        mass=MASS_KG,
        rho=air_density(),
        cd=CD,
        restitution=RESTITUTION,
        ground_friction=0.997,
        magnus_slope=0.75,
        magnus_max=0.7,
        floor_z=floor_z,
    )
    params.floor_impact = bounce
    params.single_bounce = True
    return params


# Trial parameters for a flat, dry indoor floor. Not measured material constants.
SLIDING_MU = 0.40
MAX_TANGENTIAL_FRACTION = 0.10


def bounce(velocity, spin, params):
    """Impulse per unit mass at a sphere-plane contact, I=2/3 m r^2."""
    r = params.radius
    sx = velocity[0] - r * spin[1]
    sy = velocity[1] + r * spin[0]
    slip = math.hypot(sx, sy)
    normal = (1 + params.restitution) * abs(velocity[2])
    velocity[2] *= -params.restitution
    if slip < 1.0e-12:
        return
    # Limit by Coulomb impulse, no reversal of slip, and an empirical speed cap.
    impulse = min(SLIDING_MU * normal, 0.4 * slip, MAX_TANGENTIAL_FRACTION * math.hypot(*velocity[:2]))
    dx, dy = sx * impulse / slip, sy * impulse / slip
    velocity[0] -= dx
    velocity[1] -= dy
    spin[0] -= 1.5 * dy / r
    spin[1] += 1.5 * dx / r
