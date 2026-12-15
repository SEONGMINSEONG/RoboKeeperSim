"""Optional empirical Airy response for the 69 cm ball. No observed points at runtime."""
from pathlib import Path
import numpy as np
from scipy.special import expit
from .airy_geometry import sdk_points
from .ball import DEFAULT_BALL_RADIUS as RADIUS

PARAMS = Path(__file__).resolve().parents[1] / 'config/airy_ball_response.npz'


def flight_threshold(distance):
    # Near/middle/far calibration on 22 whole scans, with smooth transitions.
    return np.interp(distance, [2.75, 3.25, 5.25, 5.75], [.4, .3, .3, .4])


def flight_design(v, u, sid):
    """Signed offsets from the ball in the local horizontal/vertical tangent plane."""
    d = np.linalg.norm(v, axis=1)
    axis = v / d[:, None]
    h = np.column_stack((-axis[:, 1], axis[:, 0], np.zeros(len(v))))
    h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    x = np.sum(u*h, axis=1) * d / RADIUS
    y = np.sum(u*np.cross(axis, h), axis=1) * d / RADIUS
    z = np.clip(np.log(d/3.), -1.3, 1.)
    low = np.clip((.6-v[:, 2])/.4, 0., 1.)
    sensor = np.full(len(d), sid - 1.5)
    return np.c_[np.ones(len(d)), x, y, x*x, y*y, x*y, z, z*x, z*y, z*x*x, z*y*y,
                 low, low*x, low*y, low*x*x, low*y*y, sensor, sensor*x, sensor*y,
                 sensor*z, sensor*low, sensor*low*x, sensor*low*y]


class BallResponse:
    def __init__(self, seed):
        with np.load(PARAMS, allow_pickle=False) as f:
            self.profiles = f['profiles']
            self.flight = f['flight']
            self.height = f['height']
            self.anchors = f['anchors']
            self.low_depth = f['low_depth']
            self.depth_knots = f['depth_knots']
        self.rng = {s: np.random.default_rng([seed, s, 0xA17]) for s in (1, 2)}

    def _low_range_residual(self, d, height, channel, sid):
        """Interpolate within-scan channel contrasts for low flying balls."""
        table = self.low_depth[sid-1]
        residual = np.zeros_like(d)
        # Fade out where low-channel support is sparse. Height is relative
        # to the optical origin, using the same local coordinates as flight_design.
        weight = np.clip((.45-height)/.2, 0., 1.) * np.clip(d-1.5, 0., 1.)
        use = (weight > 0) & (channel < table.shape[1])
        if use.any():
            pos = np.interp(d[use], self.depth_knots, np.arange(len(table)))
            left = np.minimum(pos.astype(int), len(table)-2)
            t = pos-left
            c = channel[use]
            residual[use] = weight[use]*((1.-t)*table[left, c]+t*table[left+1, c])
        return residual

    def predict(self, v, u, channel, sid, grounded):
        # Input in sensor coordinates, v from each optical origin to the centre.
        d = np.linalg.norm(v, axis=1)
        prob = np.zeros(len(v))
        mean = d.copy()
        flying = ~grounded
        if flying.any():
            X = flight_design(v[flying], u[flying], sid)
            logit, offset = self.flight @ X.T
            # Vertical support from archived channel counts. Keep the fitted
            # lateral profile and centroid, adjust only the vertical curvature.
            airborne, low_ball = [np.interp(d[flying], np.arange(1.5, 8.), h) for h in self.height[sid-1]]
            low, z, y = X[:, 11], X[:, 6], X[:, 2]
            radius = airborne + low*(low_ball-airborne)
            b = self.flight[0]
            linear = b[2]+b[8]*z+b[13]*low+(sid-1.5)*(b[18]+b[22]*low)
            quad = b[4]+b[10]*z+b[15]*low
            peak = b[0]+b[6]*z+b[11]*low+(sid-1.5)*(b[16]+b[19]*z+b[20]*low)-linear**2/(4*quad)
            level = flight_threshold(d[flying])
            target = (np.log(level/(1.-level))-peak)/radius**2
            logit += (target-quad)*(y+linear/(2*quad))**2
            prob[flying] = expit(logit)
            offset += self._low_range_residual(d[flying], v[flying, 2], channel[flying], sid)
            mean[flying] += np.clip(offset, -.21, .06)
        sel = grounded & (channel < 8)
        if sel.any():
            # Each fitted channel has a continuous angular interval and depth curve.
            # Interpolate probability and conditional means, not missing coefficients.
            c = channel[sel]
            a = v[sel, :2]
            b = u[sel, :2]
            x = (a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])/np.linalg.norm(b, axis=1)/RADIUS
            t = np.interp(d[sel], self.anchors, [0., 1.])
            mass, depth = np.zeros_like(x), np.zeros_like(x)
            for profiles, weight in zip(self.profiles, (1.-t, t)):
                mid, width, edge, peak, b0, b1, b2 = profiles[sid-1, c].T
                dx = x-mid
                w = weight*peak*expit((width-abs(dx))/np.maximum(edge, .001))
                mass += w
                depth += w*(b0 + b1*dx + b2*dx*dx)
            prob[sel] = mass
            mean[sel] += depth/np.maximum(mass, 1e-12)
        return prob, mean

    def apply(self, sensor, frame, centers, grounded):
        """Keep GPU returns outside the model and preserve nearer visible surfaces."""
        from .scene import BALL
        p, sid = sensor.p, sensor.sensor_id
        T = sensor.T_bs
        v = (centers-T[:3, 3]) @ T[:3, :3] - p.origins.reshape(-1, 3)
        u = p.dir.reshape(-1, 3)
        d2 = np.einsum('ij,ij->i', v, v)
        along = np.einsum('ij,ij->i', v, u)
        active = sensor.valid.ravel() & (along > 0) & (d2 <= 8.9**2)
        active &= (d2 >= np.where(grounded, 2.8**2, .65**2))
        idx = np.flatnonzero(active & (d2-along**2 < .29**2))
        entity = frame.entity.ravel()
        ranges = frame.distance.ravel()
        intensity = frame.intensity.ravel()
        points = frame.xyz.reshape(-1, 3)
        # A chunk can straddle a place/remove event. Use actual firing times.
        old = np.flatnonzero((active | ~np.isfinite(d2)) & (entity == BALL))
        entity[old] = 0
        points[old] = ranges[old] = intensity[old] = np.nan
        if not len(idx):
            return
        rng = self.rng[sid]
        prob, mean = self.predict(v[idx], u[idx], idx % 96, sid, grounded[idx])
        # A connected contour avoids isolated flight returns outside real stripes.
        proposed = prob >= flight_threshold(np.sqrt(d2[idx]))
        static = grounded[idx]
        proposed[static] = rng.random(static.sum()) < prob[static]
        if sensor.range_noise_sd:
            mean += rng.normal(0., sensor.range_noise_sd, len(idx))
        xyz, distance, valid = sdk_points(mean, p.azimuth_units.ravel()[idx], p.calibration, idx % 96)
        use = proposed & valid & (~np.isfinite(ranges[idx]) | (distance < ranges[idx]))
        i = idx[use]
        points[i], ranges[i], entity[i] = xyz[use], distance[use], BALL
        incident = np.arcsin(np.clip(np.sqrt(np.maximum(0., d2[i]-along[i]**2))/RADIUS, 0., 1.))
        intensity[i] = sensor.intensity_model(entity[i], incident, distance[use], rng)
