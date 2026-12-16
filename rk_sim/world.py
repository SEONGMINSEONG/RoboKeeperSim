"""Monotonic physics and read-only observations for overlapping sensor sweeps.

Rendering must never integrate physics backwards, or determine collision poses.
Physics advances on a fixed grid (and at explicit command/event times); a sensor
samples recorded states at its own acquisition time. This module has no GPU/ROS
dependency. Keeper response parameters and ball force laws are unchanged.
"""
from bisect import bisect_right
import heapq
import itertools
import math

import numpy as np

from .ball import Ball


class WorldTimeline:
    def __init__(self, keeper, ball_params, collider, retire=None, initial_ball=None, history_seconds=2.0):
        self.keeper = keeper
        self.ball_params = ball_params
        self.collider = collider
        self.retire = retire
        self.time = float(keeper.t)
        self.origin = self.time
        self.history_seconds = float(history_seconds)
        if not math.isfinite(self.history_seconds) or self.history_seconds <= 0:
            raise ValueError('History duration must be finite and positive')
        self._last_prune = self.time
        self.dt = float(keeper.dt)
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError('Physics timestep must be finite and positive')
        self._tick = 1
        self._times = [self.time]
        self._angles = [float(keeper.angle)]
        self._rates = [float(keeper.rate)]
        self._events = []
        self._serial = itertools.count()
        self._dispatching = False
        self.ball = None
        self._ball_times = [self.time]
        self._balls = [(None, None if initial_ball is None else np.asarray(initial_ball, float).copy())]

    def grid_end(self, t):
        """Next fixed physics boundary, independent of which sensor requests it."""
        t = self._validate_time(t)
        return self.origin + math.ceil((t - self.origin) / self.dt - 1e-10) * self.dt

    @staticmethod
    def _validate_time(t):
        t = float(t)
        if not math.isfinite(t):
            raise ValueError('Simulation time must be finite')
        return t

    def schedule(self, t, callback):
        t = self._validate_time(t)
        if t < self.time - 1e-10:
            raise ValueError('Cannot schedule an event in already simulated time')
        heapq.heappush(self._events, (t, next(self._serial), callback))

    def _dispatch(self):
        if self._dispatching:
            return
        self._dispatching = True
        try:
            while self._events and self._events[0][0] <= self.time + 1e-10:
                _, _, callback = heapq.heappop(self._events)
                callback()
        finally:
            self._dispatching = False

    def advance_to(self, t):
        t = self._validate_time(t)
        if t < self.time - 1e-10:
            raise ValueError('Physics cannot run backwards; use sample() for observations')
        self._dispatch()
        while self.time < t - 1e-12:
            tick = self.origin + self._tick * self.dt
            end = min(t, tick, self._events[0][0] if self._events else math.inf)
            if end <= self.time + 1e-12:
                self._dispatch()
                if tick <= self.time + 1e-12:
                    self._tick += 1
                continue
            # Collider sees the endpoint's physical keeper angle, never the last
            # transform written by a renderer's past-time observation.
            self.keeper.advance_to(end)
            if self.ball is not None:
                self.ball.advance_to(end, dt=self.dt)
            self.time = end
            self._times.append(end)
            self._angles.append(float(self.keeper.angle))
            self._rates.append(float(self.keeper.rate))
            if self.ball is not None and self.retire is not None:
                self.retire(self.ball, end)
            if tick <= end + 1e-12:
                self._tick += 1
            self._dispatch()
        if self.time - self._last_prune >= 1.0:
            self._prune()

    def _prune(self):
        """Keep the recent overlap window, not every ball from a long batch."""
        cutoff = self.time - self.history_seconds
        i = max(0, bisect_right(self._times, cutoff) - 1)
        self._times, self._angles, self._rates = self._times[i:], self._angles[i:], self._rates[i:]
        i = max(0, bisect_right(self._ball_times, cutoff) - 1)
        self._ball_times, self._balls = self._ball_times[i:], self._balls[i:]
        self._last_prune = self.time

    def _ball_event(self, ball, position):
        self.ball = ball
        self._ball_times.append(self.time)
        self._balls.append((ball, position))

    def place_ball(self, position):
        self._ball_event(None, np.asarray(position, float).copy())

    def launch_ball(self, position, velocity, spin=(0, 0, 0), knuckle=None):
        ball = Ball(position, velocity, spin, self.ball_params, t0=self.time, knuckle=knuckle)
        ball.collider = self.collider
        self._ball_event(ball, None)
        return ball

    def remove_ball(self):
        self._ball_event(None, None)

    def ball_samples(self, times):
        """Read the same piecewise-linear history as sample(), including mid-scan events."""
        times = np.asarray(times, float)
        if (times.ndim != 1 or not np.isfinite(times).all()
                or np.any(times < self._times[0]-1e-10) or np.any(times > self.time+1e-10)):
            raise ValueError('Ball sample outside simulated history')
        centers = np.full((len(times), 3), np.nan)
        grounded = np.zeros(len(times), bool)
        event = np.searchsorted(self._ball_times, times, side='right') - 1
        for i in np.unique(event):
            ball, position = self._balls[max(i, 0)]
            mask = event == i
            if ball is not None:
                h = np.asarray(ball.history)
                for axis in range(3):
                    centers[mask, axis] = np.interp(times[mask], h[:, 0], h[:, axis+1])
            elif position is not None:
                centers[mask] = position
                grounded[mask] = abs(position[2]-self.ball_params.floor_z-self.ball_params.radius) < 1e-6
        return centers, grounded

    def sample(self, t):
        """Read an acquired state, including retired balls, without any mutation."""
        t = self._validate_time(t)
        first = max(self.origin, self._times[0])
        if t < first - 1e-10 or t > self.time + 1e-10:
            raise ValueError(f'Observation time {t} outside simulated history [{first}, {self.time}]')
        i = max(0, bisect_right(self._times, t) - 1)
        j = min(i + 1, len(self._times) - 1)
        span = self._times[j] - self._times[i]
        alpha = (t - self._times[i]) / span if span > 0 else 0.0
        state = dict(t=t, keeper_angle_deg=self._angles[i] + alpha * (self._angles[j] - self._angles[i]),
                     keeper_rate_deg_s=self._rates[i] + alpha * (self._rates[j] - self._rates[i]))
        ball, position = self._balls[max(0, bisect_right(self._ball_times, t) - 1)]
        if ball is not None:
            position, velocity = ball.state_at(t)
            state.update(ball_center=position.tolist(), ball_vel=velocity.tolist())
        elif position is not None:
            state.update(ball_center=position.tolist(), ball_vel=[0.0, 0.0, 0.0])
        return state
