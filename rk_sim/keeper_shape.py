"""Shared pivot-local keeper silhouette, extruded along X for sensing and contact."""
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _cad():
    path = Path(__file__).resolve().parents[1] / 'config/keeper_shape.json'
    return json.loads(path.read_text())


def _cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def _profile(points):
    """Clean a simple contour and orient it counterclockwise as viewed from +X."""
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise ValueError('Expected finite Y,Z pairs for the keeper outline')
    # CAD polyline exports sometimes repeat a closing point or a segment endpoint.
    p = p[np.any(p != np.roll(p, 1, axis=0), axis=1)]
    if len(p) >= 3:
        edges = np.roll(p, -1, axis=0) - p
        p = p[np.abs(_cross(np.roll(edges, 1, axis=0), edges)) > 1e-12]
    area2 = _cross(p, np.roll(p, -1, axis=0)).sum()
    if len(p) < 3 or abs(area2) < 1e-12:
        raise ValueError('Degenerate keeper outline')
    return p if area2 > 0 else p[::-1]


def _triangulate(p):
    """Clip convex ears of a CCW outline. A fan would fill concave cutouts."""
    ring = list(range(len(p)))
    faces = []
    while len(ring) > 3:
        for k, j in enumerate(ring):
            i, l = ring[k-1], ring[(k+1) % len(ring)]
            a, b, c = p[i], p[j], p[l]
            if _cross(b-a, c-a) <= 1e-12:
                continue
            q = p[ring]
            inside = ((_cross(b-a, q-a) >= -1e-12) & (_cross(c-b, q-b) >= -1e-12)
                      & (_cross(a-c, q-c) >= -1e-12))
            inside[[k-1, k, (k+1) % len(ring)]] = False
            if not inside.any():
                faces.append((i, j, l))
                del ring[k]
                break
        else:
            raise ValueError('Cannot triangulate keeper outline. Check for intersecting edges.')
    faces.append(tuple(ring))
    return np.asarray(faces, dtype=np.int32)


class KeeperShape:
    """A filled front profile in local (width, height) coordinates about the shaft."""

    def __init__(self, params, *, outline=None):
        width, length = float(params['body_width']), float(params['body_length'])
        pivot = float(params['pivot_height'])
        # Standalone 2D scoring callers may omit the extrusion depth.
        self.half_depth = float(params.get('body_depth', .035)) / 2
        if not np.isfinite([width, length, pivot, self.half_depth]).all() or min(width, length, self.half_depth) <= 0:
            raise ValueError('Keeper dimensions must be positive and finite')
        self._drawing = {}
        if outline is None:
            if params.get('keeper_shape') == 'legacy':
                outline = [(-.5, 0.), (.5, 0.), (.5, 1.), (-.5, 1.)]
            else:
                self._drawing = _cad()
                outline = self._drawing['outline']
        p = _profile(outline)
        # The CAD Y origin is the shaft, not the centre of the asymmetric bounds.
        self._scale = np.array([width, length]) / np.ptp(p, axis=0)
        self._shift = np.array([0., pivot + p[:, 1].min() * self._scale[1]])
        self.outline = p * self._scale - self._shift
        self._edges = np.roll(self.outline, -1, axis=0) - self.outline
        self._inv_sq = 1. / np.einsum('ij,ij->i', self._edges, self._edges)
        self._lo = self.outline.min(axis=0)
        self._hi = self.outline.max(axis=0)

    def mesh(self, *, mounted=False):
        """Closed outward-wound triangular mesh in the body's pivot frame."""
        if 'triangles' in self._drawing:
            # The bare DWG has two bores. On the assembled panel the upper
            # one carries a bolt and the lower one is covered by the facing.
            yz = np.asarray(self._drawing['vertices'], dtype=float) * self._scale - self._shift
            cap = np.asarray(self._drawing['triangles'], dtype=np.int32)
            rings = [np.asarray(r, dtype=np.int32) for r in self._drawing['rings']]
            if mounted:
                # Fill each clockwise bore with a coplanar cap, omitting its
                # internal side wall. Keep the measured rim in the mesh.
                for r in rings[1:]:
                    fan = np.column_stack((np.full_like(r[2:], r[0]), r[2:], r[1:-1]))
                    cap = np.vstack((cap, fan))
                rings = rings[:1]
        else:
            yz = self.outline
            cap = _triangulate(yz)
            rings = [np.arange(len(yz), dtype=np.int32)]
        n = len(yz)
        v = np.empty((2*n, 3), dtype=np.float32)
        v[:n, 0], v[n:, 0] = -self.half_depth, self.half_depth
        v[:n, 1:] = v[n:, 1:] = yz
        i = np.concatenate(rings)
        j = np.concatenate([np.roll(r, -1) for r in rings])
        if (cap.min() < 0 or cap.max() >= n or i.min() < 0 or i.max() >= n
                or not np.isfinite(v).all()):
            raise ValueError('Invalid keeper mesh vertex or face index')
        sides = np.vstack((np.column_stack((i, j, n+j)), np.column_stack((i, n+j, n+i))))
        return v, np.vstack((cap[:, ::-1], cap+n, sides))

    def _nearest(self, y, z):
        """Signed distance and outward unit normal to the nearest boundary segment."""
        delta = [y, z] - self.outline
        edge = self._edges
        t = np.clip(np.einsum('ij,ij->i', delta, edge) * self._inv_sq, 0., 1.)
        diff = delta - t[:, None] * edge
        sq = np.einsum('ij,ij->i', diff, diff)
        i = int(sq.argmin())
        dist = math.sqrt(sq[i])
        if dist <= 1e-12:
            dy, dz = edge[i]
            return 0., np.array([dz, -dy]) * math.sqrt(self._inv_sq[i])
        # A half-open +Y ray counts each crossing vertex just once.
        above = self.outline[:, 1] > z
        crossing = above != np.roll(above, -1)
        right = (_cross(edge, delta) > 0) == (edge[:, 1] > 0)
        if np.count_nonzero(crossing & right) % 2:
            dist = -dist
        return dist, diff[i] / dist

    def distance(self, y, z):
        """Distance to the filled front silhouette, zero at every interior point."""
        return max(0., self._nearest(y, z)[0])

    def contact(self, center, radius):
        """Return local outward normal and penetration depth for a sphere, or None."""
        x, y, z = center
        dx = abs(x) - self.half_depth
        if (dx >= radius or y < self._lo[0]-radius or y > self._hi[0]+radius
                or z < self._lo[1]-radius or z > self._hi[1]+radius):
            return None
        side, normal = self._nearest(y, z)
        sign = 1. if x >= 0 else -1.
        if dx > 0 and side > 0:
            # Outside both the slab and profile, closest point is on the rim.
            dist = math.hypot(dx, side)
            n = np.array([sign*dx, side*normal[0], side*normal[1]]) / dist
        elif dx >= side:
            dist, n = dx, np.array([sign, 0., 0.])
        else:
            dist, n = side, np.array([0., *normal])
        return (n, radius-dist) if dist < radius else None
