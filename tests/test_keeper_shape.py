"""CAD sensing, collision and front-plane scoring without GPU dependencies."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from rk_sim.engine import Engine
from rk_sim.evaluate import Geometry
from rk_sim.keeper_shape import KeeperShape


PARAMS = dict(body_width=.56, body_length=2.290046, body_depth=.20,
              pivot_height=.26, floor_z=0., ball_radius=.69/(2*np.pi))


def _closed_volume(vertices, faces):
    assert faces.min() == 0 and faces.max() == len(vertices)-1
    tri = vertices.astype(float)[faces]
    edges = Counter((i, j) for face in faces for i, j in zip(face, np.roll(face, -1)))
    assert all(n == edges[j, i] == 1 for (i, j), n in edges.items())
    assert np.all(np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1) > 1e-10)
    return np.einsum('ij,ij->', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6


def _front_hit(vertices, faces, yz):
    tri = vertices[faces]
    cap = tri[np.all(tri[:, :, 0] > 0, axis=1), :, 1:]
    edges = np.roll(cap, -1, axis=1) - cap
    dy, dz = np.moveaxis(yz - cap, 2, 0)
    return np.any(np.all(edges[:, :, 0]*dz - edges[:, :, 1]*dy >= -1e-10, axis=1))


def test_cad_asymmetry_bores_and_scale():
    shape = KeeperShape(PARAMS)
    v, f = shape.mesh()
    np.testing.assert_allclose(v.min(axis=0), [-.1, -.243446, -.26], atol=2e-6)
    np.testing.assert_allclose(v.max(axis=0), [.1, .316554, 2.030046], atol=2e-6)
    assert _closed_volume(v, f) == pytest.approx(.182334, abs=1e-5)
    for z in (0., -.069):
        assert not _front_hit(v, f, [0., z])
        assert _front_hit(v, f, [.025, z])
        # Small bores admit a beam but are not football-sized openings.
        assert shape.contact([.15, 0., z], PARAMS['ball_radius']) is not None
    scaled = KeeperShape(dict(PARAMS, body_width=1.12, body_length=1.5, pivot_height=.42))
    other, _ = scaled.mesh()
    np.testing.assert_allclose(np.ptp(other, axis=0), [.2, 1.12, 1.5], atol=1e-6)
    assert other[:, 2].min() == pytest.approx(-.42)
    assert other[:, 1].max() == pytest.approx(2*v[:, 1].max())


def test_assembled_plate_faces_close_both_holes_for_lidar():
    shape = KeeperShape(dict(PARAMS, body_depth=.035))
    v, f = shape.mesh(mounted=True)
    assert _closed_volume(v, f) == pytest.approx((.9116701 + 16*.0175**2*np.sin(np.pi/8)) * .035, abs=1e-7)
    assert _front_hit(v, f, [0., 0.])
    assert _front_hit(v, f, [0., -.069])
    assert shape.contact([.0175 + .1, 0., .1], .11)[1] == pytest.approx(.01)


def test_reentrant_profile_preserves_cutout_for_mesh_and_contacts():
    # A U-shape with a one-metre-wide recess at the top, supplied clockwise.
    outlined = [(-1, 0), (-1, 2), (-.5, 2), (-.5, 1), (.5, 1),
                (.5, 2), (1, 2), (1, 0), (0, 0), (-1, 0)]
    shape = KeeperShape(dict(PARAMS, body_length=2., body_width=2., pivot_height=0), outline=outlined)
    v, f = shape.mesh()
    assert _closed_volume(v, f) == pytest.approx(.6)
    assert not _front_hit(v, f, [0., 1.5])
    assert shape.contact([0., 0., 1.5], .1) is None
    assert shape.distance(0., 1.5) == pytest.approx(.5)
    assert shape.distance(.8, 1.5) == 0.
    normal, push = shape.contact([0., .46, 1.5], .1)
    np.testing.assert_allclose(normal, [0., -1., 0.])
    assert push == pytest.approx(.06)


def test_prism_rim_and_embedded_sphere_use_nearest_face():
    shape = KeeperShape(dict(PARAMS, keeper_shape='legacy', body_width=1.))
    normal, push = shape.contact([.13, .54, .2], .1)
    np.testing.assert_allclose(normal, [.6, .8, 0.], atol=1e-10)
    assert push == pytest.approx(.05)
    normal, push = shape.contact([-.09, 0., .2], .1)
    np.testing.assert_allclose(normal, [-1., 0., 0.])
    assert push == pytest.approx(.11)
    assert shape.contact([.19, .59, .2], .1) is None


@pytest.mark.parametrize('angle', [0., 36., -70.])
def test_rotated_front_score_and_physics_use_same_asymmetric_outline(angle):
    p = dict(PARAMS, floor_z=-.21)
    geo = Geometry(p)
    e = Engine.__new__(Engine)
    e.scene = SimpleNamespace(p=p, pivot=np.array([-.3, 0., geo.pivot_z]),
                              keeper_shape=KeeperShape(p))
    e.keeper = SimpleNamespace(angle=angle)
    a = np.radians(-angle)
    rotation = np.array([[1., 0., 0.], [0., np.cos(a), -np.sin(a)], [0., np.sin(a), np.cos(a)]])
    for y, hit in ((.38, True), (-.38, False)):
        point = e.scene.pivot + rotation @ [0., y, 1.9-p['pivot_height']]
        blocked, gap = geo.blocked(point[1], point[2], angle)
        assert blocked == hit and (gap <= 0) == hit
        _, _, contact = e._collide_body(point, np.array([-20., 0., 0.]))
        assert contact == hit
    # A direct front hit keeps the physical restitution and tangential damping.
    front = e.scene.pivot + rotation @ [.15, .05, .8]
    corrected, velocity, contact = e._collide_body(front, np.array([-20., 2., 0.]))
    assert contact
    assert corrected[0] == pytest.approx(e.scene.pivot[0] + .1 + p['ball_radius'])
    np.testing.assert_allclose(velocity, [11., 1.5, 0.], atol=1e-10)
