"""Synthetic Meadow Sculpt .glb files for the interchange tests (no bpy).

Builds what Meadow Sculpt writes (one node + mesh per piece, POSITION / NORMAL / indices,
glTF Y-up metres): a static collider, a cloth banner with a baked morph-target animation and
pin weights, and a hair piece with fur guides (rest points, root faces / barycentrics, baked
points), plus the ``MEADOW_tessera_physics`` root extension.

    python3 tests/meadow_samples.py out.glb        # write the sample
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'arc_flow'))
from core import meadow_gltf as MG  # noqa: E402

FPS = 30
F0, F1 = 1, 12


def grid(nx, ny, w, h, y0):
    """A vertical banner in the XY plane (glTF Y up), top edge at y0."""
    xs = np.linspace(-w / 2, w / 2, nx)
    ys = np.linspace(y0, y0 - h, ny)
    P = np.array([(x, y, 0.0) for y in ys for x in xs])
    T = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            T += [(a, a + nx, a + 1), (a + 1, a + nx, a + nx + 1)]
    return P, np.array(T, np.int64)


def ico(r, center):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
                  (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)
    V = V / np.linalg.norm(V, axis=1, keepdims=True) * r + center
    F = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
                  (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
                  (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)], np.int64)
    return V, F


def normals(P, T):
    N = np.zeros_like(P)
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    for k in range(3):
        np.add.at(N, T[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def build(path=None, frame_step=1):
    doc = {"asset": {"version": "2.0", "generator": "Meadow Sculpt (test sample)"}, "scenes": [{"nodes": []}],
           "scene": 0, "nodes": [], "meshes": []}
    bb = MG.BinBuilder(doc, b"")

    def piece(name, P, T, translation=(0, 0, 0)):
        pa = bb.accessor(P.astype(np.float32), "VEC3", minmax=True, target=34962)
        na = bb.accessor(normals(P, T).astype(np.float32), "VEC3", target=34962)
        ia = bb.accessor(T.reshape(-1).astype(np.uint32), "SCALAR", target=34963)
        doc["meshes"].append({"name": name, "primitives": [{"attributes": {"POSITION": pa, "NORMAL": na}, "indices": ia, "mode": 4}]})
        doc["nodes"].append({"name": name, "mesh": len(doc["meshes"]) - 1, "translation": list(translation)})
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]) - 1)
        return len(doc["nodes"]) - 1

    # collider: a ball under the banner
    cv, ct = ico(0.25, np.zeros(3))
    n_col = piece("Ball", cv, ct, translation=(0.0, 0.3, 0.4))
    # cloth: banner hanging from its top edge, swinging in +Z over the bake
    nx, ny = 6, 5
    P, T = grid(nx, ny, 1.0, 0.8, 1.6)
    n_cloth = piece("Banner", P, T, translation=(0.0, 0.0, 0.0))
    pins = np.zeros(len(P), np.float32)
    pins[:nx] = 1.0
    frames = list(range(F0, F1 + 1, frame_step))
    drop = (1.6 - P[:, 1]) / 0.8                      # 0 at the top, 1 at the hem
    D = np.stack([np.stack([np.zeros(len(P)), np.zeros(len(P)), 0.25 * np.sin(0.4 * (f - F0)) * drop], 1)
                  for f in frames]).astype(np.float32)
    MG.add_morph_bake(doc, bb, doc["nodes"][n_cloth]["mesh"], [D], frames, FPS, F0, node_index=n_cloth)
    pin_acc = bb.accessor(pins, "SCALAR")
    # hair: a head with fur guides on a few triangles
    hv, ht = ico(0.12, np.zeros(3))
    n_hair = piece("Head", hv, ht, translation=(0.6, 1.4, 0.0))
    faces = np.array([0, 1, 2, 5, 9], np.uint32)
    bary = np.array([(0.3, 0.3), (0.2, 0.5), (0.33, 0.33), (0.1, 0.1), (0.6, 0.2)], np.float32)
    roots = MG.bary_points(hv, ht, faces, bary)
    Np, PP = len(faces), 4
    nrm = roots / np.linalg.norm(roots, axis=1, keepdims=True)
    rest = np.concatenate([roots[:, None, :] + nrm[:, None, :] * (0.03 * np.arange(PP))[None, :, None]], 0).reshape(-1, 3)
    baked = np.stack([rest + np.array([0.0, 0.0, 0.01 * k]) * (np.tile(np.arange(PP), Np)[:, None] / (PP - 1))
                      for k in range(len(frames))]).astype(np.float32)
    ext = {
        "version": 1, "generator": "Meadow Sculpt (test sample)", "fps": FPS, "frame_start": F0, "frame_end": F1,
        "frame_step": frame_step,
        "environment": {"gravity": [0, -9.81, 0], "gravity_on": True, "air_drag": 0.05,
                        "wind": {"direction": [0, 0, 1], "speed": 3.5, "gust": 0.4, "gust_rate": 0.5, "turbulence": 0.3,
                                 "swirl_size": 0.5, "seed": 7, "zone": None},
                        "floor": {"on": True, "height": -0.2}, "quality": "balanced", "substeps": 3},
        "pieces": [
            {"node": n_col, "role": "collider"},
            {"node": n_cloth, "role": "cloth",
             "cloth": {"preset": "denim", "stretch": 8.0e4, "bend": 180.0, "thickness": 0.004, "friction": 0.35,
                       "self_collision": True, "pins": {"mask": True, "above_height": None, "face_group": None},
                       "pin_weights": pin_acc, "baked_morph_targets": True}},
            {"node": n_hair, "role": "hair",
             "hair": {"stiffness": 0.5, "damping": 0.1, "wind_response": 1.5, "collisions": True,
                      "guides": {"count": Np, "points_per_guide": PP,
                                 "rest_points": bb.accessor(rest.astype(np.float32), "VEC3"),
                                 "root_face": bb.accessor(faces, "SCALAR"),
                                 "root_bary": bb.accessor(bary, "VEC2"),
                                 "baked_points": bb.accessor(baked.reshape(-1, 3), "VEC3")}}},
        ],
    }
    MG.set_extension(doc, ext)
    doc, binc = bb.finish()
    data = MG.write_glb(doc, binc)
    if path:
        with open(path, 'wb') as fh:
            fh.write(data)
    return data, dict(rest=rest, baked=baked, frames=frames, cloth_deltas=D, pins=pins, roots=roots,
                      nodes=dict(collider=n_col, cloth=n_cloth, hair=n_hair))


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out", "meadow_sample.glb"))
