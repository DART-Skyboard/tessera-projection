"""Meadow Sculpt <-> Tessera Projection interchange: the ``MEADOW_tessera_physics`` glTF extension.

Pure Python + NumPy (no bpy), so the container handling, the extension schema and the
coordinate / unit / preset mapping can be unit tested without Blender.

A Meadow Sculpt ``.glb`` is a standard glTF 2.0 binary: one node + mesh per piece, cloth bakes
as morph targets stepped by a STEP animation (Blender's stock importer turns them into shape
keys + an action), and the physics settings in a root extension declared in ``extensionsUsed``
(never ``extensionsRequired``), so the file still opens anywhere without the add-on.

The format contract lives in the Meadow Sculpt repository (``docs/formats/meadow-tessera-gltf.md``);
this module follows it.  Conventions used here:

* every array in the extension is a glTF accessor index into the same buffer (buffer 0, the GLB
  BIN chunk); extension accessors are plain (no meshopt / Draco / sparse) little-endian data;
* ``rest_points`` / ``baked_points`` are in the piece node's local space (the space of the
  mesh's POSITION accessor), glTF Y-up;
* ``root_face`` indexes the triangles of the piece's mesh, primitives taken in order
  (primitive k's triangles follow primitive k-1's); ``root_bary`` holds (b1, b2), the weights of
  the triangle's 2nd and 3rd corners, b0 = 1 - b1 - b2;
* ``pin_weights`` has one weight per vertex of the mesh, primitives' vertices taken in order.
"""
from __future__ import annotations

import base64
import copy
import json
import math
import os
import struct

import numpy as np

EXT = "MEADOW_tessera_physics"
EXT_VERSION = 1

GLB_MAGIC = 0x46546C67      # b'glTF'
CHUNK_JSON = 0x4E4F534A     # b'JSON'
CHUNK_BIN = 0x004E4942      # b'BIN\0'

COMPONENT_DTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
DTYPE_COMPONENT = {np.dtype(np.int8): 5120, np.dtype(np.uint8): 5121, np.dtype(np.int16): 5122,
                   np.dtype(np.uint16): 5123, np.dtype(np.uint32): 5125, np.dtype(np.float32): 5126}
TYPE_SIZE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
SIZE_TYPE = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}

ROLES = ("none", "collider", "cloth", "hair")
# Meadow fabric preset names <-> Tessera cloth preset keys (same SI values on both sides).
CLOTH_PRESETS = {"silk": 'SILK', "cotton": 'COTTON', "denim": 'DENIM', "leather": 'LEATHER', "cape": 'CAPE'}
CLOTH_PRESETS_BACK = {v: k for k, v in CLOTH_PRESETS.items()}
QUALITY = {"fast": 'REALTIME', "balanced": 'BALANCED', "high": 'QUALITY'}
QUALITY_BACK = {v: k for k, v in QUALITY.items()}
FRAME_RATES = (24, 30, 60)

# Same numbers as arc_flow.core.cloth_solver.PRESETS (and Meadow's meadow-sim Fabric presets).
CLOTH_FIELDS = ("stretch", "bend", "shear", "density", "damping", "drag", "lift", "thickness", "friction")
PRESET_VALUES = {
    'SILK': dict(stretch=2.4e4, shear=9.0e3, bend=12.0, density=0.08, damping=0.12, drag=1.35, lift=0.55,
                 thickness=0.0015, friction=0.15),
    'COTTON': dict(stretch=4.0e4, shear=1.6e4, bend=40.0, density=0.18, damping=0.18, drag=1.05, lift=0.35,
                   thickness=0.0025, friction=0.25),
    'DENIM': dict(stretch=8.0e4, shear=3.5e4, bend=180.0, density=0.42, damping=0.24, drag=0.90, lift=0.22,
                  thickness=0.0040, friction=0.35),
    'LEATHER': dict(stretch=1.4e5, shear=7.0e4, bend=520.0, density=0.70, damping=0.30, drag=0.75, lift=0.12,
                    thickness=0.0050, friction=0.45),
    'CAPE': dict(stretch=3.2e4, shear=1.1e4, bend=16.0, density=0.22, damping=0.14, drag=1.50, lift=0.60,
                 thickness=0.0030, friction=0.20),
}
# Tessera hair settings Meadow writes under hair.solver (names follow Tessera's).
HAIR_SOLVER_FIELDS = ("damping", "rest_shape", "rest_shape_root", "rest_shape_tip", "bend_compliance",
                      "collision_radius", "wind_drag", "substeps")

# Bakes bigger than this are thinned to every Nth frame on export (contract: ~256 MB).
MAX_BAKE_BYTES = 256 * 1024 * 1024


class GLBError(ValueError):
    pass


# ============================================================================ container

def read_glb(data, decode_meshopt=True):
    """(document dict, BIN chunk bytes) from GLB bytes (or a path).  Also accepts a ``.gltf``
    JSON whose first buffer is an embedded base64 data URI.  With ``decode_meshopt`` (default)
    ``EXT_meshopt_compression`` buffer views are decoded into plain data (see ``meshopt.py``)."""
    doc, binc = _read_container(data)
    if decode_meshopt:
        from . import meshopt
        try:
            doc, binc = meshopt.decompress(doc, binc)
        except meshopt.MeshoptError as ex:
            raise GLBError("EXT_meshopt_compression data could not be decoded: %s" % ex)
    return doc, binc


def _read_container(data):
    if isinstance(data, (str, os.PathLike)):
        with open(data, 'rb') as fh:
            data = fh.read()
    data = bytes(data)
    if len(data) >= 12 and struct.unpack_from('<I', data, 0)[0] == GLB_MAGIC:
        magic, version, length = struct.unpack_from('<III', data, 0)
        if version != 2:
            raise GLBError("unsupported GLB version %d" % version)
        if length > len(data):
            raise GLBError("truncated GLB (%d of %d bytes)" % (len(data), length))
        off = 12
        doc, binc = None, b""
        while off + 8 <= length:
            clen, ctype = struct.unpack_from('<II', data, off)
            off += 8
            chunk = data[off:off + clen]
            if len(chunk) != clen:
                raise GLBError("truncated GLB chunk")
            if ctype == CHUNK_JSON and doc is None:
                doc = json.loads(chunk.decode('utf-8').rstrip(' \t\r\n\0'))
            elif ctype == CHUNK_BIN and not binc:
                binc = chunk
            off += clen
        if doc is None:
            raise GLBError("GLB has no JSON chunk")
        return doc, binc
    # text glTF with an embedded buffer
    try:
        doc = json.loads(data.decode('utf-8'))
    except Exception as ex:
        raise GLBError("not a glTF / GLB file: %s" % ex)
    binc = b""
    bufs = doc.get("buffers") or []
    if bufs and str(bufs[0].get("uri", "")).startswith("data:"):
        binc = base64.b64decode(bufs[0]["uri"].split(",", 1)[1])
    return doc, binc


def write_glb(doc, binc):
    """GLB bytes: JSON chunk padded with spaces, BIN chunk padded with zeros, both to 4 bytes."""
    doc = dict(doc)
    binc = bytes(binc or b"")
    if binc:
        bufs = list(doc.get("buffers") or [{}])
        b0 = dict(bufs[0])
        b0.pop("uri", None)
        b0["byteLength"] = len(binc)
        bufs[0] = b0
        doc["buffers"] = bufs
    js = json.dumps(doc, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    js += b' ' * ((-len(js)) % 4)
    out = bytearray()
    out += struct.pack('<III', GLB_MAGIC, 2, 0)
    out += struct.pack('<II', len(js), CHUNK_JSON) + js
    if binc:
        pb = binc + b'\0' * ((-len(binc)) % 4)
        out += struct.pack('<II', len(pb), CHUNK_BIN) + pb
    struct.pack_into('<I', out, 8, len(out))
    return bytes(out)


# ============================================================================ accessors

def read_accessor(doc, binc, index):
    """An accessor as a float or integer NumPy array of shape (count,) or (count, n).
    Normalized integer data is returned as float (glTF rules); sparse accessors are applied."""
    if index is None:
        return None
    acc = doc["accessors"][int(index)]
    ncomp = TYPE_SIZE[acc["type"]]
    dt = np.dtype(COMPONENT_DTYPE[acc["componentType"]]).newbyteorder('<')
    count = int(acc["count"])
    if "bufferView" in acc:
        bv = doc["bufferViews"][acc["bufferView"]]
        if (bv.get("extensions") or {}).get("EXT_meshopt_compression") is not None:
            raise GLBError("accessor %d is EXT_meshopt_compression-compressed (bufferView %d); read the file "
                           "with read_glb(..., decode_meshopt=True)" % (index, acc["bufferView"]))
        if bv.get("buffer", 0) != 0:
            raise GLBError("accessor %d lives outside the GLB buffer (buffer %d)" % (index, bv.get("buffer", 0)))
        start = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        elem = dt.itemsize * ncomp
        stride = int(bv.get("byteStride", 0)) or elem
        need = start + stride * (count - 1) + elem if count else start
        if need > len(binc):
            raise GLBError("accessor %d reads past the end of the buffer" % index)
        if stride == elem:
            arr = np.frombuffer(binc, dtype=dt, count=count * ncomp, offset=start).reshape(count, ncomp)
        else:
            raw = np.frombuffer(binc, dtype=np.uint8, count=stride * (count - 1) + elem if count else 0, offset=start)
            arr = np.lib.stride_tricks.as_strided(raw, shape=(count, elem), strides=(stride, 1)) if count else raw.reshape(0, elem)
            arr = np.ascontiguousarray(arr).view(dt).reshape(count, ncomp)
        arr = arr.copy()
    else:
        arr = np.zeros((count, ncomp), dtype=dt)
    sp = acc.get("sparse")
    if sp:
        n = int(sp["count"])
        ii = sp["indices"]
        bvi = doc["bufferViews"][ii["bufferView"]]
        idt = np.dtype(COMPONENT_DTYPE[ii["componentType"]]).newbyteorder('<')
        idx = np.frombuffer(binc, dtype=idt, count=n, offset=int(bvi.get("byteOffset", 0)) + int(ii.get("byteOffset", 0)))
        vv = sp["values"]
        bvv = doc["bufferViews"][vv["bufferView"]]
        vals = np.frombuffer(binc, dtype=dt, count=n * ncomp,
                             offset=int(bvv.get("byteOffset", 0)) + int(vv.get("byteOffset", 0))).reshape(n, ncomp)
        arr[idx.astype(np.int64)] = vals
    if acc.get("normalized") and dt.kind in 'iu':
        info = np.iinfo(dt)
        arr = arr.astype(np.float64) / float(info.max)
        if dt.kind == 'i':
            arr = np.maximum(arr, -1.0)
    elif dt.kind == 'f':
        arr = arr.astype(np.float64)
    return arr[:, 0] if ncomp == 1 else arr


class BinBuilder:
    """Appends accessors to an existing GLB buffer (buffer 0) with glTF alignment rules."""

    def __init__(self, doc, binc):
        self.doc = doc
        self.bin = bytearray(binc or b"")
        doc.setdefault("buffers", [])
        if not doc["buffers"]:
            doc["buffers"].append({"byteLength": 0})
        doc.setdefault("bufferViews", [])
        doc.setdefault("accessors", [])

    def _align(self, n):
        self.bin += b'\0' * ((-len(self.bin)) % n)

    def accessor(self, array, gl_type=None, component=None, minmax=False, target=None):
        a = np.asarray(array)
        if component is not None:
            a = a.astype(COMPONENT_DTYPE[component])
        elif a.dtype.kind == 'f':
            a = a.astype(np.float32)
        elif a.dtype.kind in 'iu':
            a = a.astype(np.uint32)
        a = np.ascontiguousarray(a.astype(a.dtype.newbyteorder('<')))
        if a.ndim == 1:
            count, ncomp = a.shape[0], 1
        else:
            count, ncomp = a.shape[0], int(np.prod(a.shape[1:]))
        gl_type = gl_type or SIZE_TYPE[ncomp]
        if TYPE_SIZE[gl_type] != ncomp:
            raise GLBError("array of %d components is not %s" % (ncomp, gl_type))
        self._align(4)
        off = len(self.bin)
        raw = a.tobytes()
        self.bin += raw
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        self.doc["bufferViews"].append(bv)
        acc = {"bufferView": len(self.doc["bufferViews"]) - 1, "componentType": DTYPE_COMPONENT[np.dtype(a.dtype.newbyteorder('='))],
               "count": int(count), "type": gl_type}
        if minmax and count:
            flat = a.reshape(count, ncomp)
            acc["min"] = [float(x) for x in flat.min(axis=0)]
            acc["max"] = [float(x) for x in flat.max(axis=0)]
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def finish(self):
        self._align(4)
        self.doc["buffers"][0]["byteLength"] = len(self.bin)
        self.doc["buffers"][0].pop("uri", None)
        return self.doc, bytes(self.bin)


# ============================================================================ document helpers

def get_extension(doc):
    """The root ``MEADOW_tessera_physics`` dict, or None."""
    return ((doc.get("extensions") or {}).get(EXT)) if isinstance(doc, dict) else None


def set_extension(doc, ext):
    doc.setdefault("extensions", {})[EXT] = ext
    used = doc.setdefault("extensionsUsed", [])
    if EXT not in used:
        used.append(EXT)
    req = doc.get("extensionsRequired")
    if req and EXT in req:
        req.remove(EXT)
        if not req:
            doc.pop("extensionsRequired")
    return doc


def _quat_mat(q):
    x, y, z, w = [float(c) for c in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def node_local_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T   # column-major
    M = np.eye(4)
    R = _quat_mat(node.get("rotation", (0, 0, 0, 1)))
    S = np.diag(node.get("scale", (1, 1, 1)))
    M[:3, :3] = R @ S
    M[:3, 3] = node.get("translation", (0, 0, 0))
    return M


def node_world_matrices(doc):
    """{node index: 4x4 world matrix (glTF space)}."""
    nodes = doc.get("nodes") or []
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i
    out = {}

    def world(i):
        if i in out:
            return out[i]
        M = node_local_matrix(nodes[i])
        if i in parent:
            M = world(parent[i]) @ M
        out[i] = M
        return M

    for i in range(len(nodes)):
        world(i)
    return out


def mesh_geometry(doc, binc, mesh_index):
    """(positions (V,3), triangles (T,3)) of a glTF mesh, primitives concatenated in order
    (node-local space, glTF Y-up).  Only triangle-list primitives contribute triangles."""
    mesh = doc["meshes"][int(mesh_index)]
    Ps, Ts, off = [], [], 0
    for prim in mesh.get("primitives", []):
        P = read_accessor(doc, binc, prim["attributes"]["POSITION"])
        n = len(P)
        mode = prim.get("mode", 4)
        if "indices" in prim:
            idx = read_accessor(doc, binc, prim["indices"]).astype(np.int64)
        else:
            idx = np.arange(n, dtype=np.int64)
        if mode == 4:
            T = idx[: len(idx) // 3 * 3].reshape(-1, 3)
        elif mode == 5:   # strip
            T = np.array([(idx[i], idx[i + 1], idx[i + 2]) if i % 2 == 0 else (idx[i + 1], idx[i], idx[i + 2])
                          for i in range(len(idx) - 2)], dtype=np.int64).reshape(-1, 3)
        elif mode == 6:   # fan
            T = np.array([(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)], dtype=np.int64).reshape(-1, 3)
        else:
            T = np.zeros((0, 3), np.int64)
        Ps.append(P)
        Ts.append(T + off)
        off += n
    if not Ps:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.concatenate(Ps), np.concatenate(Ts)


# ============================================================================ coordinates

def yup_to_zup(v):
    """glTF (x, y, z) Y-up -> Blender (x, -z, y) Z-up, the conversion Blender's glTF importer uses."""
    a = np.asarray(v, dtype=np.float64)
    out = np.empty_like(a)
    out[..., 0] = a[..., 0]
    out[..., 1] = -a[..., 2]
    out[..., 2] = a[..., 1]
    return out


def zup_to_yup(v):
    """Blender (x, y, z) -> glTF (x, z, -y), the conversion Blender's glTF exporter uses (+Y up)."""
    a = np.asarray(v, dtype=np.float64)
    out = np.empty_like(a)
    out[..., 0] = a[..., 0]
    out[..., 1] = a[..., 2]
    out[..., 2] = -a[..., 1]
    return out


# ============================================================================ geometry helpers

def bary_points(positions, tris, faces, bary):
    """Points on triangles: faces (N,), bary (N,2) = weights of corners 1 and 2."""
    P = np.asarray(positions, dtype=np.float64)
    T = np.asarray(tris, dtype=np.int64)[np.asarray(faces, dtype=np.int64)]
    b = np.asarray(bary, dtype=np.float64).reshape(-1, 2)
    w0 = 1.0 - b[:, 0] - b[:, 1]
    return P[T[:, 0]] * w0[:, None] + P[T[:, 1]] * b[:, 0:1] + P[T[:, 2]] * b[:, 1:2]


def closest_on_triangles(points, positions, tris, chunk=64):
    """For each point the closest triangle and its (b1, b2) barycentric weights (exact
    point-triangle distance, brute force in chunks).  Returns (faces (N,) uint32, bary (N,2), dist (N,))."""
    Q = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    P = np.asarray(positions, dtype=np.float64)
    T = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    if len(T) == 0:
        raise GLBError("mesh has no triangles")
    A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    AB, AC = B - A, C - A
    faces = np.zeros(len(Q), np.uint32)
    bary = np.zeros((len(Q), 2))
    dist = np.zeros(len(Q))
    for s in range(0, len(Q), chunk):
        q = Q[s:s + chunk][:, None, :]                  # (n,1,3)
        v, w = _closest_bary(q, A[None], AB[None], AC[None])
        X = A[None] + AB[None] * v[..., None] + AC[None] * w[..., None]
        d2 = np.sum((X - q) ** 2, axis=2)
        j = np.argmin(d2, axis=1)
        r = np.arange(len(j))
        faces[s:s + len(j)] = j
        bary[s:s + len(j), 0] = v[r, j]
        bary[s:s + len(j), 1] = w[r, j]
        dist[s:s + len(j)] = np.sqrt(d2[r, j])
    return faces, bary, dist


def _closest_bary(p, a, ab, ac):
    """Vectorised Ericson closest-point-on-triangle; returns barycentric (v, w) of B and C."""
    ap = p - a
    d1 = np.sum(ab * ap, -1)
    d2 = np.sum(ac * ap, -1)
    bp = ap - ab
    d3 = np.sum(ab * bp, -1)
    d4 = np.sum(ac * bp, -1)
    cp = ap - ac
    d5 = np.sum(ab * cp, -1)
    d6 = np.sum(ac * cp, -1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    shape = np.broadcast(d1, d2).shape
    v = np.zeros(shape)
    w = np.zeros(shape)
    done = np.zeros(shape, bool)

    def put(mask, vv, ww):
        nonlocal done
        m = mask & ~done
        v[m] = np.broadcast_to(vv, shape)[m]
        w[m] = np.broadcast_to(ww, shape)[m]
        done |= m

    with np.errstate(divide='ignore', invalid='ignore'):
        put((d1 <= 0) & (d2 <= 0), 0.0, 0.0)                                         # A
        put((d3 >= 0) & (d4 <= d3), 1.0, 0.0)                                        # B
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), d1 / (d1 - d3), 0.0)                  # AB
        put((d6 >= 0) & (d5 <= d6), 0.0, 1.0)                                        # C
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), 0.0, d2 / (d2 - d6))                  # AC
        e = (d4 - d3) + (d5 - d6)
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), 1.0 - (d4 - d3) / e, (d4 - d3) / e)   # BC
        den = va + vb + vc
        put(np.ones(shape, bool), vb / den, vc / den)                                # inside
    v = np.nan_to_num(v)
    w = np.nan_to_num(w)
    return v, w


def pins_above(positions, up, fraction):
    """Weights 1 for vertices at or above ``lo + fraction * (hi - lo)`` along ``up`` (Meadow's rule)."""
    P = np.asarray(positions, dtype=np.float64)
    if not len(P):
        return np.zeros(0)
    u = np.asarray(up, dtype=np.float64)
    n = np.linalg.norm(u)
    u = u / n if n > 1e-12 else np.array((0.0, 1.0, 0.0))
    h = P @ u
    lo, hi = float(h.min()), float(h.max())
    cut = lo + min(max(float(fraction), 0.0), 1.0) * (hi - lo)
    return (h >= cut - 1e-9).astype(np.float64)


def frame_step_for(frames, values_per_frame, bytes_per_value=4, limit=MAX_BAKE_BYTES):
    """Every Nth frame so frames * values * bytes stays under ``limit`` (contract: ~256 MB)."""
    total = int(frames) * int(values_per_frame) * int(bytes_per_value)
    if total <= limit or frames <= 1:
        return 1
    return int(math.ceil(total / float(limit)))


def baked_frames(ext):
    """The scene frames that have a bake sample: frame_start, +step, ... <= frame_end."""
    a = int(ext.get("frame_start", 1))
    b = int(ext.get("frame_end", a))
    s = max(int(ext.get("frame_step", 1) or 1), 1)
    return list(range(a, b + 1, s))


def sample_index(frame, start, step, count):
    """Bake sample to show at ``frame`` (held before the first / after the last sample)."""
    if count <= 0:
        return None
    k = int(math.floor((float(frame) - float(start)) / max(int(step), 1) + 1e-6))
    return min(max(k, 0), count - 1)


# ============================================================================ extension schema

def _vec3(v, default):
    try:
        out = [float(x) for x in v][:3]
        if len(out) == 3 and all(math.isfinite(x) for x in out):
            return out
    except Exception:
        pass
    return list(default)


def _num(v, default, lo=None, hi=None):
    try:
        x = float(v)
        if not math.isfinite(x):
            return default
    except Exception:
        return default
    if lo is not None:
        x = max(lo, x)
    if hi is not None:
        x = min(hi, x)
    return x


def _acc(v):
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and int(v) >= 0 else None


def default_environment():
    return {"gravity": [0.0, -9.81, 0.0], "gravity_on": True, "air_drag": 0.05,
            "wind": {"on": True, "direction": [0.0, 0.0, 1.0], "speed": 0.0, "gust": 0.0, "gust_rate": 0.5,
                     "turbulence": 0.0, "swirl_size": 0.5, "seed": 1, "zone": None},
            "floor": {"on": False, "height": 0.0}, "quality": "balanced", "substeps": 2}


def normalize(ext):
    """A copy of the extension with every field present and in range (unknown keys kept).
    Raises GLBError for a missing or newer-than-supported extension."""
    if not isinstance(ext, dict):
        raise GLBError("no %s extension" % EXT)
    out = copy.deepcopy(ext)
    ver = int(_num(out.get("version", 1), 1))
    if ver > EXT_VERSION:
        raise GLBError("%s version %d is newer than this add-on supports (%d)" % (EXT, ver, EXT_VERSION))
    out["version"] = ver
    fps = int(_num(out.get("fps", 30), 30))
    out["fps"] = fps if fps > 0 else 30
    out["frame_start"] = int(_num(out.get("frame_start", 1), 1))
    out["frame_end"] = max(int(_num(out.get("frame_end", out["frame_start"]), out["frame_start"])), out["frame_start"])
    out["frame_step"] = max(int(_num(out.get("frame_step", 1), 1)), 1)
    d = default_environment()
    env = out.get("environment") or {}
    e = {**d, **{k: v for k, v in env.items() if k not in ("wind", "floor")}}
    e["gravity"] = _vec3(env.get("gravity"), d["gravity"])
    e["gravity_on"] = bool(env.get("gravity_on", True))
    e["air_drag"] = _num(env.get("air_drag"), d["air_drag"], 0.0)
    w = {**d["wind"], **(env.get("wind") or {})}
    w["direction"] = _vec3(w.get("direction"), d["wind"]["direction"])
    for k in ("speed", "gust", "gust_rate", "turbulence", "swirl_size"):
        w[k] = _num(w.get(k), d["wind"][k], 0.0)
    w["seed"] = int(_num(w.get("seed"), 1))
    w["on"] = bool(w.get("on", True))
    z = w.get("zone")
    if isinstance(z, dict):
        w["zone"] = {**z, "center": _vec3(z.get("center"), (0, 0, 0)), "radius": _num(z.get("radius"), 1.0, 1e-4),
                     "inner": _num(z.get("inner"), 0.5, 0.0, 1.0)}
    else:
        w["zone"] = None
    e["wind"] = w
    fl = {**d["floor"], **(env.get("floor") or {})}
    fl["on"] = bool(fl.get("on"))
    fl["height"] = _num(fl.get("height"), 0.0)
    e["floor"] = fl
    q = env.get("quality", "balanced")
    if isinstance(q, (int, float)) and not isinstance(q, bool):
        q = ("fast", "balanced", "high")[min(max(int(q), 0), 2)]
    e["quality"] = q if q in QUALITY else "balanced"
    e["substeps"] = int(_num(env.get("substeps"), 2, 1, 16))
    out["environment"] = e
    pieces = []
    for p in out.get("pieces") or []:
        if not isinstance(p, dict) or _acc(p.get("node")) is None:
            continue
        p = dict(p)
        p["node"] = int(p["node"])
        role = str(p.get("role", "collider")).lower()
        p["role"] = role if role in ROLES else "none"
        if p["role"] == "cloth":
            c = dict(p.get("cloth") or {})
            pr = str(c.get("preset", "cotton")).lower()
            c["preset"] = pr if pr in CLOTH_PRESETS or pr == "custom" else "cotton"
            for k in CLOTH_FIELDS:
                c[k] = _num(c.get(k), 0.0, 0.0)
            c["self_collision"] = bool(c.get("self_collision", False))
            pins = dict(c.get("pins") or {})
            pins["mask"] = bool(pins.get("mask", True))
            ah = pins.get("above_height")
            pins["above_height"] = None if ah is None else _num(ah, None, 0.0, 1.0)
            pins["face_group"] = None if pins.get("face_group") is None else int(_num(pins.get("face_group"), 0))
            c["pins"] = pins
            c["pin_weights"] = _acc(c.get("pin_weights"))
            c["baked_morph_targets"] = bool(c.get("baked_morph_targets", False))
            p["cloth"] = c
        elif p["role"] == "hair":
            h = dict(p.get("hair") or {})
            h["stiffness"] = _num(h.get("stiffness"), 0.35, 0.0, 1.0)
            h["damping"] = _num(h.get("damping"), 0.08, 0.0, 1.0)
            h["wind_response"] = _num(h.get("wind_response"), 1.0, 0.0, 4.0)
            h["collisions"] = bool(h.get("collisions", True))
            sv = h.get("solver")
            h["solver"] = {k: _num(v, None) for k, v in sv.items() if _num(v, None) is not None} if isinstance(sv, dict) else None
            g = dict(h.get("guides") or {})
            g["count"] = int(_num(g.get("count"), 0, 0))
            g["points_per_guide"] = int(_num(g.get("points_per_guide"), 0, 0))
            for k in ("rest_points", "root_face", "root_bary", "baked_points"):
                g[k] = _acc(g.get(k))
            h["guides"] = g
            p["hair"] = h
        pieces.append(p)
    out["pieces"] = pieces
    return out


# ============================================================================ Meadow <-> Tessera settings

def env_to_tessera(env):
    """Meadow environment (glTF Y-up) -> Tessera settings in Blender Z-up.  Pure dict."""
    g = np.array(env["gravity"], dtype=np.float64)
    if not env.get("gravity_on", True):
        g = np.zeros(3)
    w = env["wind"]
    d = np.array(w["direction"], dtype=np.float64)
    n = np.linalg.norm(d)
    d = d / n if n > 1e-12 else np.zeros(3)
    wind = d * float(w["speed"]) * (1.0 if w.get("on", True) else 0.0)
    floor = env["floor"]
    # Meadow's floor is a plane at `height` along up (+Y); Tessera's ground is z = height (+Z up)
    ground_z = float(floor["height"])
    return dict(
        gravity=[float(x) for x in yup_to_zup(g)],
        wind=[float(x) for x in yup_to_zup(wind)],
        gust_amplitude=float(w["gust"]) * float(w["speed"]) * (1.0 if w.get("on", True) else 0.0),   # m/s
        ground=bool(floor["on"]), ground_z=ground_z,
        quality=QUALITY.get(env.get("quality", "balanced"), 'BALANCED'),
        substeps=int(env.get("substeps", 2)),
    )


def env_from_tessera(gravity, wind, ground, ground_z, quality='BALANCED', substeps=2, extra=None):
    """Tessera settings (Blender Z-up) -> Meadow environment (glTF Y-up).  ``extra`` is the stored
    Meadow environment (if the scene came from Meadow) whose fields Tessera has no knob for."""
    base = normalize({"environment": (extra or {})})["environment"] if extra else default_environment()
    g = zup_to_yup(np.array(gravity, dtype=np.float64))
    w = zup_to_yup(np.array(wind, dtype=np.float64))
    gn = float(np.linalg.norm(g))
    wn = float(np.linalg.norm(w))
    env = copy.deepcopy(base)
    env["gravity_on"] = gn > 1e-9
    env["gravity"] = [float(x) for x in (g if gn > 1e-9 else np.array(base["gravity"]))]
    if wn > 1e-9:
        env["wind"]["direction"] = [float(x) for x in w / wn]
        env["wind"]["speed"] = wn
        env["wind"]["on"] = True
    else:   # no wind in Tessera: off (the stored direction / speed stay for Meadow's toggle)
        env["wind"]["on"] = False
        if not extra:
            env["wind"]["speed"] = 0.0
    env["floor"] = {"on": bool(ground), "height": float(ground_z)}
    env["quality"] = QUALITY_BACK.get(quality, "balanced")
    env["substeps"] = int(min(max(int(substeps), 1), 16))
    return env


def cloth_to_tessera(c):
    """Meadow cloth role -> Tessera garment fields (preset, follow_preset, values for every field)."""
    preset = CLOTH_PRESETS.get(c.get("preset"), None)
    key = preset or 'COTTON'
    ref = PRESET_VALUES[key]
    vals = {k: float(c.get(k) or 0.0) for k in CLOTH_FIELDS}
    overrides = {k: v for k, v in vals.items() if v > 0.0 and not math.isclose(v, ref[k], rel_tol=1e-4)}
    out = dict(preset=key, follow_preset=(preset is not None and not overrides),
               self_collision=bool(c.get("self_collision", False)))
    out["values"] = {k: (vals[k] if vals[k] > 0.0 else ref[k]) for k in CLOTH_FIELDS}
    return out


def cloth_from_tessera(preset, follow_preset, values, self_collision):
    """Tessera garment -> Meadow cloth fields.  ``values``: dict of CLOTH_FIELDS."""
    name = CLOTH_PRESETS_BACK.get(preset, "cotton")
    ref = PRESET_VALUES.get(preset, PRESET_VALUES['COTTON'])
    vals = dict(ref) if follow_preset else {k: float(values.get(k, ref[k])) for k in CLOTH_FIELDS}
    custom = any(not math.isclose(vals[k], ref[k], rel_tol=1e-4) for k in CLOTH_FIELDS)
    out = {"preset": "custom" if custom else name}
    out.update({k: vals[k] for k in CLOTH_FIELDS})
    out["self_collision"] = bool(self_collision)
    return out


# Hair: Meadow stiffness (0 free .. 1 stiff groom hold) -> Tessera 'Curl / style memory';
# Meadow damping (velocity lost per step) -> Tessera damping (velocity kept per substep);
# wind response scales Tessera's default wind drag (0.8).
HAIR_WIND_DRAG = 0.8


def hair_to_tessera(h):
    """Meadow hair role -> Tessera hair settings.  ``hair.solver`` values (Tessera's own names),
    when present, win over the values derived from the role."""
    out = dict(rest_shape=float(h["stiffness"]), damping=float(min(max(1.0 - h["damping"], 0.0), 1.0)),
               wind_drag=HAIR_WIND_DRAG * float(h["wind_response"]), collisions=bool(h["collisions"]))
    for k, v in (h.get("solver") or {}).items():
        if k in HAIR_SOLVER_FIELDS:
            out[k] = int(round(v)) if k == "substeps" else float(v)
    return out


def hair_from_tessera(rest_shape, damping, wind_drag, collisions, solver=None):
    out = {"stiffness": float(min(max(rest_shape, 0.0), 1.0)), "damping": float(min(max(1.0 - damping, 0.0), 1.0)),
           "wind_response": float(min(max(wind_drag / HAIR_WIND_DRAG, 0.0), 4.0)), "collisions": bool(collisions)}
    if solver:
        out["solver"] = {k: float(v) for k, v in solver.items()}
    return out


# ============================================================================ morph-target bake writer

def add_morph_bake(doc, bb, mesh_index, deltas_per_prim, frames, fps, frame_start, names=None, anim_name="Meadow physics",
                   node_index=None):
    """Add one morph target per baked frame to every primitive of a mesh and a STEP animation that
    shows target k at time (frame_k - frame_start) / fps.  ``deltas_per_prim``: list (one per
    primitive) of arrays (F, V_prim, 3) of POSITION deltas in node-local glTF space."""
    mesh = doc["meshes"][mesh_index]
    prims = mesh["primitives"]
    if len(deltas_per_prim) != len(prims):
        raise GLBError("need deltas for each of the %d primitives" % len(prims))
    F = len(frames)
    for prim, D in zip(prims, deltas_per_prim):
        D = np.asarray(D, dtype=np.float32)
        if D.shape[0] != F:
            raise GLBError("delta frames %d != %d" % (D.shape[0], F))
        targets = []
        for k in range(F):
            targets.append({"POSITION": bb.accessor(D[k], "VEC3", minmax=True)})
        prim["targets"] = targets
    mesh["weights"] = [0.0] * F
    mesh.setdefault("extras", {})["targetNames"] = list(names or ["Frame %d" % f for f in frames])
    if node_index is None:
        node_index = next(i for i, n in enumerate(doc.get("nodes", [])) if n.get("mesh") == mesh_index)
    times = np.array([(f - frame_start) / float(fps) for f in frames], dtype=np.float32)
    W = np.zeros((F, F), dtype=np.float32)
    W[np.arange(F), np.arange(F)] = 1.0
    t_acc = bb.accessor(times, "SCALAR", minmax=True)
    w_acc = bb.accessor(W.reshape(-1), "SCALAR")
    anims = doc.setdefault("animations", [])
    anim = next((a for a in anims if a.get("name") == anim_name), None)
    if anim is None:
        anim = {"name": anim_name, "channels": [], "samplers": []}
        anims.append(anim)
    anim["samplers"].append({"input": t_acc, "output": w_acc, "interpolation": "STEP"})
    anim["channels"].append({"sampler": len(anim["samplers"]) - 1, "target": {"node": int(node_index), "path": "weights"}})
    return anim


def read_morph_bake(doc, binc, mesh_index):
    """(F, V, 3) morph POSITION deltas of a mesh (primitives concatenated), or None."""
    mesh = doc["meshes"][mesh_index]
    per = []
    for prim in mesh.get("primitives", []):
        tg = prim.get("targets") or []
        if not tg:
            return None
        per.append(np.stack([read_accessor(doc, binc, t["POSITION"]) for t in tg]))
    return np.concatenate(per, axis=1) if per else None


# ============================================================================ strands

def resample_strands(positions, offsets, n):
    """Resample every strand of a packed groom to ``n`` points, evenly along its arc length.
    Strands that already have ``n`` points are returned unchanged.  Returns (N*n, 3)."""
    P = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    off = np.asarray(offsets, dtype=np.int64).ravel()
    n = int(n)
    out = np.empty(((len(off) - 1) * n, 3))
    for s, (a, b) in enumerate(zip(off[:-1], off[1:])):
        S = P[a:b]
        if len(S) == n:
            out[s * n:(s + 1) * n] = S
            continue
        if len(S) == 1:
            out[s * n:(s + 1) * n] = S[0]
            continue
        seg = np.linalg.norm(np.diff(S, axis=0), axis=1)
        t = np.concatenate([[0.0], np.cumsum(seg)])
        L = t[-1]
        if L <= 1e-12:
            out[s * n:(s + 1) * n] = S[0]
            continue
        q = np.linspace(0.0, L, n)
        out[s * n:(s + 1) * n] = np.stack([np.interp(q, t, S[:, k]) for k in range(3)], axis=1)
    return out


def uniform_offsets(count, per):
    return np.arange(0, int(count) * int(per) + 1, int(per), dtype=np.int64)
