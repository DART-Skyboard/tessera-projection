"""Meadow Sculpt interchange: File > Import / Export > Meadow Sculpt (.glb).

A Meadow Sculpt ``.glb`` is a plain glTF 2.0 binary plus the ``MEADOW_tessera_physics`` root
extension (see ``core/meadow_gltf.py`` and the contract in the Meadow Sculpt repository,
``docs/formats/meadow-tessera-gltf.md``).

Import runs Blender's bundled glTF importer (io_scene_gltf2), then reads the extension straight
from the file and sets Tessera up: Environment gravity / wind / floor, cloth garments with their
preset, pins (vertex group ``ClothPins``) and the baked morph-target animation as shape keys,
colliders, and fur guides as Empty Hair Curves bound to their piece, with the baked strand
frames stored on the curves (``meadow_bake_#####`` point attributes, saved in the .blend) and
replayed on frame change.  ``Continue from This Frame`` hands the state at the current frame to
the Tessera cloth and hair solvers and simulates the rest of the range.

Export runs Blender's glTF exporter and post-processes the GLB: cloth bakes become morph targets
stepped by a STEP animation, and the extension is written from Tessera's settings.
"""
import json
import os
import tempfile
import time

import bpy
import numpy as np
from bpy.props import BoolProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper, ImportHelper

from .core import meadow_gltf as MG

BAKE_PREFIX = "meadow_bake_"
REST_ATTR = "meadow_rest"
ROOT_FACE_ATTR = "meadow_root_face"
ROOT_BARY_ATTR = "meadow_root_bary"
META_KEY = "meadow_bake"            # object ID property: {"start", "step", "count", "fps"}
NODE_KEY = "meadow_node"
ROLE_KEY = "meadow_role"
ENV_KEY = "meadow_tessera_env"      # scene ID property: the Meadow environment as JSON text
PIECE_KEY = "meadow_piece"          # object ID property: the file's piece row (no accessors) as JSON text
PIN_ATTR = "_MEADOW_PIN_WEIGHT"     # Meadow also writes pin weights as this primitive attribute
_ACCESSOR_FIELDS = ("pin_weights", "rest_points", "root_face", "root_bary", "baked_points", "node")


def _strip_accessors(d):
    """A piece row without accessor indices (they are only valid in the file they came from)."""
    if isinstance(d, dict):
        return {k: _strip_accessors(v) for k, v in d.items() if k not in _ACCESSOR_FIELDS}
    if isinstance(d, list):
        return [_strip_accessors(v) for v in d]
    return d


def _stored_piece(ob):
    try:
        return json.loads(ob.get(PIECE_KEY, "") or "{}")
    except Exception:
        return {}
VID_ATTR = "_MEADOW_VID"


# ============================================================================ small helpers

def _known_kw(op, kw):
    """Keep only the keywords this Blender's operator knows (option names move between versions)."""
    try:
        known = {p.identifier for p in op.get_rna_type().properties}
        return {k: v for k, v in kw.items() if k in known}
    except Exception:
        return kw


def _fcurves_for(idb):
    """F-curves animating an ID (layered actions in 5.x, legacy ``action.fcurves`` otherwise)."""
    ad = getattr(idb, 'animation_data', None)
    act = ad.action if ad is not None else None
    if act is None:
        return None, []
    try:
        from bpy_extras import anim_utils
        cb = anim_utils.action_get_channelbag_for_slot(act, ad.action_slot)
        return act, list(cb.fcurves) if cb is not None else []
    except Exception:
        return act, list(getattr(act, 'fcurves', []) or [])


def _remove_fcurve(idb, fc):
    ad = idb.animation_data
    try:
        from bpy_extras import anim_utils
        anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot).fcurves.remove(fc)
    except Exception:
        try:
            ad.action.fcurves.remove(fc)
        except Exception:
            pass


def _np_attr(owner, name, kind):
    a = owner.attributes.get(name)
    if a is None:
        return None
    n = len(a.data)
    if kind == 'FLOAT_VECTOR':
        v = np.empty(n * 3, np.float32)
        a.data.foreach_get('vector', v)
        return v.reshape(-1, 3)
    if kind == 'FLOAT2':
        v = np.empty(n * 2, np.float32)
        a.data.foreach_get('vector', v)
        return v.reshape(-1, 2)
    v = np.empty(n, np.float32 if kind == 'FLOAT' else np.int32)
    a.data.foreach_get('value', v)
    return v


def _set_attr(owner, name, kind, domain, values):
    a = owner.attributes.get(name)
    if a is not None and (a.data_type != kind or a.domain != domain):
        owner.attributes.remove(a)
        a = None
    if a is None:
        a = owner.attributes.new(name, kind, domain)
    arr = np.ascontiguousarray(values, dtype=np.int32 if kind == 'INT' else np.float32).ravel()
    a.data.foreach_set('vector' if kind in ('FLOAT_VECTOR', 'FLOAT2') else 'value', arr)
    return a


def _xform(M, P):
    M = np.asarray(M, dtype=np.float64)
    return np.asarray(P, dtype=np.float64) @ M[:3, :3].T + M[:3, 3]


def _mesh_local(obj):
    me = obj.data
    v = np.empty(len(me.vertices) * 3, np.float64)
    me.vertices.foreach_get('co', v)
    return v.reshape(-1, 3)


def _evaluated_local(obj, depsgraph):
    ev = obj.evaluated_get(depsgraph)
    me = ev.to_mesh()
    try:
        v = np.empty(len(me.vertices) * 3, np.float64)
        me.vertices.foreach_get('co', v)
        return v.reshape(-1, 3)
    finally:
        ev.to_mesh_clear()


def _vertex_map(obj, gltf_local_yup):
    """For each Blender vertex of ``obj`` the index of its glTF vertex.  Blender's importer keeps
    the glTF vertex order (primitives concatenated) when it does not merge vertices; otherwise the
    nearest glTF vertex is used."""
    V = _mesh_local(obj)
    G = MG.yup_to_zup(gltf_local_yup)
    if len(V) == len(G) and (len(V) == 0 or np.abs(V - G).max() < 1e-4):
        return np.arange(len(V))
    from mathutils.kdtree import KDTree
    kd = KDTree(len(G))
    for i, p in enumerate(G):
        kd.insert(p, i)
    kd.balance()
    return np.array([kd.find(v)[1] for v in V], dtype=np.int64)


def _frame_rate(scene):
    return scene.render.fps / max(scene.render.fps_base, 1e-6)


# ============================================================================ hair bake playback

def hair_bake_meta(ob):
    m = ob.get(META_KEY) if ob is not None else None
    if not m:
        return None
    try:
        return dict(start=int(m["start"]), step=int(m["step"]), count=int(m["count"]), fps=float(m.get("fps", 30)))
    except Exception:
        return None


def hair_bake_frames(ob):
    """(frames list, (F, P, 3) local positions) of a curves object's stored bake, or (None, None)."""
    meta = hair_bake_meta(ob)
    if meta is None or ob.type != 'CURVES':
        return None, None
    out, frames = [], []
    for k in range(meta["count"]):
        a = _np_attr(ob.data, "%s%05d" % (BAKE_PREFIX, k), 'FLOAT_VECTOR')
        if a is None:
            break
        out.append(a)
        frames.append(meta["start"] + k * meta["step"])
    if not out:
        return None, None
    return frames, np.stack(out)


def store_hair_bake(ob, frames_local, start, step, fps):
    """Store (F, P, 3) local positions as point attributes + meta (replaces an older bake)."""
    cu = ob.data
    for a in [a.name for a in cu.attributes if a.name.startswith(BAKE_PREFIX)]:
        cu.attributes.remove(cu.attributes[a])
    for k, P in enumerate(frames_local):
        _set_attr(cu, "%s%05d" % (BAKE_PREFIX, k), 'FLOAT_VECTOR', 'POINT', P)
    ob[META_KEY] = {"start": int(start), "step": int(max(step, 1)), "count": int(len(frames_local)), "fps": float(fps)}


def _hair_cache_owns(scene, ob):
    """Tessera's own hair runtime (live or a fresh bake in memory) drives this object."""
    try:
        from . import hair_ops as HO
        hp = scene.arc_flow_hair
        if hp.hair is not ob:
            return False
        return bool(HO.RT.live or HO.RT.updating or HO.RT.cache)
    except Exception:
        return False


def apply_hair_frame(scene, ob, frame=None):
    meta = hair_bake_meta(ob)
    if meta is None:
        return False
    frame = scene.frame_current if frame is None else frame
    k = MG.sample_index(frame, meta["start"], meta["step"], meta["count"])
    a = ob.data.attributes.get("%s%05d" % (BAKE_PREFIX, k)) if k is not None else None
    if a is None or len(a.data) != len(ob.data.points):
        return False
    v = np.empty(len(a.data) * 3, np.float32)
    a.data.foreach_get('vector', v)
    ob.data.points.foreach_set('position', v)
    ob.data.update_tag()
    ob.update_tag()
    return True


_PLAYING = [False]


@bpy.app.handlers.persistent
def _on_frame(scene, depsgraph=None):
    if _PLAYING[0]:
        return
    _PLAYING[0] = True
    try:
        for ob in scene.objects:
            if ob.type == 'CURVES' and META_KEY in ob and not _hair_cache_owns(scene, ob):
                apply_hair_frame(scene, ob)
    except Exception as ex:   # never break playback
        print("Meadow hair playback:", ex)
    finally:
        _PLAYING[0] = False


# ============================================================================ import

def _shift_bake_keys(key, offset, done):
    """Move a shape-key action imported from glTF (time 0 = frame 0) so sample 0 sits on frame_start."""
    act, fcs = _fcurves_for(key)
    if act is None:
        return 0
    tag = (act.name, getattr(getattr(key.animation_data, 'action_slot', None), 'handle', 0))
    if tag in done or not offset:
        done.add(tag)
        return len(fcs)
    done.add(tag)
    for fc in fcs:
        for kp in fc.keyframe_points:
            kp.co.x += offset
            kp.handle_left.x += offset
            kp.handle_right.x += offset
            kp.interpolation = 'CONSTANT'
        fc.update()
    return len(fcs)


def _make_hair(scene, piece, mesh_obj, doc, binc, ext, node_world_yup, first_hair, report):
    from . import hair_ops as HO
    h = piece["hair"]
    g = h["guides"]
    N, PP = int(g["count"]), int(g["points_per_guide"])
    if g["rest_points"] is None or N <= 0 or PP <= 0:
        report.append("%s: hair role without guides, skipped" % mesh_obj.name)
        return None
    rest = MG.read_accessor(doc, binc, g["rest_points"]).reshape(-1, 3)
    if len(rest) != N * PP:
        report.append("%s: rest_points has %d points, expected %d" % (mesh_obj.name, len(rest), N * PP))
        return None
    local = MG.yup_to_zup(rest)      # the mesh object's local space (Blender importer convention)
    off = MG.uniform_offsets(N, PP)
    name = "%s Hair" % mesh_obj.name
    ob = HO.make_curves_object(name, local, off, collection=mesh_obj.users_collection[0] if mesh_obj.users_collection else scene.collection,
                               radius=0.004)
    ob.parent = mesh_obj
    ob.matrix_parent_inverse.identity()
    ob.matrix_basis.identity()
    cu = ob.data
    try:
        cu.surface = mesh_obj
    except Exception:
        pass
    _set_attr(cu, REST_ATTR, 'FLOAT_VECTOR', 'POINT', local)
    if g["root_face"] is not None and g["root_bary"] is not None:
        faces = MG.read_accessor(doc, binc, g["root_face"]).astype(np.int64).ravel()
        bary = MG.read_accessor(doc, binc, g["root_bary"]).reshape(-1, 2)
        if len(faces) == N and len(bary) == N:
            _set_attr(cu, ROOT_FACE_ATTR, 'INT', 'CURVE', faces)
            _set_attr(cu, ROOT_BARY_ATTR, 'FLOAT2', 'CURVE', bary)
            # surface UVs (Blender's hair attachment) when the piece has texture coordinates
            mi = doc["nodes"][piece["node"]].get("mesh")
            prims = doc["meshes"][mi]["primitives"] if mi is not None else []
            if prims and all("TEXCOORD_0" in p["attributes"] for p in prims) and mesh_obj.data.uv_layers:
                uv = np.concatenate([MG.read_accessor(doc, binc, p["attributes"]["TEXCOORD_0"]) for p in prims])
                _P, T = MG.mesh_geometry(doc, binc, mi)
                on = faces < len(T)            # 4294967295: root on a face Meadow did not export
                if on.any():
                    ruv = np.zeros((len(faces), 2))
                    ruv[on] = MG.bary_points(np.c_[uv, np.zeros(len(uv))], T, faces[on], bary[on])[:, :2]
                    ruv[:, 1] = 1.0 - ruv[:, 1]
                    _set_attr(cu, "surface_uv_coordinate", 'FLOAT2', 'CURVE', ruv)
                    cu.surface_uv_map = mesh_obj.data.uv_layers.active.name
    if g["baked_points"] is not None:
        B = MG.read_accessor(doc, binc, g["baked_points"]).reshape(-1, 3)
        F = len(B) // (N * PP)
        if F * N * PP == len(B) and F > 0:
            frames = MG.yup_to_zup(B.reshape(F, N * PP, 3))
            store_hair_bake(ob, frames, ext["frame_start"], ext["frame_step"], ext["fps"])
        else:
            report.append("%s: baked_points size %d is not frames x %d" % (mesh_obj.name, len(B), N * PP))
    # Tessera hair settings
    t = MG.hair_to_tessera(h)
    ob.arc_flow_hair.role = 'HAIR'
    ob.arc_flow_hair.is_guide_only = True          # Meadow's strands are guides
    mesh_obj.arc_flow_hair.role = 'COLLIDER' if t["collisions"] else 'SURFACE'
    ob[ROLE_KEY] = "hair"
    hp = scene.arc_flow_hair
    if first_hair:
        hp.hair = ob
        hp.surface = mesh_obj
        hp.collider = mesh_obj if t["collisions"] else None
        for k in ("rest_shape", "damping", "wind_drag") + MG.HAIR_SOLVER_FIELDS:
            if k in t:
                setattr(hp, k, max(1, min(16, int(t[k]))) if k == "substeps" else float(t[k]))
        hp.self_collision = t["collisions"]
        hp.guide_ratio = 1.0
    try:
        from . import hair_gn
        hair_gn.apply_hair_gn(ob, radius=0.004)
    except Exception:
        pass
    return ob


def import_meadow(context, filepath, set_scene=True, setup_physics=True):
    """Import a Meadow Sculpt .glb.  Returns dict(objects, pieces, report, extension)."""
    scene = context.scene
    with open(filepath, 'rb') as fh:
        raw = fh.read()
    doc, binc = MG.read_glb(raw)
    ext_raw = MG.get_extension(doc)
    report = []
    ext = MG.normalize(ext_raw) if ext_raw is not None else None
    if ext is not None and ext.get("up", "+Y") != "+Y":
        report.append("file says up = %s; read as glTF +Y up" % ext.get("up"))
    if ext is not None and ext.get("units", "meter") not in ("meter", "metre", "m"):
        report.append("file says units = %s; read as metres" % ext.get("units"))
    if ext is not None and set_scene:
        scene.render.fps = int(round(ext["fps"]))
        scene.render.fps_base = 1.0
        scene.frame_start = ext["frame_start"]
        scene.frame_end = ext["frame_end"]
    # tag every node so the imported objects map back to node indices (node extras -> custom props)
    tagged = json.loads(json.dumps(doc))
    for i, n in enumerate(tagged.get("nodes") or []):
        ex = n.get("extras") if isinstance(n.get("extras"), dict) else {}
        n["extras"] = {**ex, NODE_KEY: i}
    before = set(bpy.data.objects)
    is_glb = raw[:4] == b'glTF'
    tmp = None
    try:
        if is_glb:
            fd, tmp = tempfile.mkstemp(suffix=".glb", prefix="meadow_")
            with os.fdopen(fd, 'wb') as fh:
                fh.write(MG.write_glb(tagged, binc))
            src = tmp
        else:
            src = filepath
        kw = _known_kw(bpy.ops.import_scene.gltf, dict(filepath=src, import_scene_extras=True, merge_vertices=False))
        res = bpy.ops.import_scene.gltf(**kw)
        if 'FINISHED' not in res:
            raise RuntimeError("Blender's glTF importer did not finish (%s)" % res)
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)
    new = [o for o in bpy.data.objects if o not in before]
    by_node = {}
    for o in new:
        if NODE_KEY in o:
            by_node[int(o[NODE_KEY])] = o
            del o[NODE_KEY]
    if not by_node:     # text .gltf: match by node name
        for i, n in enumerate(doc.get("nodes") or []):
            for o in new:
                if n.get("name") and (o.name == n["name"] or o.name.rsplit(".", 1)[0] == n["name"]):
                    by_node.setdefault(i, o)
    out = dict(objects=new, pieces={}, report=report, extension=ext, nodes=by_node)
    if ext is None:
        report.append("no %s extension: imported as plain glTF" % MG.EXT)
        return out
    if not setup_physics:
        return out
    from . import cloth_ops as CO
    from . import asset_colliders as AC
    from . import hair_ops as HO
    HO.stop_live(scene)
    # ---------------------------------------------------------------- environment
    env = ext["environment"]
    t = MG.env_to_tessera(env)
    scene[ENV_KEY] = json.dumps(env)
    e = scene.arc_flow.env
    e.use_scene_gravity = False
    e.gravity = t["gravity"]
    e.wind = t["wind"]
    e.ground = t["ground"]
    e.ground_auto = False
    e.ground_z = t["ground_z"]
    try:
        scene.arc_flow_fm.gust = t["gust_amplitude"]
    except Exception:
        pass
    cl = scene.arc_flow_cloth
    cl.use_scene_wind = True
    cl.gravity = t["gravity"]
    cl.use_scene_range = True
    hp = scene.arc_flow_hair
    hp.use_scene_gravity = True
    hp.use_env_wind = True
    hp.use_ground = t["ground"]
    hp.ground_z = t["ground_z"]
    hp.substeps = max(1, min(16, t["substeps"]))
    hp.use_scene_range = True
    # ---------------------------------------------------------------- pieces
    worlds = MG.node_world_matrices(doc)
    listed = set()
    shifted = set()
    first_hair = True
    for p in ext["pieces"]:
        ob = by_node.get(p["node"])
        if ob is None or ob.type != 'MESH':
            report.append("node %d: no imported mesh object" % p["node"])
            continue
        listed.add(p["node"])
        role = p["role"]
        ob[ROLE_KEY] = role
        ob[PIECE_KEY] = json.dumps(_strip_accessors(p))
        out["pieces"][ob.name] = role
        if role == "collider":
            CO.add_collider(scene, ob)
            AC.mark_projection_collider(ob)
        elif role == "cloth":
            c = p["cloth"]
            ct = MG.cloth_to_tessera(c)
            g = CO.assign_garment(scene, ob, preset=ct["preset"], quality=t["quality"], pin_mode='NONE')
            g.follow_preset = ct["follow_preset"]
            for k, v in ct["values"].items():
                setattr(g, k, float(v))
            g.self_collision = ct["self_collision"]
            mi = doc["nodes"][p["node"]]["mesh"]
            Pg, _T = MG.mesh_geometry(doc, binc, mi)
            w = None
            if c["pin_weights"] is not None:
                w = MG.read_accessor(doc, binc, c["pin_weights"]).astype(np.float64).ravel()
                if len(w) != len(Pg):
                    report.append("%s: pin_weights has %d values for %d vertices, ignored" % (ob.name, len(w), len(Pg)))
                    w = None
            if w is None and c["pins"].get("above_height") is not None:
                up_yup = -np.array(env["gravity"], dtype=np.float64)
                w = MG.pins_above(_xform(worlds[p["node"]], Pg), up_yup, c["pins"]["above_height"])
            if w is not None:
                vmap = _vertex_map(ob, Pg)
                wb = w[vmap]
                vg = ob.vertex_groups.get("ClothPins") or ob.vertex_groups.new(name="ClothPins")
                for val in np.unique(wb[wb > 0]):
                    vg.add([int(i) for i in np.nonzero(wb == val)[0]], float(val), 'REPLACE')
                g.pin_group = vg.name
            key = ob.data.shape_keys
            if c["baked_morph_targets"] and key is not None:
                n = _shift_bake_keys(key, ext["frame_start"], shifted)
                ob[META_KEY + "_cloth"] = {"start": ext["frame_start"], "step": ext["frame_step"], "fps": ext["fps"]}
                report.append("%s: %d baked cloth frames as shape keys" % (ob.name, n))
        elif role == "hair":
            hob = _make_hair(scene, p, ob, doc, binc, ext, worlds[p["node"]], first_hair, report)
            if hob is not None:
                if not first_hair:
                    report.append("%s: Tessera simulates one groom at a time; set Hair curves to %s to simulate it"
                                  % (hob.name, hob.name))
                first_hair = False
                out["pieces"][hob.name] = "hair curves"
    # unlisted mesh pieces are static colliders (Meadow's default role)
    for i, ob in by_node.items():
        if i not in listed and ob.type == 'MESH' and doc["nodes"][i].get("mesh") is not None:
            CO.add_collider(scene, ob)
            AC.mark_projection_collider(ob)
            ob[ROLE_KEY] = "collider"
            out["pieces"][ob.name] = "collider"
    if set_scene:
        scene.frame_set(ext["frame_start"])
    _on_frame(scene)
    return out


# ============================================================================ continue simulating

def continue_from_frame(context, frame=None, end=None):
    """Hand the state at ``frame`` to Tessera's cloth and hair solvers and simulate to ``end``,
    replacing the bake after ``frame``.  Returns a list of report lines."""
    from . import cloth_ops as CO
    CO.RT.live_running = True       # Tessera's cloth frame handler must not step while we scrub
    try:
        return _continue(context, frame, end)
    finally:
        CO.RT.live_running = False
        CO.RT.prev_frame = context.scene.frame_current


def _continue(context, frame, end):
    from . import cloth_ops as CO
    from . import hair_ops as HO
    scene = context.scene
    f0 = int(scene.frame_current if frame is None else frame)
    f1 = int(scene.frame_end if end is None else end)
    fps = _frame_rate(scene)
    dt = 1.0 / fps
    lines = []
    if f1 <= f0:
        return ["nothing to simulate after frame %d" % f0]
    cl = scene.arc_flow_cloth
    garments = [g for g in cl.garments if g.enabled and g.obj is not None]
    # -------- cloth: state at f0 (and f0-1 for the velocity) from the evaluated mesh
    states = {}
    for g in garments:
        ob = g.obj
        scene.frame_set(f0 - 1)
        Xp = _xform(ob.matrix_world, _evaluated_local(ob, context.evaluated_depsgraph_get()))
        scene.frame_set(f0)
        X = _xform(ob.matrix_world, _evaluated_local(ob, context.evaluated_depsgraph_get()))
        states[g.name] = (X, (X - Xp) / dt)
    hair = scene.arc_flow_hair.hair
    hframes, hpos = (hair_bake_frames(hair) if hair is not None else (None, None))
    hmeta = hair_bake_meta(hair) if hair is not None else None
    # -------- drop the bake after f0
    for g in garments:
        key = g.obj.data.shape_keys
        if key is None:
            continue
        basis = key.reference_key
        rest = np.empty(len(basis.data) * 3, np.float32)
        basis.data.foreach_get('co', rest)
        g.obj.data.vertices.foreach_set('co', rest)       # the solver's rest pose is the basis shape
        for name, (kf, fc) in bake_shape_keys_of(key).items():
            if kf > f0:
                _remove_fcurve(key, fc)
                g.obj.shape_key_remove(key.key_blocks[name])
                key = g.obj.data.shape_keys
    # -------- build the solvers and load the state
    rec = {g.name: [] for g in garments}
    scene.frame_set(f0)
    if True:
        for g in garments:
            S = CO.build_solver(scene, g)
            X, V = states[g.name]
            if len(X) == S.n:
                S.x = X.copy()
                S.x_prev = X.copy()
                S.v = V.copy()
        hs = None
        if hair is not None:
            HO.stop_live(scene)
            if hpos is not None:
                rest_local = _np_attr(hair.data, REST_ATTR, 'FLOAT_VECTOR')
                if rest_local is not None and len(rest_local) == len(hair.data.points):
                    hair.data.points.foreach_set('position', rest_local.astype(np.float32).ravel())
            hs = HO.build_solver(scene)
            if hs is not None and hpos is not None:
                k = MG.sample_index(f0, hmeta["start"], hmeta["step"], hmeta["count"])
                kp = max(k - 1, 0)
                M = np.array(hair.matrix_world, dtype=np.float64)
                Xh = _xform(M, hpos[k])
                Xhp = _xform(M, hpos[kp])
                if len(Xh) == len(hs.positions):
                    hs.positions[:] = Xh
                    steps = max((k - kp) * hmeta["step"], 1)
                    hs.prev[:] = Xh - (Xh - Xhp) / steps
        hrec = []
        for f in range(f0 + 1, f1 + 1):
            scene.frame_set(f)
            if garments:
                CO.step_scene(scene, dt)
                for g in garments:
                    rec[g.name].append(CO.RT.solvers[g.name].x.copy())
            if hs is not None:
                HO.step_scene(scene, dt=dt, write=False)
                full, _off = HO._compose_full(HO.RT.solver)
                hrec.append(full.copy())
    # -------- store: cloth as shape keys, hair as the stored bake
    for g in garments:
        S = CO.RT.solvers[g.name]
        CO._write_world(g.obj, S.rest)
        if rec[g.name]:
            CO.bake_shape_keys(g.obj, S, rec[g.name], f0 + 1)
            for fc in _fcurves_for(g.obj.data.shape_keys)[1]:
                for kp in fc.keyframe_points:
                    kp.interpolation = 'CONSTANT'
            lines.append("%s: simulated frames %d-%d" % (g.obj.name, f0 + 1, f1))
    if hair is not None and hrec:
        Minv = np.linalg.inv(np.array(hair.matrix_world, dtype=np.float64))
        new = [_xform(Minv, P) for P in hrec]
        if hpos is not None and hmeta is not None:
            keep = [hpos[i] for i, fr in enumerate(hframes) if fr <= f0]
            start = hmeta["start"]
            if hmeta["step"] != 1:     # re-time the kept samples onto every frame
                keep = [hpos[MG.sample_index(fr, start, hmeta["step"], hmeta["count"])] for fr in range(start, f0 + 1)]
        else:   # no earlier bake: the pose the solver started from is frame f0
            keep = [_xform(Minv, HO.RT.solver._full_rest)] if hasattr(HO.RT.solver, '_full_rest') else []
            start = f0 if keep else f0 + 1
        store_hair_bake(hair, list(keep) + new, start, 1, fps)
        HO.RT.cache.clear()
        lines.append("%s: simulated frames %d-%d" % (hair.name, f0 + 1, f1))
    scene.frame_set(f0)
    _on_frame(scene)
    return lines or ["no Tessera cloth garments or hair to continue"]


def bake_shape_keys_of(key):
    """{shape key name: (frame it is shown on, fcurve)} for keys animated as a frame bake: a
    0 / 1 step curve (Meadow morph-target bakes imported from glTF and Tessera cloth bakes)."""
    out = {}
    if key is None:
        return out
    _act, fcs = _fcurves_for(key)
    for fc in fcs:
        dp = fc.data_path
        if not (dp.startswith('key_blocks["') and dp.endswith('"].value')):
            continue
        name = dp[len('key_blocks["'):-len('"].value')]
        vals = [kp.co.y for kp in fc.keyframe_points]
        if not vals or name not in key.key_blocks or max(vals) < 0.5:
            continue
        if any(min(abs(v), abs(v - 1.0)) > 1e-4 for v in vals):
            continue
        on = next(kp.co.x for kp in fc.keyframe_points if kp.co.y > 0.5)
        out[name] = (int(round(on)), fc)
    return out


def clear_meadow_bake(scene, objects):
    """Remove imported / continued bakes (cloth bake shape keys, hair bake attributes)."""
    n = 0
    for ob in objects:
        if ob.type == 'MESH' and ob.data.shape_keys is not None:
            key = ob.data.shape_keys
            bk = bake_shape_keys_of(key)
            names = list(bk)
            if names:
                for _nm, (_f, fc) in bk.items():
                    _remove_fcurve(key, fc)
                basis = key.reference_key
                rest = np.empty(len(basis.data) * 3, np.float32)
                basis.data.foreach_get('co', rest)
                if len(names) == len(key.key_blocks) - 1:
                    ob.shape_key_clear()
                else:
                    for nm in names:
                        ob.shape_key_remove(key.key_blocks[nm])
                ob.data.vertices.foreach_set('co', rest)
                ob.data.update()
                n += 1
            ob.pop(META_KEY + "_cloth", None)
        elif ob.type == 'CURVES' and META_KEY in ob:
            cu = ob.data
            rest = _np_attr(cu, REST_ATTR, 'FLOAT_VECTOR')
            if rest is not None and len(rest) == len(cu.points):
                cu.points.foreach_set('position', rest.astype(np.float32).ravel())
            for a in [a.name for a in cu.attributes if a.name.startswith(BAKE_PREFIX)]:
                cu.attributes.remove(cu.attributes[a])
            del ob[META_KEY]
            n += 1
    return n


# ============================================================================ export

def _cloth_bake_frames(scene, ob):
    """Frames to sample for a cloth object, or [] when it has no baked animation."""
    key = ob.data.shape_keys
    if key is None or key.animation_data is None or key.animation_data.action is None:
        return []
    return list(range(int(scene.frame_start), int(scene.frame_end) + 1))


def _hair_surface(scene, ob):
    s = getattr(ob.data, 'surface', None)
    if s is None and ob.parent is not None and ob.parent.type == 'MESH':
        s = ob.parent
    hp = scene.arc_flow_hair
    if s is None and hp.hair is ob:
        s = hp.surface or hp.collider
    return s if s is not None and s.type == 'MESH' else None


def _swap_out_shape_keys(ob):
    """Give ``ob`` a temporary copy of its mesh without shape keys (rest = basis) so the glTF
    exporter does not write the bake twice.  Returns a restore callable."""
    orig = ob.data
    name = orig.name
    tmp = orig.copy()
    key = orig.shape_keys
    basis = np.empty(len(orig.vertices) * 3, np.float32)
    if key is not None:
        key.reference_key.data.foreach_get('co', basis)
    else:
        orig.vertices.foreach_get('co', basis)
    orig.name = name + ".meadow_export_src"
    tmp.name = name
    ob.data = tmp
    if tmp.shape_keys is not None:
        ob.shape_key_clear()
    tmp.vertices.foreach_set('co', basis)
    tmp.update()

    def restore():
        ob.data = orig
        bpy.data.meshes.remove(tmp)
        orig.name = name
    return restore


def export_meadow(context, filepath, use_selection=False):
    """Export the scene (or selection) as a Meadow Sculpt .glb.  Returns dict(pieces, report)."""
    from . import cloth_ops as CO
    from . import hair_ops as HO
    scene = context.scene
    report = []
    fps = _frame_rate(scene)
    f_start, f_end = int(scene.frame_start), int(scene.frame_end)
    objs = [o for o in (context.selected_objects if use_selection else scene.objects) if o.visible_get()]
    meshes = [o for o in objs if o.type == 'MESH']
    cl = scene.arc_flow_cloth
    hp = scene.arc_flow_hair
    garments = {g.obj.name: g for g in cl.garments if g.obj is not None and g.obj in meshes}
    hairs = [o for o in objs if o.type == 'CURVES' and len(o.data.points)
             and (o.arc_flow_hair.role == 'HAIR' or hp.hair is o or META_KEY in o)]
    from . import asset_colliders as AC
    collider_set = set()
    try:
        collider_set = {o.name for o in AC.iter_collision_meshes(scene)}
    except Exception:
        pass
    # ---------------------------------------------------------------- sample cloth bakes
    depsgraph = context.evaluated_depsgraph_get()
    cloth_frames = {}
    sampled = {}
    cur = scene.frame_current
    was_live_c, was_live_h = CO.RT.live_running, HO.RT.live
    CO.RT.live_running, HO.RT.live = True, False
    try:
        for name, g in garments.items():
            fr = _cloth_bake_frames(scene, g.obj)
            if fr:
                cloth_frames[name] = fr
                sampled[name] = []
        if cloth_frames:
            allf = sorted({f for fr in cloth_frames.values() for f in fr})
            nv = max(len(garments[n].obj.data.vertices) for n in cloth_frames)
            step = MG.frame_step_for(len(allf), nv * 3 * max(len(cloth_frames), 1))
            if step > 1:
                report.append("large bake: every %d frames exported (frame_step)" % step)
            for n in cloth_frames:
                cloth_frames[n] = cloth_frames[n][::step]
            for f in sorted({f for fr in cloth_frames.values() for f in fr}):
                scene.frame_set(f)
                depsgraph = context.evaluated_depsgraph_get()
                for n, fr in cloth_frames.items():
                    if f in fr:
                        sampled[n].append(_evaluated_local(garments[n].obj, depsgraph))
        else:
            step = 1
    finally:
        scene.frame_set(cur)
        CO.RT.live_running, HO.RT.live = was_live_c, was_live_h
    # ---------------------------------------------------------------- run the stock exporter
    restores = []
    vid_meshes = []
    for name, g in garments.items():
        if name in cloth_frames:
            restores.append(_swap_out_shape_keys(g.obj))
        me = g.obj.data
        _set_attr(me, VID_ATTR, 'FLOAT', 'POINT', np.arange(len(me.vertices), dtype=np.float32))
        vid_meshes.append(me)
    # hair curves are carried by the extension, not as empty glTF nodes
    hidden = [o for o in scene.objects if o.type == 'CURVES' and o.visible_get()]
    for o in hidden:
        o.hide_set(True)
    fd, tmp = tempfile.mkstemp(suffix=".glb", prefix="meadow_export_")
    os.close(fd)
    try:
        kw = dict(filepath=tmp, export_format='GLB', export_yup=True, export_apply=False, export_attributes=True,
                  use_selection=bool(use_selection), use_visible=True, export_animations=True, export_morph=True,
                  export_extras=False, export_draco_mesh_compression_enable=False,
                  export_meshopt_compression_enable=False, export_use_gltfpack=False)
        res = bpy.ops.export_scene.gltf(**_known_kw(bpy.ops.export_scene.gltf, kw))
        if 'FINISHED' not in res:
            raise RuntimeError("Blender's glTF exporter did not finish (%s)" % res)
        with open(tmp, 'rb') as fh:
            doc, binc = MG.read_glb(fh.read())
    finally:
        for me in vid_meshes:
            a = me.attributes.get(VID_ATTR)
            if a is not None:
                me.attributes.remove(a)
        for r in reversed(restores):
            r()
        for o in hidden:
            o.hide_set(False)
        if os.path.exists(tmp):
            os.remove(tmp)
    # ---------------------------------------------------------------- post-process
    node_of = {n.get("name"): i for i, n in enumerate(doc.get("nodes") or []) if "mesh" in n}
    bb = MG.BinBuilder(doc, binc)
    pieces = []
    pinned_meshes = set()
    out_pieces = {}
    hair_surfaces = {}
    for ob in hairs:
        s = _hair_surface(scene, ob)
        if s is None or s.name not in node_of:
            report.append("%s: hair has no exported surface mesh, skipped" % ob.name)
            continue
        if s.name in garments:
            report.append("%s: surface %s is cloth; a piece has one role, hair skipped" % (ob.name, s.name))
            continue
        if s.name in hair_surfaces:
            report.append("%s: %s already has a groom, skipped" % (ob.name, s.name))
            continue
        hair_surfaces[s.name] = ob

    def vid_of(prim):
        a = prim.get("attributes", {})
        if VID_ATTR not in a:
            return None
        return MG.read_accessor(doc, binc, a[VID_ATTR]).astype(np.int64)

    for ob in meshes:
        ni = node_of.get(ob.name)
        if ni is None:
            continue
        mi = doc["nodes"][ni]["mesh"]
        prims = doc["meshes"][mi]["primitives"]
        if ob.name in garments:
            g = garments[ob.name]
            vids = [vid_of(p) for p in prims]
            stored = _stored_piece(ob).get("cloth") or {}
            c = dict(stored)
            c.update(MG.cloth_from_tessera(g.preset, g.follow_preset, {k: getattr(g, k) for k in MG.CLOTH_FIELDS},
                                           g.self_collision))
            c["pins"] = stored.get("pins") or {"mask": True, "above_height": None, "face_group": None}
            c["pin_weights"] = None
            c["baked_morph_targets"] = False
            c.pop("morph_targets", None)
            if all(v is not None for v in vids):
                vid_all = np.concatenate(vids)
                pw = CO._pin_weights(ob, g.pin_group)
                if pw.any():
                    c["pin_weights"] = bb.accessor(pw[vid_all].astype(np.float32), "SCALAR")
                    pinned_meshes.add(mi)
                    for p, v in zip(prims, vids):   # the same weights as a primitive attribute
                        p["attributes"][PIN_ATTR] = c["pin_weights"] if len(prims) == 1 else \
                            bb.accessor(pw[v].astype(np.float32), "SCALAR")
                if ob.name in cloth_frames and sampled[ob.name]:
                    frames = cloth_frames[ob.name]
                    per = []
                    for p, v in zip(prims, vids):
                        base = MG.read_accessor(doc, binc, p["attributes"]["POSITION"])
                        per.append(np.stack([MG.zup_to_yup(X[v]) - base for X in sampled[ob.name]]))
                    # the exporter wrote no morphs for this mesh (shape keys were swapped out)
                    MG.add_morph_bake(doc, bb, mi, per, frames, fps, f_start, node_index=ni)
                    c["baked_morph_targets"] = True
                    c["morph_targets"] = len(frames)
            else:
                report.append("%s: exporter dropped the vertex ids; pins and bake not written" % ob.name)
            pieces.append({"node": ni, "name": ob.name, "role": "cloth", "cloth": c})
            out_pieces[ob.name] = "cloth"
        elif ob.name in hair_surfaces:
            h = hair_surfaces[ob.name]
            gdict = _export_hair(scene, doc, binc, bb, h, ob, mi, f_start, step, report)
            if gdict is None:
                continue
            stored = _stored_piece(ob).get("hair") or {}
            hh = {k: v for k, v in stored.items() if k != "guides"}
            if hp.hair is h or hp.hair is None:
                solver = {k: getattr(hp, k) for k in MG.HAIR_SOLVER_FIELDS}
                try:
                    solver["air_drag"] = float(json.loads(scene.get(ENV_KEY, "{}")).get("air_drag", 0.05))
                except Exception:
                    solver["air_drag"] = 0.05
                hh.update(MG.hair_from_tessera(hp.rest_shape, hp.damping, hp.wind_drag,
                                               bool(hp.collider is not None or hp.self_collision), solver=solver))
            else:
                hh = {"stiffness": 0.35, "damping": 0.08, "wind_response": 1.0, "collisions": True, **hh}
            hh["guides"] = gdict
            pieces.append({"node": ni, "name": ob.name, "role": "hair", "hair": hh})
            out_pieces[ob.name] = "hair"
        else:
            role = ob.get(ROLE_KEY)
            if role not in ("collider", "none"):
                role = "collider" if (ob.name in collider_set or ob.arc_flow_hair.role == 'COLLIDER') else "none"
            pieces.append({"node": ni, "name": ob.name, "role": role})
            out_pieces[ob.name] = role
    # drop the vertex-id helper attribute from the primitives
    for mi_, m in enumerate(doc.get("meshes", [])):
        for p in m.get("primitives", []):
            p.get("attributes", {}).pop(VID_ATTR, None)
            if mi_ not in pinned_meshes:      # a stale copy from an imported mesh attribute
                p.get("attributes", {}).pop(PIN_ATTR, None)
    # ---------------------------------------------------------------- environment
    e = scene.arc_flow.env
    if e.use_scene_gravity:
        grav = tuple(scene.gravity) if scene.use_gravity else (0.0, 0.0, 0.0)
    else:
        grav = tuple(e.gravity)
    try:
        from . import environment as ENV
        gz = float(ENV.ground_height(scene))
    except Exception:
        gz = float(e.ground_z)
    extra = None
    try:
        extra = json.loads(scene.get(ENV_KEY, "")) if scene.get(ENV_KEY) else None
    except Exception:
        extra = None
    quality = next(iter(garments.values())).quality if garments else 'BALANCED'
    env = MG.env_from_tessera(grav, tuple(e.wind), bool(e.ground), gz, quality=quality, substeps=hp.substeps, extra=extra)
    try:
        spd = env["wind"]["speed"]
        env["wind"]["gust"] = float(min(max(scene.arc_flow_fm.gust / spd, 0.0), 1.0)) if spd > 1e-9 else env["wind"]["gust"]
    except Exception:
        pass
    ext = {"version": MG.EXT_VERSION, "generator": "Tessera Projection %s (Blender %s)" % (_addon_version(), bpy.app.version_string),
           "units": "meter", "up": "+Y", "fps": int(round(fps)), "frame_start": f_start, "frame_end": f_end, "frame_step": int(step),
           "environment": env, "pieces": pieces}
    MG.set_extension(doc, ext)
    doc, binc = bb.finish()
    data = MG.write_glb(doc, binc)
    d = os.path.dirname(os.path.abspath(filepath))
    os.makedirs(d, exist_ok=True)
    with open(filepath, 'wb') as fh:
        fh.write(data)
    return dict(pieces=out_pieces, report=report, extension=ext)


def _export_hair(scene, doc, binc, bb, h, surf, mi, f_start, step, report):
    """Guides of curves object ``h`` on piece ``surf`` as extension accessors (surface-local, Y-up)."""
    from . import hair_ops as HO
    cu = h.data
    off = np.empty(len(cu.curve_offset_data), np.int32)
    cu.curve_offset_data.foreach_get('value', off)
    off = off.astype(np.int64)
    counts = np.diff(off)
    N = len(counts)
    if N == 0:
        return None
    PP = int(counts.max())
    to_surf = np.linalg.inv(np.array(surf.matrix_world, dtype=np.float64)) @ np.array(h.matrix_world, dtype=np.float64)

    def conv(local_curves):
        P = MG.resample_strands(local_curves, off, PP)
        return MG.zup_to_yup(_xform(to_surf, P))

    rest_local = _np_attr(cu, REST_ATTR, 'FLOAT_VECTOR')
    if rest_local is None or len(rest_local) != len(cu.points):
        rest_local = np.empty(len(cu.points) * 3, np.float32)
        cu.points.foreach_get('position', rest_local)
        rest_local = rest_local.reshape(-1, 3)
    rest = conv(rest_local)
    # baked frames: the stored Meadow / continued bake, else Tessera's in-memory hair bake
    frames_local = None
    fr, B = hair_bake_frames(h)
    if B is not None:
        meta = hair_bake_meta(h)
        want = list(range(f_start, int(scene.frame_end) + 1, step))
        frames_local = [B[MG.sample_index(f, meta["start"], meta["step"], meta["count"])] for f in want]
    elif scene.arc_flow_hair.hair is h and HO.RT.cache:
        Minv = np.linalg.inv(np.array(h.matrix_world, dtype=np.float64))
        cache = HO.RT.cache
        keys = sorted(cache)
        want = list(range(f_start, int(scene.frame_end) + 1, step))
        frames_local = []
        for f in want:
            k = min(keys, key=lambda x: abs(x - f))
            W = np.asarray(cache[k]).reshape(-1, 3)
            if len(W) != len(cu.points):
                frames_local = None
                break
            frames_local.append(_xform(Minv, W))
    Pg, T = MG.mesh_geometry(doc, binc, mi)
    roots = rest[::PP]
    faces, bary, dist = MG.closest_on_triangles(roots, Pg, T)
    if len(dist) and float(dist.max()) > 0.05 * max(float(np.ptp(Pg, axis=0).max()), 1e-6):
        report.append("%s: some roots are far from %s (max %.3f)" % (h.name, surf.name, float(dist.max())))
    g = {"count": int(N), "points_per_guide": int(PP),
         "rest_points": bb.accessor(rest.astype(np.float32), "VEC3"),
         "root_face": bb.accessor(faces.astype(np.uint32), "SCALAR"),
         "root_bary": bb.accessor(bary.astype(np.float32), "VEC2"),
         "baked_points": None}
    if frames_local:
        allp = np.concatenate([conv(F) for F in frames_local]).astype(np.float32)
        g["baked_points"] = bb.accessor(allp, "VEC3")
        g["baked_frames"] = len(frames_local)
    return g


def _addon_version():
    try:
        import tomllib
        with open(os.path.join(os.path.dirname(__file__), "blender_manifest.toml"), 'rb') as fh:
            return tomllib.load(fh).get("version", "")
    except Exception:
        return ""


# ============================================================================ operators

class ARCFLOW_OT_meadow_import(Operator, ImportHelper):
    bl_idname = "arcflow.meadow_import"
    bl_label = "Import Meadow Sculpt (.glb)"
    bl_description = ("Import a Meadow Sculpt .glb with Blender's glTF importer and set up Tessera from its physics: "
                      "environment, cloth, colliders, hair guides and the baked animation")
    bl_options = {'REGISTER', 'UNDO', 'PRESET'}
    filename_ext = ".glb"
    filter_glob: StringProperty(default="*.glb;*.gltf", options={'HIDDEN'})
    set_scene: BoolProperty(name="Scene frame rate and range", default=True,
                            description="Use the file's frame rate and frame range so the bake plays on the same frames")
    setup_physics: BoolProperty(name="Set up Tessera physics", default=True,
                                description="Create cloth garments, colliders and hair from the Meadow physics data")

    def execute(self, ctx):
        t0 = time.perf_counter()
        try:
            res = import_meadow(ctx, self.filepath, set_scene=self.set_scene, setup_physics=self.setup_physics)
        except Exception as ex:
            self.report({'ERROR'}, "Meadow Sculpt import failed: %s" % ex)
            return {'CANCELLED'}
        for line in res["report"]:
            self.report({'INFO'}, line)
        roles = ", ".join("%s: %s" % kv for kv in list(res["pieces"].items())[:8])
        self.report({'INFO'}, "Meadow Sculpt: %d objects in %.1fs%s" % (len(res["objects"]), time.perf_counter() - t0,
                                                                       (" (" + roles + ")") if roles else ""))
        return {'FINISHED'}


class ARCFLOW_OT_meadow_export(Operator, ExportHelper):
    bl_idname = "arcflow.meadow_export"
    bl_label = "Export Meadow Sculpt (.glb)"
    bl_description = ("Export for Meadow Sculpt: Blender's glTF exporter plus the Tessera physics "
                      "(environment, cloth, colliders, hair guides, baked frames) in the MEADOW_tessera_physics extension")
    bl_options = {'REGISTER', 'PRESET'}
    filename_ext = ".glb"
    filter_glob: StringProperty(default="*.glb", options={'HIDDEN'})
    use_selection: BoolProperty(name="Selected only", default=False)

    def execute(self, ctx):
        try:
            res = export_meadow(ctx, self.filepath, use_selection=self.use_selection)
        except Exception as ex:
            self.report({'ERROR'}, "Meadow Sculpt export failed: %s" % ex)
            return {'CANCELLED'}
        for line in res["report"]:
            self.report({'WARNING'}, line)
        self.report({'INFO'}, "Meadow Sculpt: wrote %s (%d pieces)" % (os.path.basename(self.filepath), len(res["pieces"])))
        return {'FINISHED'}


class ARCFLOW_OT_meadow_continue(Operator):
    bl_idname = "arcflow.meadow_continue"
    bl_label = "Continue from This Frame"
    bl_description = ("Hand the cloth and hair state at the current frame to the Tessera solvers and simulate "
                      "to the end of the scene range, replacing the bake after this frame")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, ctx):
        try:
            lines = continue_from_frame(ctx)
        except Exception as ex:
            self.report({'ERROR'}, "Continue failed: %s" % ex)
            return {'CANCELLED'}
        self.report({'INFO'}, "; ".join(lines)[:300])
        return {'FINISHED'}


class ARCFLOW_OT_meadow_clear_bake(Operator):
    bl_idname = "arcflow.meadow_clear_bake"
    bl_label = "Clear Meadow Bake"
    bl_description = ("Remove baked cloth shape keys and stored hair frames (selected objects, or all) so the "
                      "Tessera live solvers and bakes start clean from the rest pose")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, ctx):
        objs = ctx.selected_objects or list(ctx.scene.objects)
        n = clear_meadow_bake(ctx.scene, objs)
        self.report({'INFO'}, "Cleared the bake on %d objects" % n)
        return {'FINISHED'}


def draw_meadow_box(layout, context):
    box = layout.box()
    box.label(text="Meadow Sculpt", icon='IMPORT')
    row = box.row(align=True)
    row.operator("arcflow.meadow_import", text="Import .glb", icon='IMPORT')
    row.operator("arcflow.meadow_export", text="Export .glb", icon='EXPORT')
    row = box.row(align=True)
    row.operator("arcflow.meadow_continue", text="Continue from Frame", icon='PLAY')
    row.operator("arcflow.meadow_clear_bake", text="Clear Bake", icon='TRASH')


def _menu_import(self, context):
    self.layout.operator(ARCFLOW_OT_meadow_import.bl_idname, text="Meadow Sculpt (.glb)")


def _menu_export(self, context):
    self.layout.operator(ARCFLOW_OT_meadow_export.bl_idname, text="Meadow Sculpt (.glb)")


CLASSES = (ARCFLOW_OT_meadow_import, ARCFLOW_OT_meadow_export, ARCFLOW_OT_meadow_continue, ARCFLOW_OT_meadow_clear_bake)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.TOPBAR_MT_file_import.append(_menu_import)
    bpy.types.TOPBAR_MT_file_export.append(_menu_export)
    if _on_frame not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(_on_frame)
    from . import ui_tabs
    for tab in ('CLOTH', 'HAIR'):
        ui_tabs.register_tab_drawer(tab, draw_meadow_box, replace=False, label="Meadow Sculpt", icon='IMPORT')


def unregister():
    from . import ui_tabs
    for tab in ('CLOTH', 'HAIR'):
        ui_tabs.unregister_tab_drawer(tab, draw_meadow_box)
    while _on_frame in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(_on_frame)
    bpy.types.TOPBAR_MT_file_export.remove(_menu_export)
    bpy.types.TOPBAR_MT_file_import.remove(_menu_import)
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
