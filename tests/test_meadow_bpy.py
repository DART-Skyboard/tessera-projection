"""Meadow Sculpt interchange, headless Blender test (Blender 5.2.3 LTS / 5.3).

    blender --factory-startup -b --python tests/test_meadow_bpy.py
    python tests/test_meadow_bpy.py            # with the `bpy` module from PyPI (bpy==5.3.*, bpy==5.2.3)

Imports a Meadow Sculpt .glb (synthetic sample from tests/meadow_samples.py, plus every file in
$MEADOW_SAMPLES / /home/claude/work/interop-samples when present) through File > Import >
Meadow Sculpt, checks the Tessera setup (environment, cloth garment, pins, collider, Empty Hair
Curves bound to the piece), that scrubbing plays the same motion, continues the simulation with
the Tessera solvers, exports back to .glb and re-imports it.
"""
import glob
import os
import sys
import tempfile

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import arc_flow  # noqa: E402
from arc_flow import meadow_io as MI  # noqa: E402
from arc_flow.core import meadow_gltf as MG  # noqa: E402
import meadow_samples  # noqa: E402

fails = [0]


def ok(c, msg):
    print(("PASS " if c else "FAIL ") + msg, flush=True)
    if not c:
        fails[0] += 1


def fresh():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = 24        # the importer must switch to the file's rate


def eval_world(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    return MI._xform(ob.matrix_world, MI._evaluated_local(ob, dg))


def curves_world(ob):
    v = np.empty(len(ob.data.points) * 3, np.float32)
    ob.data.points.foreach_get('position', v)
    return MI._xform(ob.matrix_world, v.reshape(-1, 3))


print("Blender", bpy.app.version_string, flush=True)
fresh()
arc_flow.register()
ok(all(hasattr(bpy.ops.arcflow, n) for n in ("meadow_import", "meadow_export", "meadow_continue", "meadow_clear_bake")),
   "Meadow Sculpt operators registered")
ok(MI._menu_import in bpy.types.TOPBAR_MT_file_import._dyn_ui_initialize()
   and MI._menu_export in bpy.types.TOPBAR_MT_file_export._dyn_ui_initialize(), "File > Import / Export menu entries")
from arc_flow import ui_tabs  # noqa: E402
ok(any(e["fn"] is MI.draw_meadow_box for e in ui_tabs.tab_drawers("CLOTH"))
   and any(e["fn"] is MI.draw_meadow_box for e in ui_tabs.tab_drawers("HAIR")), "Meadow Sculpt box on the Cloth and Hair tabs")
from arc_flow import cloth_panel, hair_panel  # noqa: E402
ok(any(e["fn"] is cloth_panel.draw_cloth_tab for e in ui_tabs.tab_drawers("CLOTH"))
   and any(e["fn"] is hair_panel.draw_hair_tab for e in ui_tabs.tab_drawers("HAIR")), "Cloth / Hair cards are still mounted")

tmpd = tempfile.mkdtemp(prefix="meadow_test_")
src = os.path.join(tmpd, "sample.glb")
data, truth = meadow_samples.build(src)
doc, binc = MG.read_glb(data)
worlds = MG.node_world_matrices(doc)

# ----------------------------------------------------------------------------- import
res = bpy.ops.arcflow.meadow_import(filepath=src)
ok(res == {'FINISHED'}, "Import Meadow Sculpt finished")
sc = bpy.context.scene
ok(sc.render.fps == 30 and sc.frame_start == 1 and sc.frame_end == 12, "scene uses the file's 30 fps and frames 1-12")
e = sc.arc_flow.env
ok(not e.use_scene_gravity and np.allclose(e.gravity, (0, 0, -9.81), atol=1e-5), "Environment gravity -Z 9.81")
ok(np.allclose(e.wind, (0, -3.5, 0), atol=1e-5), "Environment wind: glTF +Z 3.5 m/s -> Blender -Y")
ok(e.ground and not e.ground_auto and abs(e.ground_z + 0.2) < 1e-6, "floor at -0.2")
ok(abs(sc.arc_flow_fm.gust - 1.4) < 1e-5 and MI.ENV_KEY in sc, "gusts and the Meadow environment kept")
ball, banner, head = (bpy.data.objects.get(n) for n in ("Ball", "Banner", "Head"))
ok(None not in (ball, banner, head), "one object per piece, named after the node")
cl = sc.arc_flow_cloth
g = next((g for g in cl.garments if g.obj == banner), None)
ok(g is not None and g.preset == 'DENIM' and g.follow_preset and g.self_collision, "Banner is a Denim garment")
ok(any(c.obj == ball for c in cl.colliders) and ball.arc_flow_cloth.is_collider, "Ball is a collider")
vg = banner.vertex_groups.get("ClothPins")
pinned = [v.index for v in banner.data.vertices if any(gg.group == vg.index and gg.weight > 0.5 for gg in v.groups)] if vg else []
ok(g is not None and g.pin_group == "ClothPins" and pinned == list(range(6)), "pins from pin_weights: the top row")
# cloth bake plays on the same frames
for k, f in enumerate(truth["frames"]):
    sc.frame_set(f)
    want = MG.yup_to_zup(MG.read_accessor(doc, binc, doc["meshes"][1]["primitives"][0]["attributes"]["POSITION"])
                         + truth["cloth_deltas"][k])
    err = np.abs(eval_world(banner) - want).max()
    if err > 1e-4:
        ok(False, "cloth frame %d matches the Meadow bake (err %.2e)" % (f, err))
        break
else:
    ok(True, "cloth bake: every frame 1-12 shows the matching Meadow morph target")
# hair
hair = bpy.data.objects.get("Head Hair")
ok(hair is not None and hair.type == 'CURVES' and len(hair.data.curves) == 5 and len(hair.data.points) == 20,
   "Head Hair: Empty Hair Curves with 5 guides x 4 points")
ok(hair is not None and hair.data.surface == head and hair.parent == head, "hair surface and parent are the Head piece")
hp = sc.arc_flow_hair
ok(hp.hair == hair and hp.surface == head and hp.collider == head, "Tessera Hair drives it, Head collides")
ok(abs(hp.rest_shape - 0.5) < 1e-6 and abs(hp.damping - 0.9) < 1e-6 and abs(hp.wind_drag - 1.2) < 1e-6,
   "hair stiffness / damping / wind response mapped")
Mh = worlds[truth["nodes"]["hair"]]
sc.frame_set(1)
want = MG.yup_to_zup(MI._xform(Mh, truth["baked"][0]))
ok(np.abs(curves_world(hair) - want).max() < 1e-5, "hair frame 1 in world space (Y-up -> Z-up like the glTF importer)")
for f in (5, 12, 40):
    sc.frame_set(f)
    k = min(f, 12) - 1
    want = MG.yup_to_zup(MI._xform(Mh, truth["baked"][k]))
    ok(np.abs(curves_world(hair) - want).max() < 1e-5, "hair playback at frame %d" % f)
roots_rest = MG.yup_to_zup(MI._xform(Mh, truth["roots"]))
hv = MI._xform(head.matrix_world, MI._mesh_local(head))
ok(np.abs(roots_rest - MI._xform(hair.matrix_world, MI._np_attr(hair.data, MI.REST_ATTR, 'FLOAT_VECTOR')[::4])).max() < 1e-5,
   "guide roots sit on the Head surface (root_face / root_bary)")
ok(np.array_equal(MI._np_attr(hair.data, MI.ROOT_FACE_ATTR, 'INT'), [0, 1, 2, 5, 9]), "root faces stored on the curves")

# ----------------------------------------------------------------------------- save / reload keeps the bake
blend = os.path.join(tmpd, "imported.blend")
bpy.ops.wm.save_as_mainfile(filepath=blend)
bpy.ops.wm.open_mainfile(filepath=blend)
sc = bpy.context.scene
hair = bpy.data.objects["Head Hair"]
banner = bpy.data.objects["Banner"]
sc.frame_set(7)
want = MG.yup_to_zup(MI._xform(Mh, truth["baked"][6]))
ok(np.abs(curves_world(hair) - want).max() < 1e-5, "after save + reopen the hair bake still plays (frame 7)")

# ----------------------------------------------------------------------------- continue with Tessera
sc.frame_set(6)
before6 = eval_world(banner).copy()
h6 = curves_world(hair).copy()
res = bpy.ops.arcflow.meadow_continue()
ok(res == {'FINISHED'}, "Continue from This Frame finished")
sc.frame_set(6)
ok(np.abs(eval_world(banner) - before6).max() < 1e-5, "frame 6 keeps the Meadow cloth bake")
ok(np.abs(curves_world(hair) - h6).max() < 1e-5, "frame 6 keeps the Meadow hair bake")
sc.frame_set(7)
c7 = eval_world(banner)
ok(np.isfinite(c7).all() and np.abs(c7 - before6).max() < 0.25, "frame 7 continues the cloth from frame 6")
ok(np.abs(c7[:6] - before6[:6]).max() < 1e-3, "pinned top row stays put")
sc.frame_set(12)
c12 = eval_world(banner)
ok(np.abs(c12 - c7).max() > 1e-4, "cloth keeps moving to frame 12")
keys = MI.bake_shape_keys_of(banner.data.shape_keys)
ok(sorted(f for f, _fc in keys.values()) == list(range(1, 13)), "one bake key per frame 1-12 after continuing")
h7 = None
sc.frame_set(7)
h7 = curves_world(hair)
ok(MI.hair_bake_meta(hair)["count"] == 12 and np.abs(h7 - h6).max() < 0.1 and np.isfinite(h7).all(),
   "hair continues from frame 6 (12 stored frames)")

# ----------------------------------------------------------------------------- export and re-import
out = os.path.join(tmpd, "roundtrip.glb")
sc.frame_set(1)
states = {}
for f in (1, 6, 9, 12):
    sc.frame_set(f)
    states[f] = (eval_world(banner).copy(), curves_world(hair).copy())
res = bpy.ops.arcflow.meadow_export(filepath=out)
ok(res == {'FINISHED'} and os.path.exists(out), "Export Meadow Sculpt finished")
ok(banner.data.shape_keys is not None and len(banner.data.shape_keys.key_blocks) == 13
   and banner.data.attributes.get(MI.VID_ATTR) is None and banner.data.name == "Banner", "export leaves the scene unchanged")
d2, b2 = MG.read_glb(out)
x2 = MG.normalize(MG.get_extension(d2))
ok(MG.EXT in d2["extensionsUsed"] and MG.EXT not in (d2.get("extensionsRequired") or []), "extension used, not required")
names = {d2["nodes"][p["node"]]["name"]: p for p in x2["pieces"]}
ok(names.get("Ball", {}).get("role") == "collider" and names.get("Banner", {}).get("role") == "cloth"
   and names.get("Head", {}).get("role") == "hair", "roles written for Ball / Banner / Head")
ok(x2["fps"] == 30 and x2["frame_start"] == 1 and x2["frame_end"] == 12 and x2["environment"]["wind"]["seed"] == 7,
   "frame rate, range and Meadow-only wind fields written")
ok(np.allclose(x2["environment"]["gravity"], [0, -9.81, 0], atol=1e-5)
   and np.allclose(x2["environment"]["wind"]["direction"], [0, 0, 1], atol=1e-5), "environment back in glTF Y-up")
cp = names["Banner"]["cloth"]
ok(cp["preset"] == "denim" and cp["baked_morph_targets"] and cp["pin_weights"] is not None, "cloth preset, bake and pins")
mi = d2["nodes"][names["Banner"]["node"]]["mesh"]
ok(len(d2["meshes"][mi]["primitives"][0]["targets"]) == 12 and all(VID not in p["attributes"] for p in d2["meshes"][mi]["primitives"]
                                                                    for VID in [MI.VID_ATTR]),
   "12 morph targets, helper attribute removed")
ok(any(a["name"] == "Meadow physics" and a["samplers"][0]["interpolation"] == "STEP" for a in d2["animations"]),
   "STEP 'Meadow physics' animation")
pw = MG.read_accessor(d2, b2, cp["pin_weights"])
Pg, Tg = MG.mesh_geometry(d2, b2, mi)
top = Pg[:, 1] > 1.6 - 1e-4
ok(len(pw) == len(Pg) and np.all(pw[top] == 1.0) and pw.sum() == top.sum(), "pin weights follow the exported vertex order")
gg = names["Head"]["hair"]["guides"]
ok(gg["count"] == 5 and gg["points_per_guide"] == 4 and gg["baked_points"] is not None, "hair guides 5 x 4 with baked points")
mh = d2["nodes"][names["Head"]["node"]]["mesh"]
Ph, Th = MG.mesh_geometry(d2, b2, mh)
R = MG.read_accessor(d2, b2, gg["rest_points"])
roots = MG.bary_points(Ph, Th, MG.read_accessor(d2, b2, gg["root_face"]), MG.read_accessor(d2, b2, gg["root_bary"]))
ok(np.abs(roots - R[::4]).max() < 1e-5, "exported root_face / root_bary land on the guide roots")
ok(np.allclose(R, truth["rest"], atol=1e-5), "exported rest_points equal Meadow's (piece-local Y-up)")

fresh()
res = bpy.ops.arcflow.meadow_import(filepath=out)
ok(res == {'FINISHED'}, "re-import of the exported file")
sc = bpy.context.scene
banner2, hair2 = bpy.data.objects.get("Banner"), bpy.data.objects.get("Head Hair")
for f, (cw, hw) in states.items():
    sc.frame_set(f)
    ec = np.abs(eval_world(banner2) - cw).max()
    eh = np.abs(curves_world(hair2) - hw).max()
    ok(ec < 1e-4 and eh < 1e-4, "round trip frame %d: cloth err %.1e, hair err %.1e" % (f, ec, eh))
g2 = next((g for g in sc.arc_flow_cloth.garments if g.obj == banner2), None)
ok(g2 is not None and g2.preset == 'DENIM' and g2.pin_group == "ClothPins", "round trip keeps the garment and pins")

# ----------------------------------------------------------------------------- clear bake, then Tessera from rest
n = MI.clear_meadow_bake(sc, list(sc.objects))
ok(n == 2 and banner2.data.shape_keys is None and MI.META_KEY not in hair2, "Clear Meadow Bake removes the cloth keys and hair frames")
from arc_flow import cloth_ops as CO  # noqa: E402
sc.frame_set(1)
rest = eval_world(banner2).copy()
CO.step_scene(sc, 1.0 / 30)
CO.step_scene(sc, 1.0 / 30)
moved = eval_world(banner2)
ok(np.abs(moved - rest).max() > 1e-5 and np.abs(moved[:6] - rest[:6]).max() < 1e-4, "Tessera cloth live steps the imported garment")

# ----------------------------------------------------------------------------- Meadow's own sample files
samples = sorted(glob.glob(os.path.join(os.environ.get("MEADOW_SAMPLES", "/home/claude/work/interop-samples"), "*.glb")))
for path in samples:
    fresh()
    try:
        r = MI.import_meadow(bpy.context, path)
        ext = r["extension"]
        msg = "%s: %d objects, roles %s" % (os.path.basename(path), len(r["objects"]), sorted(set(r["pieces"].values())))
        good = True
        if ext is not None:
            for p in ext["pieces"]:
                ob = r["nodes"].get(p["node"])
                good &= ob is not None
                if p["role"] == "cloth" and p["cloth"]["baked_morph_targets"] and ob is not None:
                    good &= ob.data.shape_keys is not None and len(MI.bake_shape_keys_of(ob.data.shape_keys)) > 0
                if p["role"] == "hair" and ob is not None and p["hair"]["guides"]["rest_points"] is not None:
                    hob = next((o for o in r["objects"] if o.type == 'CURVES' and o.parent == ob), None) or \
                        bpy.data.objects.get("%s Hair" % ob.name)
                    good &= hob is not None and len(hob.data.curves) == p["hair"]["guides"]["count"]
        for line in r["report"]:
            print("     ", line)
        ok(good, msg)
        name = os.path.basename(path)
        sc = bpy.context.scene
        d, b = MG.read_glb(path)
        W = MG.node_world_matrices(d)
        frames = MG.baked_frames(ext)
        probe = sorted({frames[0], frames[len(frames) // 2], frames[-1]})
        ok(sc.render.fps == ext["fps"] and sc.frame_start == ext["frame_start"] and sc.frame_end == ext["frame_end"],
           "%s: scene rate and range from the file" % name)
        want = {}
        for p in ext["pieces"]:
            ob = r["nodes"].get(p["node"])
            mi = d["nodes"][p["node"]].get("mesh")
            if p["role"] == "cloth" and p["cloth"]["baked_morph_targets"]:
                P, _T = MG.mesh_geometry(d, b, mi)
                D = MG.read_morph_bake(d, b, mi)
                g = next(g for g in sc.arc_flow_cloth.garments if g.obj == ob)
                pw = MG.read_accessor(d, b, p["cloth"]["pin_weights"]) if p["cloth"]["pin_weights"] is not None else None
                vg = ob.vertex_groups.get(g.pin_group)
                npins = sum(1 for v in ob.data.vertices for gg in v.groups if vg and gg.group == vg.index and gg.weight >= 0.5)
                ok(g.preset == MG.CLOTH_PRESETS.get(p["cloth"]["preset"], 'COTTON') and
                   (pw is None or npins == int((pw >= 0.5).sum())),
                   "%s: %s is a %s garment with %d pins" % (name, ob.name, g.preset, npins))
                for f in probe:
                    k = MG.sample_index(f, ext["frame_start"], ext["frame_step"], len(D))
                    want.setdefault(f, []).append(("cloth", ob, MG.yup_to_zup(MI._xform(W[p["node"]], P + D[k]))))
            if p["role"] == "hair":
                gg = p["hair"]["guides"]
                hob = next(o for o in r["objects"] if o.type == 'CURVES' and o.parent == ob) if any(
                    o.type == 'CURVES' and o.parent == ob for o in r["objects"]) else bpy.data.objects.get("%s Hair" % ob.name)
                hp = sc.arc_flow_hair
                sv = p["hair"].get("solver") or {}
                ok(hp.hair == hob and (not sv or abs(hp.damping - sv.get("damping", hp.damping)) < 1e-5)
                   and (not sv or abs(hp.collision_radius - sv.get("collision_radius", hp.collision_radius)) < 1e-6),
                   "%s: hair settings from hair.solver" % name)
                if gg["baked_points"] is not None:
                    B = MG.read_accessor(d, b, gg["baked_points"]).reshape(-1, gg["count"] * gg["points_per_guide"], 3)
                    for f in probe:
                        k = MG.sample_index(f, ext["frame_start"], ext["frame_step"], len(B))
                        want.setdefault(f, []).append(("hair", hob, MG.yup_to_zup(MI._xform(W[p["node"]], B[k]))))
        worst = 0.0
        states = {}
        for f in probe:
            sc.frame_set(f)
            for kind, ob, X in want.get(f, []):
                got = eval_world(ob) if kind == "cloth" else curves_world(ob)
                worst = max(worst, float(np.abs(got - X).max()))
                states[(f, ob.name)] = got.copy()
        ok(worst < 1e-4, "%s: frames %s play the file's bake (max err %.1e)" % (name, probe, worst))
        rt = os.path.join(tmpd, "rt_" + name)
        MI.export_meadow(bpy.context, rt)
        drt, brt = MG.read_glb(rt)
        xrt = MG.get_extension(drt)
        good = xrt is not None and xrt.get("units") == "meter" and xrt.get("up") == "+Y"
        for p0, p1 in zip(sorted(ext["pieces"], key=lambda q: q.get("name", "")), sorted(xrt["pieces"] if xrt else [], key=lambda q: q.get("name", ""))):
            good &= p0.get("name") == p1.get("name") and p0["role"] == p1["role"]
            if p0["role"] == "cloth":
                c0, c1 = p0["cloth"], p1["cloth"]
                good &= all(abs(c0[k] - c1[k]) < 1e-4 * max(1.0, abs(c0[k])) for k in ("stretch", "shear", "density", "drag", "lift"))
                good &= c1.get("morph_targets") == c0.get("morph_targets") and c1["pins"] == c0["pins"]
                prim = drt["meshes"][drt["nodes"][p1["node"]]["mesh"]]["primitives"][0]
                good &= prim["attributes"].get(MI.PIN_ATTR) == c1["pin_weights"]
            if p0["role"] == "hair":
                good &= abs(p1["hair"]["solver"]["damping"] - p0["hair"]["solver"]["damping"]) < 1e-5
                good &= p1["hair"]["guides"]["baked_frames"] == p0["hair"]["guides"]["baked_frames"]
        good &= xrt["environment"]["wind"]["on"] == ext["environment"]["wind"]["on"] and \
            xrt["environment"]["wind"]["seed"] == ext["environment"]["wind"]["seed"]
        ok(good, "%s: exports back with the extension (names, cloth extras, pins attribute, hair solver, wind)" % name)
        fresh()
        MI.import_meadow(bpy.context, rt)
        sc = bpy.context.scene
        worst = 0.0
        for (f, obname), X in states.items():
            sc.frame_set(f)
            ob = bpy.data.objects.get(obname)
            got = curves_world(ob) if ob.type == 'CURVES' else eval_world(ob)
            worst = max(worst, float(np.abs(got - X).max()))
        ok(states and worst < 1e-3, "%s: export + re-import plays the same frames (max err %.1e)" % (name, worst))
        os.remove(rt)
    except Exception as ex:
        import traceback
        traceback.print_exc()
        ok(False, "%s: %s" % (os.path.basename(path), ex))
if not samples:
    print("SKIP no Meadow Sculpt sample files found (set MEADOW_SAMPLES)")

arc_flow.unregister()
ok(not hasattr(bpy.ops.arcflow, "meadow_import") or 'meadow_import' not in dir(bpy.ops.arcflow), "unregister removes the operators")
print("\n%s: %d failure(s)" % ("OK" if not fails[0] else "FAILED", fails[0]))
sys.exit(1 if fails[0] else 0)
