"""Meadow Sculpt interchange: pure-Python tests of the GLB container, the MEADOW_tessera_physics
extension and the Meadow <-> Tessera mapping (no Blender needed).

    python3 tests/test_meadow_gltf.py
"""
import glob
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'arc_flow'))
sys.path.insert(0, HERE)
from core import meadow_gltf as MG  # noqa: E402
import meadow_samples  # noqa: E402

fails = [0]


def ok(c, msg):
    print(("PASS " if c else "FAIL ") + msg, flush=True)
    if not c:
        fails[0] += 1


# ----------------------------------------------------------------------------- container
data, truth = meadow_samples.build()
ok(data[:4] == b'glTF' and struct.unpack_from('<I', data, 8)[0] == len(data), "sample GLB header and length")
ok(len(data) % 4 == 0, "GLB length is 4-byte aligned")
jlen, jtype = struct.unpack_from('<II', data, 12)
ok(jtype == MG.CHUNK_JSON and jlen % 4 == 0, "JSON chunk first, padded to 4")
blen, btype = struct.unpack_from('<II', data, 20 + jlen)
ok(btype == MG.CHUNK_BIN and blen % 4 == 0, "BIN chunk second, padded to 4")
doc, binc = MG.read_glb(data)
ok(doc["buffers"][0]["byteLength"] == len(binc), "buffer 0 byteLength equals the BIN chunk")
ok(MG.EXT in doc["extensionsUsed"] and MG.EXT not in (doc.get("extensionsRequired") or []),
   "extension is in extensionsUsed and not required")
for i, bv in enumerate(doc["bufferViews"]):
    if bv["byteOffset"] % 4:
        ok(False, "bufferView %d aligned" % i)
        break
else:
    ok(True, "every bufferView starts on a 4-byte boundary")

# round trip: rewrite unchanged, then append data
again = MG.write_glb(*MG.read_glb(data))
ok(MG.read_glb(again)[0] == doc and MG.read_glb(again)[1] == binc, "read -> write -> read is lossless")
d2 = json.loads(json.dumps(doc))
bb = MG.BinBuilder(d2, binc)
extra = np.arange(7, dtype=np.float32)          # 28 bytes: forces padding before the next view
i1 = bb.accessor(extra, "SCALAR")
i2 = bb.accessor(np.arange(9, dtype=np.uint32).reshape(3, 3), "VEC3")
d2, b2 = bb.finish()
blob = MG.write_glb(d2, b2)
d3, b3 = MG.read_glb(blob)
ok(np.array_equal(MG.read_accessor(d3, b3, i1), extra), "appended float accessor reads back")
ok(np.array_equal(MG.read_accessor(d3, b3, i2), np.arange(9).reshape(3, 3)), "appended uint32 VEC3 reads back")
ok(d3["bufferViews"][d3["accessors"][i2]["bufferView"]]["byteOffset"] % 4 == 0, "appended view is aligned")
ok(np.array_equal(MG.read_accessor(d3, b3, 0), MG.read_accessor(doc, binc, 0)), "existing accessors are untouched")

# strided and normalized accessors
d4 = {"bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 16, "byteStride": 8}],
      "accessors": [{"bufferView": 0, "componentType": 5122, "count": 2, "type": "VEC3", "normalized": True}]}
raw = struct.pack('<hhhhhhhh', 32767, 0, -32767, 0, 0, 32767, 0, 0)
A = MG.read_accessor(d4, raw, 0)
ok(np.allclose(A, [[1, 0, -1], [0, 1, 0]]), "strided normalized SHORT accessor decodes")

# ----------------------------------------------------------------------------- extension
ext = MG.normalize(MG.get_extension(doc))
ok(ext["version"] == 1 and ext["fps"] == 30 and ext["frame_start"] == 1 and ext["frame_end"] == 12, "header fields")
ok(ext["environment"]["wind"]["seed"] == 7 and ext["environment"]["substeps"] == 3, "environment fields kept")
roles = {p["role"] for p in ext["pieces"]}
ok(roles == {"collider", "cloth", "hair"}, "piece roles parsed")
bad = MG.normalize({"version": 1, "fps": -3, "environment": {"wind": {"speed": "x"}, "quality": 7},
                    "pieces": [{"node": 0, "role": "dragon"}, {"role": "cloth"}, {"node": 1, "role": "cloth"}]})
ok(bad["fps"] == 30 and bad["environment"]["wind"]["speed"] == 0.0 and bad["environment"]["quality"] == "high",
   "out-of-range values fall back to defaults")
ok([p["role"] for p in bad["pieces"]] == ["none", "cloth"] and bad["pieces"][1]["cloth"]["preset"] == "cotton",
   "unknown roles become none, pieces without a node are dropped, cloth gets defaults")
try:
    MG.normalize({"version": 99})
    ok(False, "newer extension version is rejected")
except MG.GLBError:
    ok(True, "newer extension version is rejected")

# hair guides
hp = next(p for p in ext["pieces"] if p["role"] == "hair")
g = hp["hair"]["guides"]
rest = MG.read_accessor(doc, binc, g["rest_points"])
ok(np.allclose(rest, truth["rest"], atol=1e-6), "rest_points read back")
faces = MG.read_accessor(doc, binc, g["root_face"])
bary = MG.read_accessor(doc, binc, g["root_bary"])
mi = doc["nodes"][hp["node"]]["mesh"]
P, T = MG.mesh_geometry(doc, binc, mi)
roots = MG.bary_points(P, T, faces, bary)
ok(np.allclose(roots, rest[::g["points_per_guide"]], atol=1e-6), "root_face + root_bary reproduce the guide roots")
f2, b2_, dist = MG.closest_on_triangles(roots, P, T)
ok(np.all(dist < 1e-6) and np.allclose(MG.bary_points(P, T, f2, b2_), roots, atol=1e-6),
   "closest_on_triangles finds the root back on the surface")
off_pts = roots + 0.05 * roots / np.linalg.norm(roots, axis=1, keepdims=True)
fo, bo, do_ = MG.closest_on_triangles(off_pts, P, T)
ok(np.all(bo >= -1e-9) and np.all(bo.sum(1) <= 1 + 1e-9) and np.all(do_ > 0.01), "closest point bary stays inside the triangle")
baked = MG.read_accessor(doc, binc, g["baked_points"]).reshape(-1, g["count"] * g["points_per_guide"], 3)
ok(baked.shape[0] == len(truth["frames"]) and np.allclose(baked, truth["baked"]), "baked_points: frames x N x P")

# cloth
cp = next(p for p in ext["pieces"] if p["role"] == "cloth")
pw = MG.read_accessor(doc, binc, cp["cloth"]["pin_weights"])
ok(np.array_equal(pw, truth["pins"]), "pin_weights read back")
D = MG.read_morph_bake(doc, binc, doc["nodes"][cp["node"]]["mesh"])
ok(D is not None and np.allclose(D, truth["cloth_deltas"], atol=1e-6), "morph-target bake reads back")
anim = doc["animations"][0]
s = anim["samplers"][0]
ok(s["interpolation"] == "STEP" and anim["channels"][0]["target"]["path"] == "weights", "STEP weights animation")
times = MG.read_accessor(doc, binc, s["input"])
ok(np.allclose(times, (np.array(truth["frames"]) - 1) / 30.0), "sample k at time (frame_k - start) / fps")
W = MG.read_accessor(doc, binc, s["output"]).reshape(len(times), -1)
ok(np.allclose(W, np.eye(len(times))), "weight k = 1 at sample k, others 0")

# ----------------------------------------------------------------------------- mapping
v = np.array([[1.0, 2.0, 3.0], [-4.0, 5.0, -6.0]])
ok(np.allclose(MG.yup_to_zup(v), [[1, -3, 2], [-4, 6, 5]]), "Y-up -> Z-up is (x, -z, y)")
ok(np.allclose(MG.zup_to_yup(MG.yup_to_zup(v)), v), "Z-up -> Y-up inverts it")
ok(np.allclose(MG.yup_to_zup([0, -9.81, 0]), [0, 0, -9.81]), "glTF gravity maps to Blender -Z")
t = MG.env_to_tessera(ext["environment"])
ok(np.allclose(t["gravity"], [0, 0, -9.81]) and np.allclose(t["wind"], [0, -3.5, 0]), "environment gravity / wind to Z-up")
ok(abs(t["gust_amplitude"] - 1.4) < 1e-9 and t["ground"] and abs(t["ground_z"] + 0.2) < 1e-9, "gust amplitude and floor")
back = MG.env_from_tessera(t["gravity"], t["wind"], t["ground"], t["ground_z"], t["quality"], t["substeps"],
                           extra=ext["environment"])
ok(np.allclose(back["gravity"], ext["environment"]["gravity"]) and np.allclose(back["wind"]["direction"], [0, 0, 1])
   and abs(back["wind"]["speed"] - 3.5) < 1e-9 and back["wind"]["seed"] == 7 and back["wind"]["turbulence"] == 0.3,
   "environment round trip keeps Meadow-only fields (seed, turbulence)")
off_env = MG.env_to_tessera(MG.normalize({"environment": {"gravity_on": False}})["environment"])
ok(np.allclose(off_env["gravity"], 0), "gravity_on false -> zero gravity")
c = MG.cloth_to_tessera(cp["cloth"])
ok(c["preset"] == 'DENIM' and c["follow_preset"] and c["self_collision"], "denim preset maps and follows the preset")
c2 = MG.cloth_to_tessera({"preset": "silk", "stretch": 5.0e4, "bend": 0, "thickness": 0, "friction": 0})
ok(c2["preset"] == 'SILK' and not c2["follow_preset"] and c2["values"]["stretch"] == 5.0e4
   and c2["values"]["bend"] == 12.0, "custom stretch overrides, zero means 'from preset'")
cb = MG.cloth_from_tessera('SILK', False, dict(MG.PRESET_VALUES['SILK'], stretch=5.0e4), False)
ok(cb["preset"] == "custom" and cb["stretch"] == 5.0e4 and cb["shear"] == 9.0e3, "edited preset values export as custom")
cc = MG.cloth_from_tessera('CAPE', True, {}, True)
ok(cc["preset"] == "cape" and all(k in cc for k in MG.CLOTH_FIELDS), "untouched preset exports by name with every field")
c3 = MG.cloth_to_tessera({"preset": "denim", "stretch": 8e4, "bend": 180, "shear": 35000, "density": 0.42,
                          "damping": 0.24, "drag": 0.9, "lift": 0.22, "friction": 0.35, "thickness": 0.0})
ok(c3["follow_preset"] and c3["values"]["thickness"] == 0.004, "Meadow's real preset values (thickness 0 = auto) follow the preset")
hs = MG.hair_to_tessera(MG.normalize({"pieces": [{"node": 0, "role": "hair", "hair": {"stiffness": 0.12, "solver": {
    "damping": 0.96, "rest_shape": 0.0076, "substeps": 2.0, "collision_radius": 0.0066}}}]})["pieces"][0]["hair"])
ok(abs(hs["damping"] - 0.96) < 1e-9 and abs(hs["rest_shape"] - 0.0076) < 1e-9 and hs["substeps"] == 2
   and abs(hs["collision_radius"] - 0.0066) < 1e-9, "hair.solver values win over the role-derived ones")
woff = MG.env_to_tessera(MG.normalize({"environment": {"wind": {"on": False, "speed": 5, "direction": [1, 0, 0]}}})["environment"])
ok(np.allclose(woff["wind"], 0) and woff["gust_amplitude"] == 0, "wind.on false -> no wind")
h = MG.hair_to_tessera(hp["hair"])
hb = MG.hair_from_tessera(h["rest_shape"], h["damping"], h["wind_drag"], h["collisions"])
ok(all(abs(hb[k] - hp["hair"][k]) < 1e-9 for k in ("stiffness", "damping", "wind_response")), "hair settings round trip")
w = MG.pins_above(np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0]], float), [0, 1, 0], 0.75)
ok(np.array_equal(w, [0, 0, 1]), "pins above a height fraction (Meadow rule)")
ok(MG.frame_step_for(100, 10) == 1 and MG.frame_step_for(1000, 1_000_000) == 15, "frame_step keeps bakes under 256 MB")
ok([MG.sample_index(f, 1, 2, 4) for f in (0, 1, 2, 3, 7, 50)] == [0, 0, 0, 1, 3, 3], "sample index holds before / after")
ok(MG.baked_frames({"frame_start": 1, "frame_end": 9, "frame_step": 4}) == [1, 5, 9], "baked frame list")
S = MG.resample_strands(np.array([[0, 0, 0], [0, 0, 1], [0, 0, 3]], float), [0, 3], 4)
ok(np.allclose(S[:, 2], [0, 1, 2, 3]), "strand resampling by arc length")

# meshopt decoder: hand-made streams (the real Meadow files are checked below)
from core import meshopt as MO  # noqa: E402
# 16 elements of 4 bytes, every group mode 0 (no change): all elements equal the baseline
stream = bytes([0xA0]) + bytes([0x00]) * 4 + bytes(28) + bytes([1, 2, 3, 4])
ok(MO.decode_attributes(stream, 16, 4) == bytes([1, 2, 3, 4]) * 16, "meshopt attributes: constant stream")
# byte 0 in 8-bit mode (3) with deltas +1 each (zigzag 2): 1+1, 1+2, ...
body = bytes([0xA0, 0x03]) + bytes([2] * 16) + bytes([0x00]) * 3
dec = MO.decode_attributes(body + bytes(28) + bytes([1, 2, 3, 4]), 16, 4)
ok([dec[i * 4] for i in range(16)] == list(range(2, 18)) and dec[1] == 2, "meshopt attributes: raw 8-bit deltas")
# 2-bit mode: deltas 0,1(+-),... packed most significant first; sentinel 3 takes an extra byte
body = bytes([0xA0, 0x01]) + bytes([0b00100000, 0, 0, 0b00000011]) + bytes([4]) + bytes([0x00]) * 3
dec = MO.decode_attributes(body + bytes(28) + bytes([10, 0, 0, 0]), 16, 4)
ok([dec[i * 4] for i in range(16)] == [10, 11] + [11] * 13 + [13], "meshopt attributes: 2-bit groups with a sentinel")
try:
    MO.decode_attributes(stream[:-5], 16, 4)
    ok(False, "truncated meshopt data raises")
except MO.MeshoptError:
    ok(True, "truncated meshopt data raises")
v = np.array([(-2 & 0xFF) << 24 | 12], dtype='<u4').tobytes()
ok(np.frombuffer(MO.apply_filter(v, 4, "EXPONENTIAL"), '<f4')[0] == 3.0, "meshopt EXPONENTIAL filter")
q = MO.apply_filter(np.array([0, 0, 127, 0], 'i1').tobytes(), 4, "OCTAHEDRAL")
ok(list(np.frombuffer(q, 'i1')[:3]) == [0, 0, 127], "meshopt OCTAHEDRAL filter: +Z")

# ----------------------------------------------------------------------------- Meadow's own samples, when present
samples = sorted(glob.glob(os.path.join(os.environ.get("MEADOW_SAMPLES", "/home/claude/work/interop-samples"), "*.glb")))
for path in samples:
    try:
        d, b = MG.read_glb(path)
        e = MG.get_extension(d)
        if e is None:
            ok(True, "%s: plain glTF (no extension)" % os.path.basename(path))
            continue
        n = MG.normalize(e)
        for p in n["pieces"]:
            if p["role"] == "hair":
                gg = p["hair"]["guides"]
                R = MG.read_accessor(d, b, gg["rest_points"])
                assert len(R) == gg["count"] * gg["points_per_guide"]
            if p["role"] == "cloth" and p["cloth"]["pin_weights"] is not None:
                Pm, _ = MG.mesh_geometry(d, b, d["nodes"][p["node"]]["mesh"])
                assert len(MG.read_accessor(d, b, p["cloth"]["pin_weights"])) == len(Pm)
            if p["role"] == "cloth" and p["cloth"]["baked_morph_targets"]:
                Dm = MG.read_morph_bake(d, b, d["nodes"][p["node"]]["mesh"])
                assert Dm is not None and np.abs(Dm[0]).max() < 1e-6, "sample 0 is the rest pose"
            if p["role"] == "hair" and p["hair"]["guides"]["baked_points"] is not None:
                gg = p["hair"]["guides"]
                Bk = MG.read_accessor(d, b, gg["baked_points"]).reshape(-1, gg["count"] * gg["points_per_guide"], 3)
                assert np.allclose(Bk[0], MG.read_accessor(d, b, gg["rest_points"]), atol=1e-5), "baked sample 0 = rest"
                assert len(Bk) == len(MG.baked_frames(n)), "one hair sample per baked frame"
        ok(True, "%s: Meadow sample parses (%d pieces)" % (os.path.basename(path), len(n["pieces"])))
        # compressed variants decode to the same meshes: positions vs the plain file, and
        # meshopt triangles exactly vs the quantized file (same grid, possibly rotated corners)
        if "_meshopt" in path or "_quantized" in path:
            ref = path.replace("_meshopt", "_quantized") if "_meshopt" in path else path.replace("_quantized", "")
            plain = path.replace("_meshopt", "").replace("_quantized", "")
            if os.path.exists(ref) and os.path.exists(plain):
                dr, br = MG.read_glb(ref)
                dp, bp = MG.read_glb(plain)
                W, Wp = MG.node_world_matrices(d), MG.node_world_matrices(dp)
                worst, tri_diff = 0.0, 0
                for i, nd in enumerate(d["nodes"]):
                    if "mesh" not in nd:
                        continue
                    Pa, Ta = MG.mesh_geometry(d, b, nd["mesh"])
                    Pb, _Tb = MG.mesh_geometry(dp, bp, dp["nodes"][i]["mesh"])
                    Wa = Pa @ W[i][:3, :3].T + W[i][:3, 3]
                    Wb = Pb @ Wp[i][:3, :3].T + Wp[i][:3, 3]
                    worst = max(worst, float(np.abs(np.sort(Wa, axis=0) - np.sort(Wb, axis=0)).max()))
                    if "_meshopt" in path:
                        Pr, Tr = MG.mesh_geometry(dr, br, dr["nodes"][i]["mesh"])

                        def tris(P, T):
                            out = set()
                            for t in T:
                                c = [tuple(P[k]) for k in t]
                                r = min(range(3), key=lambda j: c[j])
                                out.add(tuple(c[r:] + c[:r]))
                            return out
                        tri_diff += len(tris(Pa, Ta) ^ tris(Pr, Tr))
                ok(worst < 5e-3 and tri_diff == 0, "%s: decodes to the same meshes (positions %.1e from %s%s)"
                   % (os.path.basename(path), worst, os.path.basename(plain),
                      ", triangles exact vs " + os.path.basename(ref) if "_meshopt" in path else ""))
    except Exception as ex:
        ok(False, "%s: %s" % (os.path.basename(path), ex))
if not samples:
    print("SKIP no Meadow Sculpt samples found (set MEADOW_SAMPLES to a folder of .glb files)")

print("\n%s: %d failure(s)" % ("OK" if not fails[0] else "FAILED", fails[0]))
sys.exit(1 if fails[0] else 0)
