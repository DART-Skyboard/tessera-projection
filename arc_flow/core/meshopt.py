"""Decoder for the glTF extension ``EXT_meshopt_compression`` (pure Python + NumPy, no bpy).

Written from the public specification (Khronos glTF repository,
``extensions/2.0/Vendor/EXT_meshopt_compression/README.md``, Appendix A bitstreams and
Appendix B filters): mode 0 attributes (version 0, header 0xA0), mode 1 triangles (0xE1),
mode 2 indices (0xD1), and the OCTAHEDRAL / QUATERNION / EXPONENTIAL filters.

``decompress(doc, binc)`` turns every compressed buffer view into plain data in buffer 0, so the
file reads with any glTF reader (Blender's importer needs its own meshopt library otherwise; the
``bpy`` module from PyPI ships without it).  Malformed data raises ``MeshoptError``.
"""
from __future__ import annotations

import numpy as np

EXT_NAME = "EXT_meshopt_compression"
EXT_NAME_KHR = "KHR_meshopt_compression"


class MeshoptError(ValueError):
    pass


# ============================================================================ mode 0: attributes

_UNZIG = np.array([(~(v >> 1)) & 0xFF if v & 1 else v >> 1 for v in range(256)], dtype=np.uint8)


def decode_attributes(src, count, stride):
    """Mode 0: ``count`` elements of ``stride`` bytes.  Returns bytes."""
    src = bytes(src)
    if not (4 <= stride <= 256) or stride % 4:
        raise MeshoptError("byteStride %d is not allowed for attributes" % stride)
    if not src or src[0] != 0xA0:
        raise MeshoptError("unsupported attribute stream version (0x%02x)" % (src[0] if src else 0))
    tail = max(stride, 32)
    if len(src) < 1 + tail:
        raise MeshoptError("attribute data is too short")
    body_end = len(src) - tail
    prev = np.frombuffer(src[len(src) - stride:], dtype=np.uint8).copy()
    out = np.zeros((count, stride), dtype=np.uint8)
    at = 1
    max_block = min((8192 // stride) & ~15, 256)
    start = 0
    while start < count:
        n = min(count - start, max_block)
        groups = (n + 15) // 16
        hlen = (groups + 3) // 4
        for k in range(stride):
            if at + hlen > body_end:
                raise MeshoptError("attribute data ends early")
            header = src[at:at + hlen]
            at += hlen
            deltas = np.zeros(groups * 16, dtype=np.uint8)
            for g in range(groups):
                mode = (header[g // 4] >> ((g % 4) * 2)) & 3
                if mode == 0:
                    continue
                if mode == 3:
                    if at + 16 > body_end:
                        raise MeshoptError("attribute data ends early")
                    deltas[g * 16:g * 16 + 16] = np.frombuffer(src, np.uint8, 16, at)
                    at += 16
                    continue
                bits = 2 if mode == 1 else 4
                sentinel = (1 << bits) - 1
                per = 8 // bits
                packed = 16 * bits // 8
                if at + packed > body_end:
                    raise MeshoptError("attribute data ends early")
                pb = np.frombuffer(src, np.uint8, packed, at).astype(np.uint16)
                at += packed
                shifts = np.array([8 - bits * (i + 1) for i in range(per)], dtype=np.uint16)
                d = ((pb[:, None] >> shifts[None, :]) & sentinel).astype(np.uint8).ravel()
                for i in np.nonzero(d == sentinel)[0]:
                    if at >= body_end:
                        raise MeshoptError("attribute data ends early")
                    d[i] = src[at]
                    at += 1
                deltas[g * 16:g * 16 + 16] = d
            vals = (int(prev[k]) + np.cumsum(_UNZIG[deltas[:n]].astype(np.int64))) & 0xFF
            out[start:start + n, k] = vals.astype(np.uint8)
            prev[k] = vals[-1] if n else prev[k]
        start += n
    if at != body_end:
        raise MeshoptError("attribute data has the wrong length")
    return out.tobytes()


# ============================================================================ mode 1: triangles

def _varint(src, at):
    v, shift = 0, 0
    while shift < 35:
        if at >= len(src):
            raise MeshoptError("data ends early")
        b = src[at]
        at += 1
        v |= (b & 0x7F) << shift
        if not b & 0x80:
            return v, at
        shift += 7
    raise MeshoptError("bad varint")


def _unzig32(v):
    return ((~(v >> 1)) & 0xFFFFFFFF) if v & 1 else v >> 1


def decode_triangles(src, index_count):
    """Mode 1: a triangle list of ``index_count`` indices.  Returns a uint32 array."""
    src = bytes(src)
    if not src or src[0] != 0xE1:
        raise MeshoptError("unsupported triangle stream version")
    if index_count % 3:
        raise MeshoptError("triangle index count is not a multiple of 3")
    tri_count = index_count // 3
    if len(src) < 1 + tri_count + 16:
        raise MeshoptError("triangle data is too short")
    data_end = len(src) - 16
    aux = src[data_end:]
    data = src[:data_end]
    at = 1 + tri_count
    nxt = last = 0
    edges = [(0, 0)] * 16
    eo = 0
    verts = [0] * 16
    vo = 0
    out = np.empty(index_count, dtype=np.uint32)
    M = 0xFFFFFFFF
    for t in range(tri_count):
        code = src[1 + t]
        hi, lo = code >> 4, code & 15
        if hi < 15:
            x, y = edges[(eo + 15 - hi) & 15]
            push_v = True
            if lo == 0:
                z = nxt
                nxt = (nxt + 1) & M
            elif lo in (0xD, 0xE):
                last = (last - 1) & M if lo == 0xD else (last + 1) & M
                z = last
            elif lo == 0xF:
                v, at = _varint(data, at)
                last = (last + _unzig32(v)) & M
                z = last
            else:
                push_v = False
                z = verts[(vo + 15 - lo) & 15]
            a, b, c = x, y, z
            edges[eo] = (c, b)
            eo = (eo + 1) & 15
            edges[eo] = (a, c)
            eo = (eo + 1) & 15
            if push_v:
                verts[vo] = c
                vo = (vo + 1) & 15
        else:
            if lo < 14:
                zz, ww, first_next = aux[lo] >> 4, aux[lo] & 15, True
            else:
                if at >= len(data):
                    raise MeshoptError("triangle data ends early")
                zw = data[at]
                at += 1
                if zw == 0:
                    nxt = 0
                zz, ww, first_next = zw >> 4, zw & 15, lo == 0xE
            if first_next:
                a = nxt
                nxt = (nxt + 1) & M
            else:
                v, at = _varint(data, at)
                last = (last + _unzig32(v)) & M
                a = last

            def read(q):
                nonlocal nxt, last, at
                if q == 0:
                    r = nxt
                    nxt = (nxt + 1) & M
                    return r
                if q == 15 and lo >= 14:
                    v, at = _varint(data, at)
                    last = (last + _unzig32(v)) & M
                    return last
                return verts[(vo + 16 - q) & 15]

            b = read(zz)
            c = read(ww)
            for e in ((b, a), (c, b), (a, c)):
                edges[eo] = e
                eo = (eo + 1) & 15
            verts[vo] = a
            vo = (vo + 1) & 15
            if zz == 0 or (zz == 15 and lo >= 14):
                verts[vo] = b
                vo = (vo + 1) & 15
            if ww == 0 or (ww == 15 and lo >= 14):
                verts[vo] = c
                vo = (vo + 1) & 15
        out[3 * t:3 * t + 3] = (a, b, c)
    if at != data_end:
        raise MeshoptError("triangle data has the wrong length")
    return out


# ============================================================================ mode 2: indices

def decode_indices(src, count):
    src = bytes(src)
    if not src or src[0] != 0xD1:
        raise MeshoptError("unsupported index stream version")
    if len(src) < 5:
        raise MeshoptError("index data is too short")
    data = src[:-4]
    at = 1
    last = [0, 0]
    out = np.empty(count, dtype=np.uint32)
    for i in range(count):
        v, at = _varint(data, at)
        base = v & 1
        delta = ((~(v >> 2)) & 0xFFFFFFFF) if v & 2 else v >> 2
        last[base] = (last[base] + delta) & 0xFFFFFFFF
        out[i] = last[base]
    if at != len(data):
        raise MeshoptError("index data has the wrong length")
    return out


# ============================================================================ filters (Appendix B)

def apply_filter(raw, stride, filt):
    filt = filt or "NONE"
    if filt == "NONE":
        return raw
    if filt == "OCTAHEDRAL" and stride in (4, 8):
        wide = stride == 8
        a = np.frombuffer(raw, dtype='<i2' if wide else 'i1').reshape(-1, 4).astype(np.float64)
        one = a[:, 2]
        ok = one != 0
        x = np.where(ok, a[:, 0] / np.where(ok, one, 1), 0)
        y = np.where(ok, a[:, 1] / np.where(ok, one, 1), 0)
        z = 1.0 - np.abs(x) - np.abs(y)
        t = np.minimum(z, 0.0)
        x = x - np.copysign(t, x)
        y = y - np.copysign(t, y)
        ln = np.maximum(np.sqrt(x * x + y * y + z * z), 1e-30)
        mx = 32767.0 if wide else 127.0
        o = a.copy()
        o[ok, 0] = np.round(x / ln * mx)[ok]
        o[ok, 1] = np.round(y / ln * mx)[ok]
        o[ok, 2] = np.round(z / ln * mx)[ok]
        return o.astype('<i2' if wide else 'i1').tobytes()
    if filt == "QUATERNION" and stride == 8:
        g = np.frombuffer(raw, dtype='<i2').reshape(-1, 4).astype(np.int64)
        rng = 1.0 / np.sqrt(2.0)
        one = (g[:, 3] | 3).astype(np.float64)
        x, y, z = (g[:, i] / one * rng for i in range(3))
        w = np.sqrt(np.maximum(1.0 - x * x - y * y - z * z, 0.0))
        m = (g[:, 3] & 3).astype(np.int64)
        o = np.zeros_like(g)
        r = np.arange(len(g))
        o[r, (m + 1) % 4] = np.round(x * 32767)
        o[r, (m + 2) % 4] = np.round(y * 32767)
        o[r, (m + 3) % 4] = np.round(z * 32767)
        o[r, m] = np.round(w * 32767)
        return o.astype('<i2').tobytes()
    if filt == "EXPONENTIAL" and stride % 4 == 0:
        v = np.frombuffer(raw, dtype='<i4').astype(np.int64)
        e = v >> 24
        m = ((v << 8) & 0xFFFFFFFF)
        m = np.where(m >= 2 ** 31, m - 2 ** 32, m) >> 8
        return (m.astype(np.float64) * np.power(2.0, e)).astype('<f4').tobytes()
    raise MeshoptError("filter %s with byteStride %d is not supported" % (filt, stride))


# ============================================================================ document

def uses_meshopt(doc):
    return any((bv.get("extensions") or {}).get(EXT_NAME) or (bv.get("extensions") or {}).get(EXT_NAME_KHR)
               for bv in doc.get("bufferViews") or [])


def decompress(doc, binc):
    """(doc, bin) with every meshopt buffer view decoded into buffer 0.  The input is not changed."""
    import copy
    if not uses_meshopt(doc):
        return doc, binc
    doc = copy.deepcopy(doc)
    out = bytearray(binc or b"")
    for i, bv in enumerate(doc["bufferViews"]):
        exts = bv.get("extensions") or {}
        ex = exts.get(EXT_NAME) or exts.get(EXT_NAME_KHR)
        if not ex:
            continue
        if int(ex.get("buffer", 0)) != 0:
            raise MeshoptError("bufferView %d: compressed data outside the GLB buffer" % i)
        off = int(ex.get("byteOffset", 0))
        src = bytes(binc[off:off + int(ex["byteLength"])])
        count, stride = int(ex["count"]), int(ex["byteStride"])
        mode = ex.get("mode", "ATTRIBUTES")
        try:
            if mode == "ATTRIBUTES":
                raw = apply_filter(decode_attributes(src, count, stride), stride, ex.get("filter"))
            elif mode in ("TRIANGLES", "INDICES"):
                idx = decode_triangles(src, count) if mode == "TRIANGLES" else decode_indices(src, count)
                raw = idx.astype({2: '<u2', 4: '<u4'}[stride]).tobytes()
            else:
                raise MeshoptError("unknown mode %s" % mode)
        except KeyError:
            raise MeshoptError("bufferView %d: index stride %d is not supported" % (i, stride))
        except MeshoptError as e:
            raise MeshoptError("bufferView %d: %s" % (i, e))
        out += b'\0' * ((-len(out)) % 4)
        nbv = {"buffer": 0, "byteOffset": len(out), "byteLength": len(raw)}
        if "byteStride" in bv:
            nbv["byteStride"] = bv["byteStride"]
        if "target" in bv:
            nbv["target"] = bv["target"]
        if "name" in bv:
            nbv["name"] = bv["name"]
        out += raw
        doc["bufferViews"][i] = nbv
    out += b'\0' * ((-len(out)) % 4)
    used = {bv.get("buffer", 0) for bv in doc["bufferViews"]}
    if used <= {0}:
        doc["buffers"] = [doc["buffers"][0]]
    doc["buffers"][0]["byteLength"] = len(out)
    for key in ("extensionsUsed", "extensionsRequired"):
        lst = [e for e in doc.get(key) or [] if e not in (EXT_NAME, EXT_NAME_KHR)]
        if lst:
            doc[key] = lst
        else:
            doc.pop(key, None)
    return doc, bytes(out)
