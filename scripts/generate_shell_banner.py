#!/usr/bin/env python3
"""Genera assets/lucas-himelfarb-shell.svg: homenaje pixel art a la apertura de Ghost in the Shell (1995).

Uso:
    pip install pillow numpy
    python3 scripts/generate_shell_banner.py

Entrada: assets/avatar-cutout.png (avatar con el fondo removido, RGBA).
La ciudad y la figura se calculan en 3D (trazado de rayos en numpy) y se bajan a pixel art; el camuflaje
refracta de verdad lo que tiene detrás. El resultado es un SVG con PNG y WebP incrustados y animación CSS.
"""
import base64
import io
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
W, H = 320, 128                                          # unidades de escena
OUT_W, OUT_H = 800, 320
R = 4                                                    # píxeles por unidad
T = 26                                                   # duración del ciclo, en segundos
css, body, defs = ["image{image-rendering:pixelated}"], [], []
F32 = np.float32

# ============================================================ utilidades raster
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16) - .5


def noise(w, h, gw, gh, seed):
    r = np.random.default_rng(seed).random((max(2, gh), max(2, gw)))
    return np.asarray(Image.fromarray(r.astype(F32), "F").resize((w, h), Image.BICUBIC), float)


def fbm(w, h, seed, base=6, octaves=4):
    out, amp, tot = np.zeros((h, w)), 1., 0.
    for o in range(octaves):
        out += amp * noise(w, h, base * 2 ** o, base * 2 ** o * h // w, seed + o); tot += amp; amp *= .5
    return out / tot


def blur(a, r):
    """Desenfoque gaussiano, radio en píxeles; los radios grandes se calculan en chico."""
    if a.ndim == 3:
        return np.dstack([blur(a[..., i], r) for i in range(a.shape[2])])
    h, w = a.shape; f = max(1, int(r / 3)); im = Image.fromarray(a.astype(F32), "F")
    if f > 1:
        im = im.resize((max(1, w // f), max(1, h // f)), Image.BOX)
    k = r / f; x = np.arange(-int(3 * k) - 1, int(3 * k) + 2); g = np.exp(-(x / k) ** 2 / 2); g /= g.sum(); p = len(x) // 2; b = np.asarray(im, float)
    b = np.pad(b, p, "edge"); b = sum(gi * b[i:b.shape[0] - 2 * p + i] for i, gi in enumerate(g)); b = sum(gi * b[:, i:b.shape[1] - 2 * p + i] for i, gi in enumerate(g))
    return np.asarray(Image.fromarray(b.astype(F32), "F").resize((w, h), Image.BICUBIC), float) if f > 1 else b


def lerp(a, b, t):
    return a + (b - a) * t


def smooth(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def posterize(rgb, colors, strength=5):
    h, w, _ = rgb.shape; b = np.tile(BAYER, (h // 4 + 1, w // 4 + 1))[:h, :w]
    x = np.clip(rgb + b[..., None] * strength, 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(x, "RGB").quantize(colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB"), float)


def rgba(rgb, alpha):
    return np.dstack([np.clip(rgb, 0, 255), np.clip(alpha, 0, 255)]).astype(np.uint8)


def png(im):
    """PNG con paleta si los colores (con su alfa) entran en 256: mucho más liviano y sin pérdida."""
    def save(i, **k):
        b = io.BytesIO(); i.save(b, "PNG", optimize=True, **k); return b.getvalue()
    a = np.asarray(im).copy(); a[a[..., 3] == 0] = 0; best = save(Image.fromarray(a, "RGBA"))
    cols, idx = np.unique(a.reshape(-1, 4), axis=0, return_inverse=True)
    if len(cols) <= 256:
        o = np.argsort(cols[:, 3], kind="stable"); rank = np.empty(len(o), int); rank[o] = np.arange(len(o)); cols = cols[o]
        p = Image.fromarray(rank[idx].reshape(a.shape[:2]).astype(np.uint8), "P"); p.putpalette(cols[:, :3].tobytes())
        best = min(best, save(p, transparency=bytes(cols[:, 3].tolist())), key=len)
    return best


def image(a, x=0., y=0., res=R, attrs=""):
    """Incrusta un RGBA recortado a lo visible; x, y en unidades de escena."""
    a = np.asarray(a, np.uint8); ys, xs = np.nonzero(a[..., 3])
    if not len(xs):
        return ""
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    uri = base64.b64encode(png(Image.fromarray(a[y0:y1, x0:x1], "RGBA"))).decode()
    return (f'<image x="{x + x0 / res:g}" y="{y + y0 / res:g}" width="{(x1 - x0) / res:g}" height="{(y1 - y0) / res:g}" '
            f'preserveAspectRatio="none" href="data:image/png;base64,{uri}"{attrs}/>')


def photo(rgb, x=0., y=0., alpha=None, q=68):
    """Fondos con mucho detalle: WebP, que pesa la cuarta parte que un PNG."""
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB"); b = io.BytesIO()
    if alpha is not None:
        im.putalpha(Image.fromarray((alpha * 255).astype(np.uint8)))
    im.save(b, "WEBP", quality=q, method=6); h, w = rgb.shape[:2]
    return (f'<image x="{x:g}" y="{y:g}" width="{w / R:g}" height="{h / R:g}" preserveAspectRatio="none" '
            f'href="data:image/webp;base64,{base64.b64encode(b.getvalue()).decode()}"/>')


uid = [0]


def during(t0, t1, svg, fade=0.):
    """Muestra svg sólo entre t0 y t1 del ciclo."""
    uid[0] += 1; k = f"s{uid[0]}"; p = lambda t: f"{max(0, min(100, t / T * 100)):.3f}%"
    if fade:
        css.append(f"@keyframes {k}{{0%,{p(t0)}{{opacity:0}}{p(t0 + fade)},{p(t1 - fade)}{{opacity:1}}{p(t1)},100%{{opacity:0}}}}"); tm = "linear"
    else:
        a = f"0%{{opacity:0}}{p(t0)}{{opacity:1}}" if t0 > 0 else "0%{opacity:1}"
        css.append(f"@keyframes {k}{{{a}{p(t1)}{{opacity:0}}100%{{opacity:0}}}}"); tm = "steps(1)"
    return f'<g opacity="0" style="animation:{k} {T}s infinite {tm}">{svg}</g>'


def frames(t0, t1, svgs):
    dt = (t1 - t0) / len(svgs)
    return "".join(during(t0 + i * dt, t0 + (i + 1) * dt, s) for i, s in enumerate(svgs) if s)


# ============================================================ ciudad: cajas y rayos
TAB = np.random.default_rng(1995).random((4096, 8)).astype(F32)


def rnd(k, *ij):
    """Azar fijo por celda."""
    n = np.zeros(np.shape(ij[0]), np.int64)
    for i, m in zip(ij, (73856093, 19349663, 83492791)):
        n = n ^ (np.asarray(np.floor(i), np.int64) * m)
    n = (n ^ (n >> 13)) * 1274126177
    return TAB[((n ^ (n >> 16)) + k * 911) % 4096, k % 8]


NEON = np.array([(226, 58, 66), (62, 196, 190), (236, 178, 84), (96, 214, 128), (212, 84, 132), (222, 226, 206)], F32)
LIGHT = np.array([(246, 196, 124), (196, 232, 196), (150, 206, 214), (250, 222, 170)], F32)


def city(seed, x_range, y_range, hmax=lambda x, y: 170, avenue=15):
    """Manzanas con edificios, casillas de azotea y carteles. Cada caja: x0 x1 y0 y1 z0 z1 tipo id."""
    r = random.Random(seed); out = []; bid = 0
    xs = [-avenue - 58 * i - 13 * i for i in range(1, 12)][::-1] + [avenue + 71 * i for i in range(0, 12)]
    for bx in xs:
        if not x_range[0] < bx < x_range[1]:
            continue
        for by in range(int(y_range[0]), int(y_range[1]), 66):
            nx, ny = r.choice([(2, 2), (2, 1), (1, 2), (2, 2), (3, 2)])
            for i in range(nx):
                for j in range(ny):
                    x0, y0 = bx + 58 / nx * i + r.uniform(0, 1.5), by + 52 / ny * j + r.uniform(0, 1.5); x1, y1 = bx + 58 / nx * (i + 1) - r.uniform(.2, 1.5), by + 52 / ny * (j + 1) - r.uniform(.2, 1.5)
                    lim = hmax((x0 + x1) / 2, (y0 + y1) / 2); h = min(lim, r.choice([r.uniform(28, 62), r.uniform(45, 95), r.uniform(80, 180)])); bid += 1
                    out.append((x0, x1, y0, y1, 0, h, 0, bid))
                    if h > 70 and r.random() < .5:
                        m = r.uniform(2, 5); h2 = min(lim, h + r.uniform(6, 26)); out.append((x0 + m, x1 - m, y0 + m, y1 - m, h, h2, 0, bid)); h = h2; x0, x1, y0, y1 = x0 + m, x1 - m, y0 + m, y1 - m
                    for _ in range(r.randint(2, 6)):                                # tanques, ascensores, equipos
                        a, b = r.uniform(1.5, 6), r.uniform(1.5, 5); u, v = r.uniform(x0 + 1, max(x0 + 1.1, x1 - a - 1)), r.uniform(y0 + 1, max(y0 + 1.1, y1 - b - 1)); out.append((u, u + a, v, v + b, h, h + r.uniform(1, 4.5), 1, bid))
                    if r.random() < .75:                                            # cartel vertical en voladizo
                        side = r.choice([-1, 1]); y = r.uniform(y0 + 2, y1 - 4); z = r.uniform(8, max(9, h * .55)); l_ = min(h - z, r.uniform(9, 30)); u = x0 - 2.6 if side < 0 else x1 + .4
                        out.append((u, u + 2.2, y, y + .8, z, z + l_, 2 + r.randrange(6), bid))
                    if r.random() < .22 and h > 40:                                 # marquesina en la azotea
                        out.append((x0 + 1, x1 - 1, y0 + .4, y0 + 1.2, h + 1.5, h + 7, 2 + r.randrange(6), bid))
    return np.array(out, float)


def camera(pos, yaw, pitch, fov_units, w=W, h=H, res=R, ss=2):
    """Rayos por píxel. fov_units: distancia focal en unidades de escena."""
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    fwd, right = np.array([cp * sy, cp * cy, sp]), np.array([cy, -sy, 0]); up = np.cross(right, fwd)
    return dict(o=np.array(pos, float), M=np.stack([right, up, fwd]), f=fov_units, w=w, h=h, k=res * ss, ss=ss)


def trace(cam, boxes):
    """Distancia, caja y cara visibles en cada rayo (cada caja sólo prueba los píxeles que puede tapar)."""
    k, f = cam["k"], cam["f"]; nw, nh = cam["w"] * k, cam["h"] * k
    sx, sy = ((np.arange(nw) + .5) / k - cam["w"] / 2) / f, (cam["h"] / 2 - (np.arange(nh) + .5) / k) / f
    D = (cam["M"][0][None, None] * sx[None, :, None] + cam["M"][1][None, None] * sy[:, None, None] + cam["M"][2]).astype(F32); D[np.abs(D) < 1e-6] = 1e-6; inv = 1 / D; o = cam["o"]
    best = np.where(D[..., 2] < 0, -o[2] * inv[..., 2], np.inf).astype(F32); idx = np.full((nh, nw), -1, np.int32); ax = np.full((nh, nw), 2, np.int8)
    for i, b in enumerate(boxes):
        c = np.array([(x, y, z) for x in b[:2] for y in b[2:4] for z in b[4:6]]) - o; q = c @ cam["M"].T
        if (q[:, 2] < .5).all():
            continue
        if (q[:, 2] < .5).any():
            a0, a1, b0, b1 = 0, nw, 0, nh
        else:
            px, py = (q[:, 0] / q[:, 2] * f + cam["w"] / 2) * k, (cam["h"] / 2 - q[:, 1] / q[:, 2] * f) * k; a0, a1, b0, b1 = [int(v) for v in (max(0, px.min() - 1), min(nw, px.max() + 2), max(0, py.min() - 1), min(nh, py.max() + 2))]
        if a0 >= a1 or b0 >= b1:
            continue
        v = inv[b0:b1, a0:a1]; lo, hi = np.full(v.shape[:2], -np.inf, F32), np.full(v.shape[:2], np.inf, F32); aw = np.zeros(v.shape[:2], np.int8)
        for a in range(3):
            t0, t1 = (b[2 * a] - o[a]) * v[..., a], (b[2 * a + 1] - o[a]) * v[..., a]; n_, x_ = np.minimum(t0, t1), np.maximum(t0, t1); aw = np.where(n_ > lo, a, aw); lo = np.maximum(lo, n_); hi = np.minimum(hi, x_)
        m = (lo < hi) & (lo > .2) & (lo < best[b0:b1, a0:a1]); best[b0:b1, a0:a1][m] = lo[m]; idx[b0:b1, a0:a1][m] = i; ax[b0:b1, a0:a1][m] = aw[m]
    return D, best, idx, ax


def wall(u, v, bid, foot, hb):
    """Fachada nocturna: pisos, ventanas (algunas encendidas), equipos de aire y suciedad. Devuelve (color, luz propia)."""
    r1, r2, r3 = rnd(1, bid), rnd(2, bid), rnd(3, bid); fh, bay = 3.1 + .7 * r1, 2.2 + 2.2 * r2; fl, by = np.floor(v / fh), np.floor(u / bay); p, q = v / fh - fl, u / bay - by
    strip = r3 > .66; near = np.clip(1.5 - foot / (bay * .42), 0, 1)
    base = (np.stack([25 + 13 * r1, 35 + 12 * r1, 38 + 10 * r2], -1) * (.75 + .5 * r3)[..., None])
    c = base * (1 + .18 * ((q < .1) & ~strip) - .22 * (p < .09) * near)[..., None] * (.86 + .28 * rnd(4, u / 7 + bid, v / 11))[..., None]
    win = (p > .3) & (p < .82) & (strip | ((q > .17) & (q < .83))); mull = near * ((np.abs(q - .5) < .035) | (np.abs(p - .56) < .02)) * ~strip
    grp = rnd(5, fl, bid); on = rnd(6, by + 31 * bid, fl) < np.where(grp > .9, .85, .13 + .15 * r2); kind = (rnd(7, by // 3, fl, bid) * 4).astype(int) % 4
    br = .35 + .65 * rnd(0, by, fl, bid); inside = LIGHT[kind] * (br * (.62 + .38 * smooth(.3, .8, p)))[..., None]; glass = np.stack([12 + 12 * p, 22 + 18 * p, 26 + 18 * p], -1)
    c = np.where(win[..., None], np.where(on[..., None], inside, glass) * (1 - .7 * mull)[..., None], c); e = win * on * (1 - .7 * mull)
    ac = ~strip & (q > .3) & (q < .62) & (p > .13) & (p < .28) & (rnd(3, by, fl, bid) < .4); c = np.where((ac & (near > .3))[..., None], base * 1.5, c)
    lit = np.where(rnd(5, np.floor(v / fh / 4), bid) > .8, .3, .13)                              # de lejos: promedio con manchas
    far_ = base * .8 + LIGHT[(r1 * 4).astype(int) % 4] * (lit * (.5 + rnd(2, by // 4, fl // 3, bid)) * .55)[..., None]
    c = lerp(far_, c, near[..., None]); return c, lerp(lit * .35, e, near)


def shade(cam, boxes, haze=(18, 41, 46), dens=700., glow=(78, 92, 62), split=False):
    """Color final de la vista: materiales, resplandor de la calle, bruma y halo de las luces."""
    D, t, idx, ax = trace(cam, boxes); hit = np.isfinite(t); P = cam["o"].astype(F32) + D * np.where(hit, t, 0)[..., None]; foot = np.where(hit, t, 0) / cam["f"] / cam["k"] * cam["ss"]
    rgb = np.zeros(D.shape, F32); em = np.zeros(D.shape[:2], F32); B = boxes[np.maximum(idx, 0)]; typ, bid = B[..., 6], B[..., 7]
    el = D[..., 2] / np.linalg.norm(D, axis=-1); rgb[:] = lerp(np.array([44, 74, 74.]), np.array([7, 15, 22.]), smooth(-.02, .5, el)[..., None])       # cielo
    g = hit & (idx < 0); x, y = P[..., 0], P[..., 1]                                             # calles
    lx, ly = (np.abs(x) - 14.5), (y % 24 - 12); pool = np.exp(-(lx ** 2 + ly ** 2) / 60) + .35 * np.exp(-((x % 24 - 12) ** 2 + (np.abs((y + 40) % 66 - 33) - 6) ** 2) / 40); n = rnd(1, x / .9, y / 6)
    gc = np.stack([22 + 112 * pool, 30 + 108 * pool, 30 + 62 * pool], -1) * (.9 + .16 * n)[..., None]; zb = (np.abs(np.abs((y + 40) % 66 - 33) - 9.5) < 1.6) & (np.abs(x) < 12) & (x % 1.8 < .9) & (foot < .9); gc = np.where(zb[..., None], gc + 70, gc); dash = ((np.abs(x) < .35) | (np.abs(np.abs(x) - 7) < .22) & (y % 9 < 4)) & (foot < .5); gc = np.where(dash[..., None], (190, 186, 150), gc); rgb = np.where(g[..., None], gc, rgb); em = np.where(g, .3 * np.clip(pool, 0, 1), em)
    w = (idx >= 0) & (ax < 2) & (typ < 1); m = np.nonzero(w)
    if len(m[0]):
        a = ax[m]; u = np.where(a == 0, y[m], x[m]) + 1000; z = P[..., 2][m]; ct = np.abs(np.take_along_axis(D[m], a[:, None].astype(int), 1)[:, 0]) / np.linalg.norm(D[m], axis=-1)
        c, e = wall(u, z, bid[m], foot[m] / np.maximum(ct, .15) ** .5, B[m][:, 5]); side = np.where(a == 0, .74, 1.1); c = c * lerp(side, 1, np.clip(e, 0, 1))[:, None] + np.array(glow, float) * (np.exp(-z / 24) * .75)[:, None] * (1 - np.clip(e, 0, 1))[:, None]
        rim = np.clip(1 - np.abs(B[m][:, 5] - z) / np.maximum(.8, foot[m] * 1.6), 0, 1); rgb[m] = c + rim[:, None] * np.array([26, 36, 36]); em[m] = e
    rf = (idx >= 0) & (typ < 2) & ((ax == 2) | (typ == 1)); eq = typ == 1                         # azoteas y equipos
    edge = np.minimum(np.minimum(x - B[..., 0], B[..., 1] - x), np.minimum(y - B[..., 2], B[..., 3] - y)); rc = np.stack([17 + 9 * rnd(1, bid), 27 + 8 * rnd(2, bid), 31 + 8 * rnd(3, bid)], -1) * (.88 + .2 * rnd(4, x / 3, y / 3))[..., None]
    rc = np.where(((edge < .7) & (ax == 2) & ~eq)[..., None], rc * 1.7 + 8, rc); rc = np.where(eq[..., None], rc * np.where(ax == 2, 1.55, np.where(ax == 1, .95, .55))[..., None], rc); rgb = np.where(rf[..., None], rc, rgb)
    sg = (idx >= 0) & (typ >= 2); col = NEON[np.clip(typ - 2, 0, 5).astype(int)]                  # neones: trazos inventados
    wide = (B[..., 1] - B[..., 0]) > 4; su = np.where(ax == 0, y - B[..., 2], x - B[..., 0]); sv = B[..., 5] - P[..., 2]; cu, cv_ = np.where(wide, su % 4.6 / 4.6, np.clip(su / 2.2, 0, 1)), np.where(wide, sv / 5.5, sv % 2.6 / 2.6); ci = np.where(wide, su // 4.6, sv // 2.6)
    bit = (rnd(2, cu * 5, cv_ * 5 + 7 * ci, bid) < .52) & (cu > .1) & (cu < .9) & (cv_ > .1) & (cv_ < .9); lod = np.clip(1.4 - foot / .5, 0, 1); lum = np.where((ax == 1) | ~wide, lerp(.5, np.where(bit, 1.15, .1), lod), .12)
    rgb = np.where(sg[..., None], col * lum[..., None] + 8, rgb); em = np.where(sg, lum * .95, em)
    dist = np.where(hit, t, 1e4); fog = 1 - np.exp(-(dist / dens) ** 1.25); low = np.exp(-np.maximum(P[..., 2], 0) / 38) * hit; hz = np.array(haze, float) + low[..., None] * np.array([34, 40, 22]); fog = np.where(hit, fog, .35 * np.exp(-np.maximum(el, 0) * 7)); fog = fog * (1 - .35 * np.clip(em, 0, 1)); rgb = lerp(rgb, hz, fog[..., None])
    s = cam["ss"]; box = lambda q: q.reshape(q.shape[0] // s, s, q.shape[1] // s, s, -1).mean((1, 3)); rgb, em, gr = box(rgb), box(em[..., None] * (1 - .6 * fog[..., None])), box(g[..., None].astype(float))[..., 0]
    src = rgb * em; r_ = cam["k"] / s; out = rgb + blur(src, 1.1 * r_) * .75 + blur(src, 4.5 * r_) * .9 + blur(src, 14 * r_) * .8
    return (out, gr > .5) if split else out
