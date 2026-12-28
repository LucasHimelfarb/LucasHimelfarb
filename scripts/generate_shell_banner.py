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


# ============================================================ la Mayor: esqueleto, volumen y materiales
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
SUIT, PLATE, SKIN, HAIR, BOOT, GLOVE, COAT, EYE, LIP, STRAP = range(10)
MATS = np.array([(44, 54, 60), (62, 74, 78), (206, 170, 148), (40, 36, 58), (26, 30, 34), (34, 40, 46), (124, 108, 82), (18, 22, 30), (150, 84, 80), (24, 28, 32)], float)


def pose(up=(0, 0, 1), fwd=(0, 1, 0), **limbs):
    """Direcciones de cada hueso en ejes del cuerpo (derecha, arriba, adelante)."""
    p = dict(up=unit(up), fwd=unit(fwd), head=(0, 1, 0), look=(0, 0, 1), chest=(0, 1, 0), ual=(-.3, -1, 0), fal=(-.1, -1, .15), uar=(.3, -1, 0), far=(.1, -1, .15), thl=(-.1, -1, .03), shl=(-.03, -1, -.05), thr=(.1, -1, .03), shr=(.03, -1, -.05), ftl=(-.15, -.25, 1), ftr=(.15, -.25, 1), hair=(0, -1, 0))
    p.update(limbs); return {k: np.array(v, float) for k, v in p.items()}


def mixpose(a, b, t):
    return {k: unit(lerp(unit(a[k]), unit(b[k]), t)) for k in a}


class Body(list):
    """Lista de conos, más los ejes de la cara y del chaleco para pintar los detalles."""
    face = vest = None


def skeleton(p, coat=False):
    """Conos redondeados (a, b, radio_a, radio_b, material) del cuerpo con traje táctico."""
    U = unit(p["up"]); Fw = unit(p["fwd"] - U * (p["fwd"] @ U)); Rg = np.cross(Fw, U); B = np.stack([Rg, U, Fw]); L = lambda v: unit(v) @ B
    ch = L(p["chest"]); hip = np.zeros(3); waist = hip + U * .13; chest = waist + ch * .2; neck = chest + ch * .17; hd = L(p["head"]); lk = L(p["look"]); lk = unit(lk - hd * (lk @ hd)); skull = neck + hd * .17
    S = Body(); S.face = (skull, np.cross(lk, hd), hd, lk); S.vest = (chest, Rg, ch, Fw); add = lambda a, b, ra, rb, m: S.append((a, b, ra, rb, m))
    add(hip - Rg * .05, hip + Rg * .05, .1, .1, SUIT); add(hip + U * .04, waist, .108, .108, SUIT); add(waist, chest, .11, .125, PLATE); add(chest - Rg * .06 + ch * .02, chest + Rg * .06 + ch * .02, .114, .114, PLATE)
    S.yoke = (chest + ch * .115 - Rg * .13, chest + ch * .115 + Rg * .13); add(*S.yoke, .058, .058, SUIT); add(waist - Rg * .045 - U * .05, waist + Rg * .045 - U * .05, .104, .104, BOOT); add(neck - ch * .05, neck + hd * .08, .05, .045, SUIT)
    add(skull - hd * .02 + lk * .012, skull + hd * .045 - lk * .012, .082, .092, SKIN); add(skull - hd * .075 + lk * .045, skull - hd * .03 + lk * .03, .036, .06, SKIN)
    side = np.cross(lk, hd); m_ = min(1, np.linalg.norm(p["hair"])); hr = L(p["hair"]) * m_; sp = .3 + .75 * (1 - m_)
    add(skull + hd * .045 - lk * .02, skull + hd * .02 - lk * .045, .108, .108, HAIR); add(skull + hd * .085 + lk * .05 - side * .03, skull + hd * .085 + lk * .05 + side * .03, .05, .05, HAIR)
    r_ = random.Random(3)
    for i in range(23):                                    # melena corta: mechones de sien a sien, por detrás
        an = (i / 22 - .5) * 3.9; o = -lk * np.cos(an) + side * np.sin(an); a = skull + o * .07 + hd * (.03 + .02 * np.cos(an)); add(a, a + unit(hr + o * sp + hd * r_.uniform(-.12, .12)) * r_.uniform(.13, .19), .034, .007, HAIR)
    for i in range(5):                                     # flequillo
        a = skull + side * (i - 2) * .026 + hd * .085 + lk * .055; add(a, a - hd * r_.uniform(.03, .05) + lk * .028 + side * (i - 2) * .006, .024, .009, HAIR)
    for s, ua, fa, th, sh, ft in ((-1, "ual", "fal", "thl", "shl", "ftl"), (1, "uar", "far", "thr", "shr", "ftr")):
        a = chest + ch * .105 + Rg * s * .165; e = a + L(p[ua]) * .27; w = e + L(p[fa]) * .235; k = COAT if coat else SUIT; g = .022 if coat else 0
        add(a, a + L(p[ua]) * .05, .066 + g, .062 + g, COAT if coat else PLATE); add(a, e, .054 + g, .043 + g, k); add(e, e + L(p[fa]) * .09, .044 + g, .045 + g, k); add(e + L(p[fa]) * .09, w, .045 + g, .032 + g * 1.3, k); add(w, w + L(p[fa]) * .085, .036, .028, GLOVE); add(w + L(p[fa]) * .085, w + L(p[fa]) * .14 + Fw * .015, .026, .014, GLOVE)
        h = hip + Rg * s * .088 - U * .03; kn = h + L(p[th]) * .42; an = kn + L(p[sh]) * .4; sd = L(p[sh]); fd = L(p[ft]); add(h, h + L(p[th]) * .2, .092, .082, SUIT); add(h + L(p[th]) * .2, kn, .082, .06, SUIT); add(kn - L(p[th]) * .035, kn + sd * .02, .064, .06, PLATE); back = unit(np.cross(np.cross(sd, fd), sd))
        add(kn, kn + sd * .12 - back * .012, .058, .06, SUIT); add(kn + sd * .12 - back * .012, kn + sd * .2, .06, .05, SUIT); add(kn + sd * .17, kn + sd * .19, .06, .06, STRAP); add(kn + sd * .19, an, .058, .043, BOOT); add(an + sd * .02, an + sd * .035 + fd * .15, .046, .03, BOOT)
        if s > 0:
            q = h + L(p[th]) * .16 + Rg * .085; add(q, q + L(p[th]) * .14, .03, .024, BOOT)                      # pistolera
    return S


def cones(P, S):
    A, Bb = np.array([s[0] for s in S], F32), np.array([s[1] for s in S], F32); ra, rb = np.array([s[2] for s in S], F32), np.array([s[3] for s in S], F32)
    ab = Bb - A; pa = P[:, None] - A[None]; t = np.clip((pa * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-9), 0, 1)
    return np.sqrt(((pa - ab * t[..., None]) ** 2).sum(-1)) - (ra + (rb - ra) * t)


def field(P, S, k=.016):
    d = cones(P, S); m = d.min(1); return m - k * np.log(np.exp(-(d - m[:, None]) / k).sum(1)), d


def render(S, view, size, px, extra=None, ss=2):
    """Vista ortográfica. view: filas derecha/arriba/hacia-la-cámara. size (w, h) en metros, px píxeles por metro.
    extra: nube de puntos (P, N, material) de la tela. Devuelve normal, material, profundidad y máscara, supermuestreados."""
    face, vest = getattr(S, 'face', None), getattr(S, 'vest', None); n = px * ss; w, h = int(size[0] * px) * ss, int(size[1] * px) * ss; V = np.array(view, float); S = [(V @ a, V @ b, ra, rb, m) for a, b, ra, rb, m in S]
    X, Y = np.meshgrid((np.arange(w) + .5) / n - size[0] / 2, size[1] / 2 - (np.arange(h) + .5) / n); Z = np.full((h, w), -9., F32); N = np.zeros((h, w, 3), F32); M = np.full((h, w), -1); near = np.zeros((h, w), bool)
    for a, b, ra, rb, _ in S:                              # sólo rayos cerca de algún hueso
        ab = b[:2] - a[:2]; t = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1]) / max(1e-9, ab @ ab), 0, 1); near |= np.hypot(X - a[0] - ab[0] * t, Y - a[1] - ab[1] * t) < max(ra, rb) + .02
    q = np.nonzero(near)
    if len(q[0]):
        P = np.stack([X[q], Y[q], np.full(len(q[0]), 1.3)], -1).astype(F32); live = np.arange(len(P)); done = np.zeros(len(P), bool)
        for _ in range(34):
            d = field(P[live], S)[0]; P[live, 2] -= d * .92; hit = d < .0016; done[live[hit]] = True; live = live[~hit & (P[live, 2] > -1.4)]
            if not len(live):
                break
        P = P[done]; q = (q[0][done], q[1][done]); e = .004; f0, d = field(P, S); g = np.stack([field(P + np.eye(3, dtype=F32)[i] * e, S)[0] - f0 for i in range(3)], -1); g /= np.linalg.norm(g, axis=-1, keepdims=True) + 1e-9
        mt = np.array([s[4] for s in S])[d.argmin(1)]; Pw = P @ V; gw = g @ V
        if face:                                           # rasgos: ojos, cejas y boca, en coordenadas de la cabeza
            u, v = (Pw - face[0]) @ face[1], (Pw - face[0]) @ face[2]; fr = ((Pw - face[0]) @ face[3] > .03) & (mt == SKIN); au = np.abs(u); tl = .12 * (au - .034)
            eye = ((au - .034) / .0165) ** 2 + ((v + .004 - tl) / .0075) ** 2 < 1; brow = (np.abs(v - .021 - tl) < .0035) & (np.abs(au - .036) < .019); mt = np.where(fr & (eye | brow), EYE, mt); mt = np.where(fr & ((u / .02) ** 2 + ((v + .066) / .0055) ** 2 < 1), LIP, mt)
        if vest:                                           # chaleco: ribetes, cierre y bandas de carga
            u, v, z = [(Pw - vest[0]) @ e_ for e_ in vest[1:]]; pl = mt == PLATE; body_ = pl & (np.abs(u) < .16); seam = (np.abs(v + .1) < .009) | (np.abs(v + .03) < .008) | (np.abs(v - .045) < .008) | ((np.abs(u) < .006) & (z > 0)) | (np.abs(np.abs(u) - .088) < .008); mt = np.where(body_ & seam, STRAP, mt)
        fab = np.isin(mt, (SUIT, COAT, GLOVE)); wr = lambda f1, f2, f3: np.sin(Pw @ np.array(f1)) * .5 + np.sin(Pw @ np.array(f2) + 2.2 * np.sin(Pw @ np.array(f3)))      # arrugas de tela
        gw = gw + (np.select([mt == COAT, fab], [.13, .06], 0))[:, None] * np.stack([wr((40, 25, 95), (-30, 60, 70), (22, 9, 31)), wr((25, -45, 85), (50, 20, -75), (13, 27, 19)), wr((60, 40, 50), (-45, 35, 90), (17, 21, 11))], -1)
        hr_ = mt == HAIR
        if face:
            an = np.arctan2((Pw - face[0]) @ face[1], -(Pw - face[0]) @ face[3]); gw = gw + (hr_ * .3 * np.sin(an * 23 + 2 * np.sin(an * 7)))[:, None] * np.array(face[1])
        g = gw @ V.T; g /= np.linalg.norm(g, axis=-1, keepdims=True) + 1e-9; Z[q] = P[:, 2]; N[q] = g; M[q] = mt
    for Pc, Nc, mat in (extra or []):
        c = Pc @ V.T; nn = Nc @ V.T; nn = nn * np.sign(nn[:, 2:] + 1e-9); i, j = np.round((size[1] / 2 - c[:, 1]) * n - .5).astype(int), np.round((c[:, 0] + size[0] / 2) * n - .5).astype(int); ok = (i >= 0) & (i < h) & (j >= 0) & (j < w); o = np.argsort(c[ok, 2]); i, j, z, nn = i[ok][o], j[ok][o], c[ok, 2][o], nn[ok][o]
        Zc = np.full((h, w), -9., F32); Zc[i, j] = z; Nn = np.zeros((h, w, 3), F32); Nn[i, j] = nn; m = Zc > Z + .002; Z[m] = Zc[m]; N[m] = Nn[m]; M[m] = mat
    return N, M, Z


def paint(N, M, key=(-.5, .5, .5), kc=(150, 196, 190), low=(120, 150, 96), rimc=(150, 222, 206), amb=.42, rim=1.):
    """Luz nocturna: relleno frío, resplandor de la ciudad desde abajo y contraluz en los bordes."""
    base = MATS[np.maximum(M, 0)]; l_ = np.clip(N @ unit(key), 0, 1); b = np.clip(-N[..., 1] * .8 + .1, 0, 1); fr = np.clip(1 - N[..., 2], 0, 1) ** 2.6
    sp = np.clip(N @ unit(np.array(key) + (0, 0, 1)), 0, 1) ** 24 * np.select([M == HAIR, M == PLATE, M == BOOT], [.8, .35, .5], 0)
    c = base * (amb + 1.05 * l_[..., None] * np.array(kc) / 200 + .5 * b[..., None] * np.array(low) / 150) + sp[..., None] * np.array([70, 92, 92]) + (fr * rim)[..., None] * np.array(rimc, float) * .62
    return c


def down(a, ss=2):
    return a.reshape(a.shape[0] // ss, ss, a.shape[1] // ss, ss, -1).mean((1, 3))


def edges(Z, M):
    """Línea oscura donde una parte tapa a otra: separa volúmenes como en la animación dibujada."""
    e = np.zeros(Z.shape, bool)
    for a in (0, 1):
        for s in (-1, 1):
            r_ = np.roll(Z, s, a); e |= (Z < r_ - .035) & (M >= 0) & (r_ > -5)
    return e


def sprite(S, view, size, px, extra=None, colors=40, **k):
    N, M, Z = render(S, view, size, px, extra); c = paint(N, M, **k); c = np.where(edges(Z, M)[..., None], c * .45, c); m = M >= 0; a = down(m[..., None].astype(float))[..., 0]; c = down(c * m[..., None]) / np.maximum(a, .01)[..., None]
    return posterize(c, colors, 4), a > .5, down(N * m[..., None]) / np.maximum(a, .01)[..., None], down(Z[..., None])[..., 0]


def camo(c, a, N, bg, x, y, q, seed, tint=1.):
    """Camuflaje termóptico. bg: fondo; x, y: esquina del sprite en píxeles; q: 0 visible .. 1 activo .. 2 se borra."""
    h, w = a.shape; n = fbm(w, h, seed, base=5, octaves=3); n = (n - n.min()) / (n.max() - n.min() + 1e-9) * .8 + .2 * (np.arange(h)[:, None] / h); on = n < q * 1.05; band = (np.abs(n - q * 1.05) < 1.2 * np.hypot(*np.gradient(n))) & (q < 1)
    s = 1 - smooth(1, 2, q) if q > 1 else 1.; yy, xx = np.mgrid[0:h, 0:w]; f = 15 * s
    by, bx = np.clip(np.round(y + yy + N[..., 1] * f).astype(int), 0, bg.shape[0] - 1), np.clip(np.round(x + xx - N[..., 0] * f).astype(int), 0, bg.shape[1] - 1); r_ = bg[by, bx]
    fr = np.clip(1 - np.abs(N[..., 2]), 0, 1) ** 2.2; hi = np.clip(N @ unit((-.5, .6, .6)), 0, 1) ** 14
    r_ = r_ * (1 + .1 * s) + (fr * 78 * s * tint)[..., None] * np.array([.66, 1, .92]) + (hi * 70 * s * tint)[..., None] * np.array([.8, 1, .95])
    out = np.where(on[..., None], r_, c); out = np.where(band[..., None], (128, 204, 178), out)
    return np.clip(out, 0, 255), a


# ============================================================ piezas compartidas por las tomas
def cloth(S, ph, wind=(.9, -.55, .25), off=None, n=230):
    """Abrigo largo como superficie: cae de los hombros, se pliega y flamea. Devuelve la nube de puntos."""
    c0 = sum(S.yoke) / 2; ax = unit(S.yoke[1] - S.yoke[0]); w = np.array(wind, float); s, a = np.meshgrid(np.linspace(0, 1, n * 2), np.linspace(-1, 1, n * 3), indexing="ij"); th = a * 2.65; tau = 2 * np.pi
    r = .02 + .185 * smooth(0, .1, s) + .16 * s ** 1.3; fold = (.03 * np.sin(a * 13 + 1.2 * np.sin(ph * tau - s * 3)) + .02 * np.sin(a * 29 + 2)) * s ** .8
    x, y = np.sin(th) * (r * 1.12 + fold), -np.cos(th) * (r * .8 + fold); z = .075 - 1.16 * s; gust = s ** 1.7 * (.34 + .1 * np.sin(ph * tau - s * 5 + a * 1.5) + .06 * np.sin(2 * ph * tau - s * 9 + a * 3))
    P = c0 + x[..., None] * ax + np.stack([0 * x, y, z], -1) + gust[..., None] * w; P[..., 2] += .16 * gust * (1 + a)
    if off is not None:                                    # suelto: rueda, se aplasta y se va con el viento
        q = P - P.mean((0, 1)); rx, ry = off["rot"]; A = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]]) @ np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        q[..., 2] += .16 * np.sin(q[..., 0] * 7 + ph * tau) + .1 * np.sin(q[..., 1] * 9 + 2 * ph * tau); P = q @ A.T * off["k"] + P.mean((0, 1)) + np.array(off["d"])
    N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)); N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9
    return P.reshape(-1, 3), N.reshape(-1, 3), COAT


def looped(svgs, dt):
    n = len(svgs); k = f"lp{n}"; rule = f"@keyframes {k}{{0%{{opacity:1}}{100 / n:.3f}%,100%{{opacity:0}}}}"
    if rule not in css:
        css.append(rule)
    return "".join(f'<g opacity="{int(i == 0)}" style="animation:{k} {n * dt:g}s {(i - n) * dt:.2f}s infinite steps(1)">{s}</g>' for i, s in enumerate(svgs))


def place(c, a, cx, cy, extra_alpha=None):
    """Sprite centrado en (cx, cy), alineado a la grilla de píxeles."""
    h, w = a.shape; al = a * 255. if extra_alpha is None else extra_alpha
    return image(rgba(c, al), round((cx - w / R / 2) * R) / R, round((cy - h / R / 2) * R) / R)


def pmap(fn, items):
    with ThreadPoolExecutor(4) as ex:
        return list(ex.map(fn, items))


BACK = np.array([(1, 0, 0), (0, .2, .98), (0, -.98, .2)])      # cámara detrás, apenas desde arriba
AMB = dict(key=(-.62, .3, .35), kc=(120, 170, 168), low=(150, 160, 96), amb=.36, rim=1.25)


# ============================================================ toma 1: la cornisa
def shot_ledge():
    C = city(7, (-420, 420), (20, 1100), lambda x, y: 60 + min(150, y * .32)); cam = camera((8, -14, 205), 0, -.4, 190); bg = shade(cam, C); s = photo(bg)
    pj = lambda x, y: ((q := cam["M"] @ (np.array([x, y, .5]) - cam["o"]))[0] / q[2] * 190 + W / 2, H / 2 - q[1] / q[2] * 190, 190 / q[2])
    for lane, (x, col, d) in enumerate(((-9, "#ffe9b8", -1), (-4.5, "#ffe9b8", -1), (4.5, "#ff5a4a", 1), (9, "#ff5a4a", 1))):      # tráfico de la avenida
        k = f"av{lane}"; ys = np.linspace(70, 900, 12)[::d]; css.append(f"@keyframes {k}{{" + "".join(f"{i / 11 * 100:.1f}%{{transform:translate({pj(x, y)[0]:.2f}px,{pj(x, y)[1]:.2f}px) scale({pj(x, y)[2]:.3f})}}" for i, y in enumerate(ys)) + "}")
        for j in range(9):
            s += f'<g style="animation:{k} 34s {-34 * (j + (lane * .37) % 1) / 9:.1f}s infinite linear"><rect x="-1.1" y="-.6" width=".9" height="1.2" fill="{col}"/><rect x=".3" y="-.6" width=".9" height="1.2" fill="{col}"/></g>'
    for x, y, d in ((61, 21.5, 0), (106, 26, .8), (243, 17.4, 1.5), (300, 34, .4)):
        s += f'<circle cx="{x}" cy="{y}" r="2.2" fill="url(#red)" style="animation:bk 2.4s {-d}s infinite"/>'
    # cornisa de hormigón con labio metálico y un mástil
    im = Image.new("RGBA", (W * R * 2, H * R * 2)); d = ImageDraw.Draw(im); k = R * 2; P = lambda p: [(x * k, y * k) for x, y in p]
    d.polygon(P([(-2, 104), (196, 109.4), (186, 130), (-2, 130)]), fill=(34, 44, 47)); d.polygon(P([(-2, 104), (196, 109.4), (195, 111.6), (-2, 106.6)]), fill=(74, 92, 92)); d.polygon(P([(-2, 106.6), (195, 111.6), (194.6, 112.6), (-2, 107.8)]), fill=(12, 17, 20))
    d.polygon(P([(196, 109.4), (201, 107), (192, 130), (186, 130)]), fill=(18, 25, 28)); d.line(P([(-2, 104), (196, 109.4), (201, 107)]), fill=(150, 184, 172), width=3)
    for x in range(8, 190, 26):
        d.line(P([(x, 107.6 + x * .026), (x - 1.5, 130)]), fill=(20, 27, 30), width=3)
    for x, w_, t in ((24, 1.5, 34), (30, .9, 58), (18.5, .8, 70)):
        d.polygon(P([(x, 106), (x + w_, 106), (x + w_ * .7, t), (x + w_ * .3, t)]), fill=(15, 21, 25)); d.line(P([(x + w_, 106), (x + w_ * .7, t)]), fill=(84, 110, 108), width=2)
    for y, a, b in ((44, 18, 32), (50, 20, 30), (64, 22, 35), (78, 16, 34)):
        d.line(P([(a, y), (b, y + .4)]), fill=(20, 28, 32), width=5); d.line(P([(a, y - .4), (b, y)]), fill=(66, 88, 88), width=1)
    L = np.asarray(im.resize((W * R, H * R), Image.BOX), float); n = fbm(W * R, H * R, 88, base=30)[..., None]; ledge = image(rgba(posterize(L[..., :3] * (.72 + .56 * n), 40), (L[..., 3] > 128) * 255))
    px, cx, cy = 168, 118, 67.6; size = (3.0, 2.1); hair = lambda t: (.75 + .15 * np.sin(t * 6.283), -.72, -.15 + .1 * np.cos(t * 6.283)); stand = lambda t: pose(hair=hair(t), look=(-.25, -.2, 1), ual=(-.36, -1, .02), fal=(-.08, -1, .2), uar=(.36, -1, .02), far=(.08, -1, .2), thl=(-.2, -1, .02), thr=(.2, -1, -.02))
    paint_ = lambda S, ex=None, sz=size, sk=None: sprite(S, BACK, sz, px, ex, 40, **AMB)
    def with_coat(i):
        S = skeleton(stand(i / 8), True); c, a, *_ = paint_(S, [cloth(S, i / 8)]); return place(c, a, cx, cy)
    def bare(i):
        c, a, *_ = paint_(skeleton(stand(i / 4))); return place(c, a, cx, cy)
    def fly(i):
        t = (i + 1) / 13; S = skeleton(stand(0), True); w = (4.6, 4.2); c, a, *_ = sprite([], BACK, w, px, [cloth(S, i / 8 + .2, off=dict(rot=(1.5 * t, -.9 * t), k=1 - .45 * t, d=(2.1 * t ** 1.4, .4 * t, .75 * np.sin(t * 2.6))))], 24, **AMB); dx = 170 * max(0, t - .45) ** 1.3; return place(c, a, cx + dx, cy - 30 * max(0, t - .5))
    crouch = pose(up=(0, .42, .9), hair=(.5, -.8, .2), ual=(-.75, -.75, -.5), fal=(-.4, -.9, -.1), uar=(.75, -.75, -.5), far=(.4, -.9, -.1), thl=(-.28, -.8, .72), shl=(-.05, -1, -.62), thr=(.28, -.8, .72), shr=(.05, -1, -.62)); lean = pose(up=(0, .86, .5), hair=(.3, -.5, -.7), ual=(-1, .1, -.3), fal=(-1, .35, -.1), uar=(1, .1, -.3), far=(1, .35, -.1), thl=(-.14, -1, .12), shl=(-.04, -1, -.3), thr=(.16, -1, -.12), shr=(.04, -1, -.4))
    dive = pose(up=(.12, .8, -.6), hair=(0, .1, -1), ual=(-1, .5, -.2), fal=(-.9, .6, .1), uar=(1, .5, -.2), far=(.9, .6, .1), thl=(-.22, -1, .3), shl=(-.05, -1, -.6), thr=(.2, -1, .02), shr=(.05, -1, -.25))
    keys = [(0, stand(0)), (.3, crouch), (.42, crouch), (.62, lean), (1, dive)]
    def leap(i):
        t = i / 21; j = max(q for q in range(4) if keys[q][0] <= t); p = mixpose(keys[j][1], keys[j + 1][1], smooth(0, 1, (t - keys[j][0]) / (keys[j + 1][0] - keys[j][0]))); f = max(0, (t - .56) / .44)
        S = skeleton(p); foot = min(min(q[0][2], q[1][2]) for q in S); lift = 0 if f > 0 else -.905 - foot; k = 1 / (1 + 1.5 * f ** 1.5); c, a, *_ = sprite(S, BACK, (2.6, 2.4), int(px * k), None, 40, **AMB)
        return f > .12, place(c, a, cx + 10 * f, cy - lift * px / R * .98 - 26 * f + 118 * f ** 2.1)
    A, B_, F, J = pmap(with_coat, range(8)), pmap(bare, range(4)), pmap(fly, range(13)), pmap(leap, range(22))
    dt = 2.3 / 22; s += frames(5, 7.3, [q if b else "" for b, q in J]) + ledge + during(0, 3.4, looped(A, .13)) + during(3.4, 5, looped(B_, .13)) + frames(5, 7.3, ["" if b else q for b, q in J]) + frames(3.4, 5.1, F)
    return s


# ============================================================ toma 2: la caída
def near_wall():
    """Frente de un edificio a pocos metros: cuatro pisos que se repiten, con cuartos encendidos detrás de los vidrios."""
    w, h = 184, 208; K = 2; k = R * K; im = Image.new("RGB", (w * k, h * k), (30, 41, 45)); d = ImageDraw.Draw(im); r = random.Random(51); B = lambda a, b, c, e, f: d.rectangle([a * k, b * k, c * k - 1, e * k - 1], fill=f); em = Image.new("L", im.size, 0); de = ImageDraw.Draw(em)
    for fl in range(4):
        y = fl * 52
        for i in range(4):
            x = i * 46 + 5; x1, y0, y1 = x + 36, y + 9, y + 42; on = (fl * 3 + i * 5) % 7 in (0, 3, 4); c = [(222, 176, 112), (160, 204, 170), (134, 182, 190)][(fl + i * 2) % 3]; B(x - 2, y0 - 2, x1 + 2, y1 + 3, (18, 26, 29))
            if on:
                for q in range(33):
                    f = .95 - .5 * q / 33; B(x, y0 + q, x1, y0 + q + 1, tuple(int(v * f) for v in c))
                B(x + 5, y0 + 5, x1 - 5, y1 - 9, tuple(int(v * .6) for v in c)); B(x + 11, y0 + 1.5, x1 - 11, y0 + 2.8, (250, 250, 226)); dk = tuple(int(v * .2) for v in c)
                g = (fl + i) % 4
                if g == 0:                                      # alguien trabaja de noche
                    d.ellipse([(x + 15) * k, (y0 + 9) * k, (x + 20) * k, (y0 + 15) * k], fill=dk); d.polygon([(q[0] * k, q[1] * k) for q in ((x + 11, y1), (x + 12, y0 + 18), (x + 15.5, y0 + 15), (x + 19.5, y0 + 15), (x + 23, y0 + 18), (x + 24, y1))], fill=dk); B(x + 24, y0 + 17, x + 33, y0 + 24, (176, 232, 214)); B(x + 6, y1 - 8, x1, y1, dk)
                elif g == 1:
                    for q in range(5):
                        B(x + 3 + q * 6.4, y1 - 9 - r.uniform(2, 13), x + 8 + q * 6.4, y1, tuple(int(v * r.uniform(.16, .34)) for v in c))
                elif g == 2:
                    for q in range(18):
                        B(x, y0 + 1 + q * 1.8, x1, y0 + 1.9 + q * 1.8, tuple(int(v * .42) for v in c))
                else:
                    B(x, y0, x + 9, y1, tuple(int(v * .5) for v in c)); B(x1 - 8, y0, x1, y1, tuple(int(v * .5) for v in c)); d.polygon([(q[0] * k, q[1] * k) for q in ((x + 17, y0 + 14), (x + 24, y0 + 14), (x + 22, y0 + 8), (x + 19, y0 + 8))], fill=(255, 236, 186)); B(x + 20, y0 + 14, x + 21, y1, dk)
                de.rectangle([x * k, y0 * k, x1 * k, y1 * k], fill=150)
            else:
                for q in range(33):
                    B(x, y0 + q, x1, y0 + q + 1, (12 + q // 3, 24 + q // 2, 29 + q // 2))
                d.polygon([(q[0] * k, q[1] * k) for q in ((x + 8, y0), (x + 16, y0), (x + 4, y1), (x, y1), (x, y0 + 20))], fill=(26, 45, 49)); d.polygon([(q[0] * k, q[1] * k) for q in ((x + 20, y0), (x + 22.5, y0), (x + 11, y1), (x + 8.5, y1))], fill=(30, 50, 54))
            B(x + 17.4, y0, x + 18.6, y1, (20, 29, 32)); B(x, y0 + 21, x1, y0 + 22, (20, 29, 32)); B(x - 2, y1 + 1, x1 + 2, y1 + 3, (66, 84, 84)); B(x - 2, y1 + 3, x1 + 2, y1 + 4.4, (12, 17, 20))
            if (fl * 5 + i * 3) % 4 == 1:
                B(x + 8, y1 - 5, x + 24, y1 + 4, (78, 92, 92)); B(x + 8, y1 - 5, x + 24, y1 - 4.2, (128, 148, 144)); B(x + 9.4, y1 - 3, x + 22.6, y1 + 2.6, (24, 32, 35))
                for q in range(5):
                    B(x + 9.4, y1 - 2.6 + q * 1.1, x + 22.6, y1 - 2.2 + q * 1.1, (70, 84, 84))
        B(0, y + 49, w, y + 52, (52, 68, 69)); B(0, y + 49, w, y + 49.5, (104, 130, 124)); B(0, y, w, y + 1.6, (14, 20, 23))
    B(0, 0, 1.6, h, (92, 122, 116)); B(1.6, 0, 3.4, h, (16, 23, 26)); B(48.2, 0, 50, h, (62, 78, 78)); B(50, 0, 50.8, h, (13, 18, 21)); a = np.asarray(im.resize((w * R, h * R), Image.BOX), float); e = np.asarray(em.resize((w * R, h * R), Image.BOX), float) / 255
    n = np.asarray(Image.fromarray(fbm(w * R, h * R, 61, base=14).astype(F32), "F"), float); a *= (.74 + .5 * n)[..., None]; wr = lambda q, r_: blur(np.concatenate([q[-240:], q, q[:240]]), r_)[240:-240]
    a = sum(np.roll(a, q, 0) for q in range(-3, 4)) / 7      # estela vertical
    a += wr(a * e[..., None], 40) * .5; a *= np.interp(np.arange(w * R) / R, [0, 30, w], [1.05, .9, .6])[None, :, None]
    return a


def falling(t, k=1.):
    """Cae de espaldas, brazos y piernas sueltos; t recorre un vaivén."""
    s, c = np.sin(t * 6.283), np.cos(t * 6.283)
    return pose(up=(-1, 0, -.2 + .03 * s), fwd=(-.2, 0, 1), head=(0, 1, -.3), look=(0, .1, 1), hair=(.1 * c, .75, .8 + .12 * s), ual=(-.9, .3, .5 + .06 * s), fal=(-.4, .5, .9 + .08 * c), uar=(.7, .5, .55 + .06 * c), far=(.3, .7, .9 + .08 * s), thl=(-.12, -1, .32 + .03 * c), shl=(0, -1, .02 - .05 * s), thr=(.12, -1, .62 + .03 * s), shr=(0, -.9, -.42 + .05 * c), ftl=(-.1, -.8, .5), ftr=(.1, -.8, .5))


def shot_fall():
    C = city(23, (-500, 500), (60, 900), lambda x, y: 190); cam = camera((0, 0, 118), 0, -.1, 170, W, 176); far_ = shade(cam, C, dens=520.)
    css.append("@keyframes fb{from{transform:translateY(0)}to{transform:translateY(-208px)}}@keyframes fc{from{transform:translateY(150px)}to{transform:translateY(-320px)}}")
    s = f'<g style="animation:faT {T}s infinite linear">{photo(far_)}</g>'; css.append(f"@keyframes faT{{0%,{8 / T * 100:.2f}%{{transform:translateY(0)}}{13 / T * 100:.2f}%,100%{{transform:translateY(-46px)}}}}")
    w = near_wall(); s += f'<g style="animation:fb 3.6s infinite linear"><g id="nw">{photo(w, 136, 0)}</g><use href="#nw" y="208"/></g>'
    im = Image.new("RGB", (18 * R, 120 * R), (10, 14, 17)); d = ImageDraw.Draw(im); r = random.Random(9)                       # cartel de neón que pasa pegado a la pared
    for j in range(6):
        for _ in range(7):
            x, y = r.uniform(3, 12), j * 19 + r.uniform(4, 16); q = r.random() < .55; d.line([x * R, y * R, (x + (r.uniform(3, 8) if q else 0)) * R, (y + (0 if q else r.uniform(3, 7))) * R], fill=(255, 92, 84), width=6)
    d.rectangle([0, 0, 18 * R - 1, 120 * R - 1], outline=(150, 46, 48), width=3); a = np.asarray(im, float); pad = 80; q = np.zeros((a.shape[0] + 2 * pad, a.shape[1] + 2 * pad, 3)); q[pad:-pad, pad:-pad] = a; gl = blur(q, 26); al = np.clip(gl.max(-1) * 1.5, 0, 130); al[pad:-pad, pad:-pad] = 255; gl[...] = (226, 62, 60); gl[pad:-pad, pad:-pad] = a + blur(a, 5) * .7
    al = np.round(al / 10) * 10; s += f'<g style="animation:fc 5s infinite linear">{image(rgba(gl, al), 117 - 20, 0)}</g>'
    view = np.array([(1, 0, 0), (0, .12, .99), (0, -.99, .12)]); size, px, cx, cy = (2.5, 1.7), 190, 118, 62; lk = dict(key=(-.3, .75, .5), kc=(150, 190, 184), low=(170, 150, 96), amb=.4, rim=1.)
    Q = pmap(lambda i: sprite(skeleton(falling(i / 8)), view, size, px, None, 36, **lk), range(8)); css.append("@keyframes sway{0%,100%{transform:translate(0,-1.5px)}50%{transform:translate(1.5px,2px)}}")
    s += '<g style="animation:sway 4.4s infinite ease-in-out">' + during(8, 11, looped([place(c, a, cx, cy) for c, a, *_ in Q], .12))
    n = fbm(int(size[0] * px * 2) // 2, int(size[1] * px * 2) // 2, 71, base=7, octaves=3); n = (n - n.min()) / (n.max() - n.min())
    def ghost(i):
        c, a, N, _ = Q[(i + 1) % 8]; q = (i + 1) / 17 * 1.08; m = n[:a.shape[0], :a.shape[1]]; on = m < q; band = np.abs(m - q) < 1.2 * np.hypot(*np.gradient(m)); fr = np.clip(1 - np.abs(N[..., 2]), 0, 1) ** 1.8; hi = np.clip(N @ unit((-.4, .7, .5)), 0, 1) ** 10
        col = np.where(on[..., None], np.array([150, 214, 200.]), c); al = np.where(on, np.round((18 + 150 * fr + 110 * hi) / 12) * 12, 255); col = np.where(band[..., None], (136, 212, 186), col); return place(col, a, cx, cy, a * np.where(band, 255, al))
    return s + frames(11, 13, pmap(ghost, range(17))) + "</g>"


# ============================================================ toma 3: el único testigo (cameo)
def shot_witness():
    C = city(31, (-500, 500), (24, 900), lambda x, y: 70 + min(130, y * .5)); bg = shade(camera((4, -8, 122), .22, -.12, 210), C); s = photo(bg)
    view = np.array([(1, 0, 0), (0, .1, .995), (0, -.995, .1)]); px = 176
    def passing(i):
        t = i / 15; p = falling(t * .8); up = unit((-.62, 0, -.78)); p["up"], p["fwd"] = up, unit((-.78, 0, .62)); c, a, N, _ = sprite(skeleton(p), view, (2.1, 2.1), px, None, 40); h, w = a.shape; cx, cy = 208 + 9 * t, -44 + 218 * t; x, y = round((cx - w / R / 2) * R), round((cy - h / R / 2) * R)
        c, a = camo(c, a, N, bg, x, y, 1., 5, 1.25); return image(rgba(posterize(c, 44, 3), a * 255), x / R, y / R)
    s += frames(14.2, 15.8, pmap(passing, range(16)))
    # interior a oscuras: marco, alféizar, taza y lámpara
    k = R * 2; im = Image.new("RGBA", (W * k, H * k)); d = ImageDraw.Draw(im); B = lambda a, b, c, e, f: d.rectangle([a * k, b * k, c * k - 1, e * k - 1], fill=f)
    B(0, 0, 96, 128, (13, 19, 22)); B(96, 0, 101, 128, (26, 36, 39)); B(100.4, 0, 101, 112, (96, 128, 122)); B(236, 0, 240, 112, (17, 24, 27)); B(236, 0, 236.6, 112, (78, 106, 102)); B(100, 0, 320, 9, (12, 17, 20)); B(312, 0, 320, 128, (14, 20, 23)); B(101, 9, 312, 9.7, (60, 82, 80))
    B(96, 109, 320, 128, (20, 28, 31)); B(96, 108.4, 320, 110.4, (70, 94, 90)); B(96, 110.4, 320, 111.2, (8, 12, 14))
    for i in range(12):                                         # persiana recogida
        B(101, 9.7 + i * .9, 312, 10.2 + i * .9, (44, 60, 60) if i % 2 else (22, 31, 33))
    B(270, 99, 279, 108.6, (52, 66, 66)); B(270, 99, 271.4, 108.6, (124, 158, 146)); B(270, 99, 279, 99.8, (150, 184, 170)); d.arc([277 * k, 101 * k, 283 * k, 106 * k], -90, 90, fill=(60, 78, 76), width=8)
    for q in range(5):
        B(286 + q * .7, 107.2 - q * 1.5, 306 - q * .9, 108.5 - q * 1.5, [(46, 58, 60), (92, 104, 96), (38, 50, 54), (74, 60, 52), (58, 72, 72)][q])
    L = np.asarray(im.resize((W * R, H * R), Image.BOX), float); n = fbm(W * R, H * R, 97, base=20)[..., None]; s += image(rgba(posterize(L[..., :3] * (.8 + .4 * n), 40), (L[..., 3] > 128) * 255))
    css.append("@keyframes st{0%{transform:translate(0,0);opacity:0}25%{opacity:.34}100%{transform:translate(3px,-17px);opacity:0}}")
    for i in range(4):
        s += f'<path d="M{273 + i % 2 * 2} 98q-2 -3 0 -6t0 -6" fill="none" stroke="#bfe0d4" stroke-width=".8" style="animation:st 3.2s {-i * .8}s infinite linear"/>'
    # el avatar, espejado: mira hacia el ventanal
    cut = Image.open(ROOT / "assets" / "avatar-cutout.png").convert("RGBA"); cut = cut.crop(cut.getchannel("A").getbbox()).transpose(Image.Transpose.FLIP_LEFT_RIGHT); ch = 108 * R; cw = round(cut.width * ch / cut.height); sm = np.asarray(cut.resize((cw, ch), Image.LANCZOS), float); al = sm[..., 3] > 120; rgb = sm[..., :3]; lum = rgb @ np.array([.3, .59, .11]) / 255; yy, xx = np.mgrid[0:ch, 0:cw]
    kx = xx / cw; key = np.clip(.3 + .85 * kx - np.clip((yy / R - 66) / 60, 0, 1) * .4, .16, 1.1); v = np.clip(lum * key, 0, 1); stops = [(0, (6, 10, 12)), (.18, (18, 28, 32)), (.38, (50, 62, 62)), (.6, (118, 116, 100)), (.85, (196, 184, 154)), (1, (226, 218, 188))]; g = np.stack([np.interp(v, [p for p, _ in stops], [c[i] for _, c in stops]) for i in range(3)], -1); g = lerp(g, rgb * key[..., None], .16)
    soft = blur(lum, 5); rim = np.zeros((ch, cw))
    for q in range(1, 17):
        gap = np.zeros((ch, cw), bool); gap[:, :-q] = ~al[:, q:]; rim = np.maximum(rim, gap * (1 - (q - 1) / 16) ** 1.6)
    rim *= np.clip(.62 + (lum - soft) * 5, .2, 1.15) * (yy / R < 92) * np.clip(kx * 1.5, 0, 1); g = g + (rim[..., None] * np.array([96, 170, 150])); ax_, ay = -1, 14.5; s += image(rgba(posterize(g, 80), al * 255), ax_, ay)
    # en los cristales, la ciudad; y por un instante, algo que cae
    f = ch / 460; Lp = [[(287 - x, y) for x, y in p] for p in ([(84, 184), (89, 178), (130, 172.5), (136, 177), (140, 210), (136, 220), (108, 225), (96, 222), (87, 208)], [(46, 190), (61, 190), (70.5, 195), (74, 211), (65.5, 227), (56, 220), (48, 204)])]
    m = Image.new("L", (cw, ch)); dm = ImageDraw.Draw(m); [dm.polygon([(x * f, y * f) for x, y in p], fill=255) for p in Lp]; m = np.asarray(m) > 128; ref = np.zeros((ch, cw, 3)); small = np.asarray(Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).transpose(Image.Transpose.FLIP_LEFT_RIGHT).crop((300, 60, 980, 460)).resize((round(68 * f * 1.5), round(58 * f * 1.1))), float); y0 = int(170 * f)
    for x0 in (146, 208):
        xi = int(x0 * f); hh_, ww_ = min(small.shape[0], ch - y0), min(small.shape[1], cw - xi); ref[y0:y0 + hh_, xi:xi + ww_] = small[:hh_, :ww_]
    s += image(rgba(posterize(ref * 1.35, 40), m * 150), ax_, ay); defs.append('<clipPath id="gl">' + "".join('<polygon points="' + " ".join(f"{ax_ + x * f / R:.2f},{ay + y * f / R:.2f}" for x, y in p) + '"/>' for p in Lp) + "</clipPath>")
    a, b = 14.35 / T * 100, 15.5 / T * 100; css.append(f"@keyframes gz{{0%,{a:.2f}%{{transform:translateY(-16px)}}{b:.2f}%,100%{{transform:translateY(20px)}}}}"); gx, gy = ax_ + 180 * f / R, ay + 200 * f / R
    return s + f'<g clip-path="url(#gl)"><g style="animation:gz {T}s infinite linear"><ellipse cx="{gx:.1f}" cy="{gy:.1f}" rx="1" ry="4" fill="#c8ffe6" opacity=".5"/><ellipse cx="{gx + 12:.1f}" cy="{gy + 1:.1f}" rx=".7" ry="3.4" fill="#c8ffe6" opacity=".45"/></g></g>'


# ============================================================ toma 4: el vacío
def shot_void():
    C = city(11, (-400, 400), (-330, 330), lambda x, y: 150); bg, street = shade(camera((0, 0, 330), 0, -np.pi / 2 + 1e-4, 230), C, split=True); gr = np.asarray(Image.fromarray(street).resize((W * R, H * R)))
    s = photo(np.where(blur(gr.astype(float), 3)[..., None] > .02, bg, 0), q=66); k = 230 / 330; r = random.Random(4); css.append("@keyframes cv{from{transform:translateY(0)}to{transform:translateY(128px)}}@keyframes ch{from{transform:translateX(0)}to{transform:translateX(320px)}}")
    def lane(at, d, vert, n, dur):
        L_ = 128 if vert else 320; o = ""
        for j in range(n):
            q = (j + r.uniform(-.3, .3)) / n * L_; a, b = ("#fff0c8", "#ff4a3c") if d > 0 else ("#ff4a3c", "#fff0c8")
            for e in (0, -L_):
                y = q + e; o += (f'<path d="M{at - .7} {y:.1f}h1.4v2.9h-1.4z" fill="#0c1214"/><path d="M{at - .7} {y + 2.9:.1f}h.5v.6h-.5zm.9 0h.5v.6h-.5z" fill="{a}"/><path d="M{at - .7} {y - .4:.1f}h.5v.5h-.5zm.9 0h.5v.5h-.5z" fill="{b}"/>' if vert else
                                 f'<path d="M{y:.1f} {at - .7}h2.9v1.4h-2.9z" fill="#0c1214"/><path d="M{y + 2.9:.1f} {at - .7}h.6v.5h-.6zm0 .9h.6v.5h-.6z" fill="{a}"/><path d="M{y - .4:.1f} {at - .7}h.5v.5h-.5zm0 .9h.5v.5h-.5z" fill="{b}"/>')
        return f'<g style="animation:c{"v" if vert else "h"} {dur}s infinite linear{"" if d > 0 else " reverse"}">{o}</g>'
    cars = "".join(lane(160 + x * k, 1 if x < 0 else -1, True, n, dur) for x, n, dur in ((-10, 5, 11), (-4.5, 4, 9), (4.5, 5, 10), (10, 4, 12))) + "".join(lane(64 - y * k, 1 if y < -7 else -1, False, 8, dur) for y, dur in ((-10, 24), (-4, 27)))
    s += cars + photo(np.where(blur((~gr).astype(float), 3)[..., None] > .02, bg, 0), alpha=~gr); n = 40
    def drop(i):
        t = i / (n - 1); z = 1 / (1 + 11 * t ** 2.7); px = max(9, int(156 * z)); w = .28 * np.sin(t * 7); ang = -.5 + 1.5 * t; up, rt = np.array([np.sin(ang), np.cos(ang), 0]), np.array([np.cos(ang), -np.sin(ang), 0]); p = pose(up=up + (0, 0, .12), fwd=(0, 0, 1), head=(0, 1, .1), look=(0, .05, 1), hair=(.12 * np.sin(t * 40), .26, .12), ual=(-1, .32 + w * .3, .3), fal=(-.75, .8, .4), uar=(1, .22 - w * .3, .3), far=(.8, .75, .4), thl=(-.36, -1, .25), shl=(-.08, -1, -.35 + w * .4), thr=(.3, -1, .5), shr=(.05, -.9, -.6 - w * .4), ftl=(-.2, -1, .3), ftr=(.2, -1, .3))
        c, a, N, _ = sprite(skeleton(p), np.eye(3), (2.3, 2.3), px, None, 56, key=(-.45, .5, .6), kc=(150, 188, 184), low=(140, 150, 90), amb=.5, rim=.8); h, w_ = a.shape; cx, cy = 160 + 3 * np.sin(t * 5), 66 + 3 * t; x, y = round((cx - w_ / R / 2) * R), round((cy - h / R / 2) * R); tt = t * 4.6; q = np.interp(tt, [0, .8, 2.2, 3.1, 4.5], [0, 0, 1, 1, 2])
        if q > 0:
            c, a = camo(c, a, N, bg, x, y, q, 9)
        return image(rgba(posterize(c, 44, 3), a * 255), x / R, y / R) if q < 1.98 else ""
    return s + frames(17.5, 22.1, pmap(drop, range(n)))


# ============================================================ toma 5: créditos en código verde
GLYPH = {"A": "0E11111F111111", "B": "1E11111E11111E", "C": "0E11101010110E", "E": "1F10101E10101F", "F": "1F10101E101010", "G": "0E11101713110F", "H": "1111111F111111", "I": "0E04040404040E", "L": "1010101010101F", "M": "111B1515111111", "O": "0E11111111110E", "R": "1E11111E141211", "S": "0F10100E01011E", "T": "1F040404040404", "U": "1111111111110E", " ": "00000000000000",
         "0": "0E11131519110E", "1": "040C040404040E", "2": "0E11010204081F", "3": "1F02040201110E", "4": "02060A121F0202", "5": "1F101E0101110E", "6": "0608101E11110E", "7": "1F010204080808", "8": "0E11110E11110E", "9": "0E11110F01020C"}


def glyphs(txt, x, y, u):
    o = ""
    for ch in txt:
        g = GLYPH[ch]
        for j in range(7):
            b = int(g[j * 2:j * 2 + 2], 16); o += "".join(f"M{x + i * u:g} {y + j * u:g}h{u:g}v{u:g}h-{u:g}z" for i in range(5) if b >> (4 - i) & 1)
        x += 6 * u
    return o


def shot_credits():
    r = random.Random(77); s = f'<rect width="{W}" height="{H}" fill="#020806"/>'; css.append("@keyframes dg{from{transform:translateY(-128px)}to{transform:translateY(0)}}")
    for lay, (u, op, dur, n) in enumerate(((.5, .16, 14, 46), (.75, .2, 9, 24))):                       # columnas de cifras al fondo
        g_ = np.zeros((H * R, W * R), bool); e = round(u * R)
        for i in range(n):
            x = i * W / n + r.uniform(0, 2); y0 = r.uniform(0, 128); m = r.randint(6, 18); t = "".join(r.choice("0123456789") for _ in range(m))
            for j, ch in enumerate(t):
                b = np.array([[int(GLYPH[ch][q * 2:q * 2 + 2], 16) >> (4 - c) & 1 for c in range(5)] for q in range(7)], bool).repeat(e, 0).repeat(e, 1); yi = np.arange(b.shape[0]) + int((y0 + j * u * 9) * R); x_ = int(x * R); b = b[:, :max(0, W * R - x_)]; g_[yi[:, None] % (H * R), x_ + np.arange(b.shape[1])] |= b
        s += f'<g style="animation:dg {dur}s infinite linear"><g id="dg{lay}" opacity="{op}">{image(rgba(np.full(g_.shape + (3,), (63, 216, 132)), g_ * 255))}</g><use href="#dg{lay}" y="128"/></g>'
    lines = (("TESTIGO", 1, 43), ("LUCAS HIMELFARB", 2, 58)); fr = []; n = 16; s += '<ellipse cx="160" cy="64" rx="120" ry="30" fill="url(#cg)"/>'
    for i in range(n):
        o = ""
        for t, u, y in lines:
            k = i / (n - 3) * (len(t) + 3) - 2; q = "".join(c if (j <= k or c == " ") else r.choice("0123456789") for j, c in enumerate(t)); o += glyphs(q, 160 - len(t) * 3 * u, y, u)
        fr.append(f'<path d="{o}" fill="#9dffc4"/>')
    return s + frames(22.9, 24.3, fr) + during(24.3, 26, fr[-1])


# ============================================================ montaje
css.append("@keyframes bk{0%,45%{opacity:.9}50%,100%{opacity:.08}}")
for gid, c, op in (("red", "#ff4038", .9), ("cg", "#1f9a5c", .28)):
    defs.append(f'<radialGradient id="{gid}"><stop offset="0" stop-color="{c}" stop-opacity="{op}"/><stop offset="1" stop-color="{c}" stop-opacity="0"/></radialGradient>')
defs.append('<radialGradient id="vig" cx=".5" cy=".5" r=".75"><stop offset=".5" stop-color="#000" stop-opacity="0"/><stop offset="1" stop-color="#000" stop-opacity=".6"/></radialGradient>')
SHOTS = ((0, 8, shot_ledge), (8, 13, shot_fall), (13, 17.5, shot_witness), (17.5, 22.9, shot_void), (22.9, 26, shot_credits))
for t0, t1, make in SHOTS:
    body.append(during(t0, t1, make()))
body.append(f'<rect width="{W}" height="{H}" fill="url(#vig)"/>')
fd = f"{.5 / T * 100:.2f}"; css.append(f"@keyframes fade{{0%{{opacity:1}}{fd}%{{opacity:0}}{100 - float(fd):.2f}%{{opacity:0}}100%{{opacity:1}}}}")
body.append(f'<rect width="{W}" height="{H}" fill="#020605" opacity="0" style="animation:fade {T}s infinite linear"/>')
body.append(f'<path d="M0 0h{W}v6H0zM0 {H - 6}h{W}v6H0z"/>')
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{OUT_W}" height="{OUT_H}"><defs>{"".join(defs)}</defs>'
       f'<style>{"".join(css)}</style><rect width="{W}" height="{H}" fill="#020605"/>{"".join(body)}</svg>')
out = ROOT / "assets" / "lucas-himelfarb-shell.svg"
out.write_text(svg)
print(f"{out} ({len(svg) // 1024} KB)")
