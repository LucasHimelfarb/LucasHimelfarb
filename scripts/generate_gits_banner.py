#!/usr/bin/env python3
"""Genera assets/lucas-himelfarb-banner-v3.svg: una escena pixel art cyberpunk (Ghost in the
Shell / Blade Runner) con tu avatar integrado como personaje en primer plano.

Uso:
    pip install pillow numpy
    python3 scripts/generate_gits_banner.py

Entrada: assets/avatar-cutout.png (avatar con el fondo removido, RGBA).
Las capas estáticas se rasterizan en numpy y se incrustan como PNG; las
animaciones (llamaradas, reflectores, autos voladores, niebla, lluvia, carteles,
luz sobre el personaje) se hacen con SVG + CSS.
"""
import base64
import io
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
W, H = 320, 128           # resolución "pixel art"
OUT_W, OUT_H = 800, 320   # tamaño mostrado
UP = 2                    # factor de escalado (nearest) de los PNG incrustados
SEED = 2019
rng = np.random.default_rng(SEED)
random.seed(SEED)

css, body, defs = ["image{image-rendering:pixelated}"], [], []
uid = [0]


def nid(prefix):
    uid[0] += 1
    return f"{prefix}{uid[0]}"


# ============================================================ utilidades raster
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16) - .5


def bayer(h, w):
    return np.tile(BAYER, (h // 4 + 1, w // 4 + 1))[:h, :w]


def noise(w, h, gw, gh, seed, tile=False):
    r = np.random.default_rng(seed).random((gh, gw))
    if tile:
        r = np.tile(r, (1, 3))
        im = Image.fromarray((r * 255).astype(np.uint8)).resize((w * 3, h), Image.BICUBIC)
        return np.asarray(im, dtype=float)[:, w:2 * w] / 255
    return np.asarray(Image.fromarray((r * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), dtype=float) / 255


def fbm(w, h, seed, base=6, octaves=4, tile=False):
    out, amp, tot = np.zeros((h, w)), 1.0, 0.0
    for o in range(octaves):
        gw, gh = base * 2 ** o, max(2, base * 2 ** o * h // w)
        out += amp * noise(w, h, gw, gh, seed + o, tile)
        tot += amp
        amp *= .5
    return out / tot


def lerp(a, b, t):
    return a + (b - a) * t


def ramp(t, stops):
    """t: array 0..1, stops: [(pos,(r,g,b)), ...] -> array (...,3)."""
    t = np.clip(t, 0, 1)
    out = np.zeros(t.shape + (3,))
    for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
        m = (t >= p0) & (t <= p1)
        k = ((t - p0) / (p1 - p0))[..., None]
        out[m] = (np.array(c0) + (np.array(c1) - np.array(c0)) * k)[m]
    return out


def posterize(rgb, colors=48, strength=14):
    """Dithering ordenado + paleta adaptativa => look pixel art coherente."""
    h, w, _ = rgb.shape
    x = np.clip(rgb + bayer(h, w)[..., None] * strength, 0, 255).astype(np.uint8)
    q = Image.fromarray(x, "RGB").quantize(colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    return np.asarray(q.convert("RGB"), dtype=float)


def png(im):
    """PNG más liviano sin perder nada: con paleta si los colores (con su alfa) entran en 256."""
    def save(i, **k):
        b = io.BytesIO(); i.save(b, "PNG", optimize=True, **k); return b.getvalue()
    a = np.asarray(im).copy(); a[a[..., 3] == 0] = 0; best = save(Image.fromarray(a, "RGBA"))
    cols, idx = np.unique(a.reshape(-1, 4), axis=0, return_inverse=True)
    if len(cols) <= 256:
        o = np.argsort(cols[:, 3], kind="stable"); rank = np.empty(len(o), int); rank[o] = np.arange(len(o)); cols = cols[o]
        p = Image.fromarray(rank[idx].reshape(a.shape[:2]).astype(np.uint8), "P"); p.putpalette(cols[:, :3].tobytes())
        best = min(best, save(p, transparency=bytes(cols[:, 3].tolist())), key=len)
    return best


def image(rgba, x=0, y=0, attrs="", up=UP):
    """Incrusta un array RGBA (uint8) recortado a su bbox como <image>."""
    a = np.asarray(rgba, dtype=np.uint8)
    ys, xs = np.nonzero(a[..., 3])
    if len(xs) == 0:
        return ""
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop = Image.fromarray(a[y0:y1, x0:x1], "RGBA")
    crop = crop.resize((crop.width * up, crop.height * up), Image.NEAREST)
    uri = base64.b64encode(png(crop)).decode()
    return (f'<image x="{x + x0}" y="{y + y0}" width="{x1 - x0}" height="{y1 - y0}" '
            f'preserveAspectRatio="none" image-rendering="optimizeSpeed" '
            f'href="data:image/png;base64,{uri}"{attrs}/>')


def rgba(rgb, alpha):
    return np.dstack([np.clip(rgb, 0, 255), np.clip(alpha, 0, 255)]).astype(np.uint8)


def rect(x, y, w, h, fill, extra=""):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"{extra}/>'


def hexc(c):
    return "#%02x%02x%02x" % tuple(int(v) for v in c)


yy, xx = np.mgrid[0:H, 0:W]
HORIZON = 98

# ============================================================ 1. cielo + smog
sky = ramp(yy / H, [(0, (4, 7, 12)), (.28, (10, 17, 26)), (.5, (22, 35, 47)),
                    (.68, (54, 72, 81)), (.78, (118, 112, 98)), (1, (58, 66, 70))])
clouds = fbm(W, H, 11, base=5)
band = np.exp(-((yy - 52) / 26) ** 2)
sky += (clouds[..., None] - .45) * band[..., None] * np.array([52, 68, 80])
sky += np.clip(clouds - .55, 0, 1)[..., None] * (yy < 40)[..., None] * np.array([30, 40, 52])


def haze_col(y):
    return ramp(np.clip((y - 30) / (H - 30), 0, 1), [(0, (22, 32, 42)), (.6, (72, 84, 89)), (1, (50, 58, 62))])


# ============================================================ siluetas futuristas
SIL = []                                                 # registro de siluetas, para construirlas después en alta


def silhouette(kind, x, bw, top, flip=False):
    """Máscara (H,W) de un edificio con forma no rectangular."""
    m = np.zeros((H, W), bool)
    bh, spire = H - top, 0
    for r in range(bh):
        y = top + r
        L, R = 0, bw
        if kind == "taper":            # se afina hacia arriba (trapecio) + aguja
            k = max(0, 1 - r / max(1, bh * .55))
            ins = round(bw * .32 * k)
            L, R = ins, bw - ins
        elif kind == "stepped":        # escalonado en 3 niveles
            tier = min(3, r // max(2, bh // 7))
            ins = round((3 - tier) * bw / 8)
            L, R = ins, bw - ins
        elif kind == "slant":          # techo inclinado de un lado
            s_ = max(2, bw * 2 // 3)
            if r < s_:
                R = max(2, round(bw * (r + 1) / s_))
        elif kind == "chamfer":        # esquinas cortadas a 45°
            c = max(2, bw // 3)
            if r < c:
                L, R = c - r, bw - (c - r)
        elif kind == "needle":         # torre fina con cuerpo superior más angosto
            if r < bh * .4:
                ins = max(1, bw // 2 - 2)
                L, R = ins, bw - ins
        if flip:
            L, R = bw - R, bw - L
        xa, xb = max(0, x + L), min(W, x + R)
        if xb > xa:
            m[y, xa:xb] = True
    if kind in ("taper", "needle"):  # aguja
        cx = x + bw // 2
        if 0 <= cx < W:
            spire = random.randint(4, 9)
            m[max(0, top - spire):top, cx] = True
    SIL.append(dict(kind=kind, x=x, bw=bw, top=top, flip=flip, spire=spire))
    return m


KINDS = ["taper", "stepped", "slant", "chamfer", "needle"]

# ============================================================ 2. megaestructuras lejanas
far = np.zeros((H, W)); far_lights = np.zeros((H, W))
stacks = []
x = -4
while x < W:
    bw = random.randint(6, 16)
    top = random.randint(42, 86)
    kind = random.choice(KINDS)
    if random.random() < .14:
        top, kind, bw = random.randint(12, 28), random.choice(["taper", "needle", "stepped"]), random.randint(10, 18)
    m = silhouette(kind, x, bw, top, flip=random.random() < .5)
    m[HORIZON + 30:] = False
    far[m] = 1
    lit = m & (np.roll(m, 1, 1)) & (np.roll(m, -1, 1)) & (yy % 2 == 0) & (yy < HORIZON)
    far_lights[lit & (rng.random((H, W)) < .06)] = rng.uniform(.4, 1)
    x += bw + random.randint(-3, 2)
for sx in [24, 66, 118]:
    far[HORIZON - 14:HORIZON + 30, sx:sx + 2] = 1  # chimeneas de las llamaradas
    stacks.append(sx)
stacks = sorted(set([24, 66, 118]))
FAR_B, SIL = SIL, []

far_col = lerp(np.array([16, 24, 32]), haze_col(yy), .55)
scene = np.where(far[..., None] > 0, far_col, sky)
lights_col = np.array([214, 178, 122])
scene = np.where(far_lights[..., None] > 0, lerp(far_col, lights_col, far_lights[..., None] * .7), scene)

# resplandor del horizonte sobre todo
glow = np.exp(-((yy - HORIZON) / 18) ** 2)[..., None] * np.array([40, 34, 22])
# ============================================================ arquitectura en alta resolución
# Las siluetas salen de silhouette() (SIL las registra); acá se construyen a CR píxeles por unidad:
# dos caras por torre, ventanas mínimas (lo que da la escala), pilastras, entrepisos técnicos y remates.
CR = 3
CY_, CX_ = np.mgrid[0:H * CR, 0:W * CR]
UX, UY = (CX_ + .5) / CR, (CY_ + .5) / CR                # centro de cada píxel en unidades de escena
HAZE_HD = haze_col(UY)


def edges(b):
    """Bordes izquierdo y derecho de la silueta para cada altura (en unidades), sin escalones de píxel."""
    bw, bh = b["bw"], H - b["top"]
    r = (np.arange(H * CR) + .5) / CR - b["top"]
    L, R_ = np.zeros_like(r), np.full_like(r, float(bw))
    if b["kind"] == "taper":
        ins = .32 * bw * np.clip(1 - r / max(1, bh * .55), 0, 1); L, R_ = ins, bw - ins
    elif b["kind"] == "stepped":
        ins = (3 - np.minimum(3, np.floor(r / max(2, bh // 7)))) * bw / 8; L, R_ = ins, bw - ins
    elif b["kind"] == "slant":
        R_ = np.clip(bw * r / max(2, bw * 2 // 3), 1.2, bw)
    elif b["kind"] == "chamfer":
        ins = np.clip(max(2, bw // 3) - r, 0, None); L, R_ = ins, bw - ins
    elif b["kind"] == "needle":
        ins = np.where(r < bh * .4, max(1, bw // 2 - 2), 0); L, R_ = ins, bw - ins
    if b["flip"]:
        L, R_ = bw - R_, bw - L
    on = r >= 0
    return b["x"] + np.where(on, L, 1e6), b["x"] + np.where(on, R_, -1e6)


def raise_tower(rgb, alpha, b, depth, seed, flick_hd=None):
    """Pinta una torre. depth: 0 = primer plano de la ciudad .. 1 = perdida en la bruma."""
    r_ = np.random.default_rng(seed)
    L, R_ = edges(b)
    L, R_ = L[:, None], R_[:, None]
    m = (UX >= L) & (UX < R_)
    if not m.any():
        return
    t = (UX - L) / np.maximum(R_ - L, .1)
    v = UY - b["top"]
    corner = r_.uniform(.6, .74) if not b["flip"] else r_.uniform(.28, .4)      # arista: dos caras, una en sombra
    side = t > corner if not b["flip"] else t < corner
    base = np.array(b["base"], float)
    c = np.broadcast_to(base * 1.5 + 4, rgb.shape).copy()
    c *= np.where(side, .5, 1.12 - .25 * t)[..., None]
    style = r_.integers(0, 3)
    pitch = r_.choice([1.0, 1.34, 1.67])                                          # altura de piso
    bay = r_.choice([1.34, 1.67, 2.0])
    bx_ = (UX - b["x"]) % bay
    if style == 0:                                                                # pilastras verticales
        c = np.where((bx_ < .4)[..., None], c * 1.5, c * .92)
    elif style == 1:                                                              # losas horizontales
        c = np.where(((v % pitch) < .34)[..., None], c * 1.45, c * .9)
    else:                                                                         # paneles
        c *= (.86 + .3 * (((np.floor(UX / 2.4) * 7 + np.floor(v / 4.1) * 13) % 5) / 4))[..., None]
    # entrepisos técnicos: franjas hundidas con luz de servicio
    gap = r_.uniform(11, 17)
    belt = ((v + 3) % gap < 1.34) & (v > 5)
    c = np.where(belt[..., None], c * .45, c)
    # ventanas: racimos encendidos por zonas, algunos pisos enteros
    fl, by_ = np.floor(v / pitch).astype(int), np.floor((UX - b["x"]) / bay).astype(int)
    H1 = r_.random((400, 64)); H2 = r_.random((400, 64)); HF = r_.random(400); zone = r_.random((60, 12))
    fi, bi = np.clip(fl, 0, 399), np.clip(by_, 0, 63)
    p = .07 + .36 * zone[np.clip(fi // 7, 0, 59), np.clip(bi // 4, 0, 11)] ** 2.2 + (HF[fi] > .955) * .6
    slot = ((v % pitch) >= .5 * pitch) & ((v % pitch) < .5 * pitch + .34) & (bx_ >= .55) & (bx_ < (1.0 if style != 1 else bay - .3))
    win = m & slot & ~belt & (v > 2) & (H1[fi, bi] < p * np.where(side, .55, 1)) & (t > .06) & (t < .95)
    cool = H2[fi, bi] < .16
    lum_ = (.35 + .65 * H2[fi, bi])[..., None]
    wcol = np.where(cool[..., None], np.array([140, 186, 200.]), np.array([222, 170, 104.]))
    c = np.where(win[..., None], lerp(c, wcol, lum_ * .88), c)
    # canto iluminado y remate
    le = m & (UX - L < .34); re = m & (R_ - UX < .34)
    c[le] = c[le] * .5 + np.array([44, 58, 66]) * .8
    c[re] = c[re] * .6 + np.array([20, 27, 33]) * .6
    top_ = m & ~np.roll(m, 1, 0)
    c[top_] = (92, 108, 114)
    c[m & np.roll(top_, 2, 0)] *= .55                                             # sombra del parapeto
    # la bruma sube desde la calle y lava lo que está lejos
    fog = np.clip(depth + (1 - depth) * np.clip((UY - 74) / 58, 0, 1) ** 1.15 * .8, 0, 1)[..., None]
    c = lerp(c, HAZE_HD, fog)
    rgb[m] = c[m]; alpha[m] = 255
    if flick_hd is not None:                                                      # unas pocas que se prenden y apagan
        f = win & (H1[fi, bi] < .012)
        for k_ in (0, 1):
            g = f & (bi % 2 == k_)
            flick_hd[k_][m] = 0
            flick_hd[k_][g] = tuple(c[m].max(0).clip(0, 90)) + (0,)
            flick_hd[k_][g] = (18, 22, 26, 255)
    # remates: antenas, casilla de máquinas y tanque
    def bar(x0, y0, x1, y1, col):
        q = (UX >= x0) & (UX < x1) & (UY >= y0) & (UY < y1)
        rgb[q] = lerp(np.array(col, float)[None], HAZE_HD[q], depth); alpha[q] = 255
    if b["kind"] in ("chamfer", "stepped", "needle", "taper"):
        cx_ = b["x"] + b["bw"] / 2
        n_ = b.get("spire", 0) or r_.integers(3, 7)
        bar(cx_ - .17, b["top"] - n_, cx_ + .17, b["top"], (58, 70, 78))
        for q in range(r_.integers(1, 4)):
            ox_ = r_.uniform(-.2, .2) * b["bw"] * (.5 if b["kind"] in ("taper", "needle") else 1)
            bar(cx_ + ox_, b["top"] - r_.uniform(1, n_ * .6), cx_ + ox_ + .34, b["top"], (44, 54, 62))
        for q in (.35, .6):                                                       # travesaños
            bar(cx_ - .7, b["top"] - n_ * q, cx_ + .7, b["top"] - n_ * q + .34, (50, 62, 70))


def colossus(rgb, alpha, x, w, top, seed, depth):
    """Megaestructura brutalista: torre con contrafuertes, hombros escalonados y una ranura central de luz."""
    r_ = np.random.default_rng(seed)
    cx_ = x + w / 2
    v = UY - top
    half = w * (.2 + .1 * (v > 6) + .08 * (v > 17) + .06 * (v > 30)) + np.clip(v - 34, 0, None) * .12
    d_ = np.abs(UX - cx_)
    m = (v >= 0) & (d_ < half)
    c = np.broadcast_to(np.array([20, 28, 36.]), rgb.shape).copy()
    c *= np.where(UX > cx_, .62, 1.15)[..., None]
    rib = ((UX - cx_ + 50) % 3.34) < 1.0
    c = np.where(rib[..., None], c * 1.45, c * .85)
    c = np.where(((v % 13) < 1)[..., None], c * .5, c)                            # juntas entre bloques
    slit = (d_ < w * .035) & (v > 5)
    c = np.where(slit[..., None], lerp(np.array([206, 168, 112.]), np.array([40, 48, 54.]), np.clip(v / 60, 0, 1)[..., None]), c)
    cell = r_.random(400)[np.clip(np.floor(v * 1.2), 0, 399).astype(int)]         # la ranura es una pila de pisos
    c = np.where((slit & ((cell < .3) | (np.floor(v * CR) % 3 == 0) | (d_ < .2)))[..., None], c * .55, c)
    n = r_.random(rgb.shape[:2])
    win = m & ~rib & (CY_ % 3 == 1) & (n < .05 + .05 * (np.floor(v / 9) % 3 == 0))
    c = np.where(win[..., None], np.array([206, 166, 112.]), c)
    edge = m & ((half - d_ < .34) | ~np.roll(m, 1, 0))
    c[edge] = (76, 92, 100)
    fog = np.clip(depth + (1 - depth) * np.clip((UY - 40) / 62, 0, 1), 0, 1)[..., None]
    c = lerp(c, HAZE_HD, fog)
    rgb[m] = c[m]; alpha[m] = 255
    for ox_, h_ in ((-.09, 7), (.0, 11), (.09, 5)):                               # mástiles
        q = (np.abs(UX - cx_ - ox_ * w) < .17) & (UY < top) & (UY > top - h_)
        rgb[q] = lerp(np.array([60, 74, 82.]), HAZE_HD[q], depth); alpha[q] = 255


def hd_image(rgb, alpha, colors, extra=""):
    lay = posterize(rgb, colors, 5)
    return f'<g transform="scale({1 / CR:.5f})"{extra}>{image(rgba(lay, alpha), up=1)}</g>'


def city_far():
    """Fondo: colosos casi disueltos en la bruma y, delante, la hilera lejana de torres."""
    rgb, al = np.zeros((H * CR, W * CR, 3)), np.zeros((H * CR, W * CR))
    for i, (x_, w_, top_, dep) in enumerate(((-12, 40, 34, .6), (68, 34, 17, .56), (184, 46, 13, .5), (34, 30, 28, .5), (228, 38, 30, .56))):
        colossus(rgb, al, x_, w_, top_, 700 + i, dep)
    for i, b in enumerate(FAR_B):
        raise_tower(rgb, al, dict(b, base=(16, 23, 30)), .46, 720 + i)
    for sx in stacks:                                                             # chimeneas de las llamaradas
        q = (UX >= sx - .3) & (UX < sx + 2.3) & (UY >= HORIZON - 14)
        rgb[q] = lerp(np.array([30, 38, 44.]), HAZE_HD[q], .35); al[q] = 255
        q2 = q & ((UY - HORIZON + 14) % 4 < .67)
        rgb[q2] = lerp(np.array([92, 82, 68.]), HAZE_HD[q2], .3)
    return hd_image(rgb, al, 56)


def pyramid(rgb, alpha):
    """La arcología: terrazas con cornisa, contrafuertes, hileras de ventanas y un eje de ascensores."""
    r_ = np.random.default_rng(777)
    v = UY - PYR_TOP
    step = np.floor(v / 5)
    f_ = (v % 5) / 5
    half = PYR_HALF0 + step * 3 + f_ * 1.6
    d_ = np.abs(UX - PYR_C)
    m = (v >= 0) & (d_ < half)
    c = np.broadcast_to(np.array([24, 31, 39.]), rgb.shape).copy()
    c *= np.where(UX < PYR_C, 1.25, .66)[..., None] * (1.12 - .3 * f_)[..., None]
    rib = (d_ % 3.0) < .67
    c = np.where(rib[..., None], c * 1.4, c)
    ledge = f_ < .1
    c = np.where(ledge[..., None], np.where((UX < PYR_C)[..., None], np.array([156, 148, 124.]), np.array([92, 92, 84.])), c)
    c = np.where(((f_ >= .1) & (f_ < .2))[..., None], c * .4, c)                  # sombra bajo la cornisa
    n = r_.random((H * CR, W * CR))
    row = (np.floor(v * CR) % 5 == 3) | (np.floor(v * CR) % 5 == 1) & (step % 2 == 0)
    win = m & ~rib & row & (f_ > .25) & (n < .34) & (CX_ % 2 == 0)
    c = np.where(win[..., None], lerp(c, np.array([224, 172, 106.]), (.35 + .6 * r_.random((H * CR, W * CR)))[..., None]), c)
    shaft = (d_ < 1.0) & (v > 3)
    c = np.where(shaft[..., None], np.array([40, 50, 56.]), c)
    c = np.where((shaft & (d_ < .34))[..., None], np.where((np.floor(v * CR) % 4 < 2)[..., None], np.array([150, 176, 180.]), np.array([70, 88, 94.])), c)
    edge = m & (half - d_ < .34)
    c[edge] = (92, 108, 114)
    fog = (np.clip((UY - 80) / 52, 0, 1) * .7)[..., None]
    c = lerp(c, HAZE_HD, fog)
    rgb[m] = c[m]; alpha[m] = 255
    for hw_, h_ in ((1.7, 4), (.67, 9), (.2, 13)):                                # aguja escalonada
        q = (d_ < hw_) & (v < 0) & (v >= -h_)
        rgb[q] = np.where((UX[q] < PYR_C)[..., None], np.array([70, 84, 92.]), np.array([34, 42, 50.])); alpha[q] = 255


SPARK_AT = None


def city_mid():
    """Ciudad cercana: pirámide, torres, pasarelas y carteles. Devuelve (svg, máscara para la luz del holograma)."""
    global SPARK_AT
    rgb, al = np.zeros((H * CR, W * CR, 3)), np.zeros((H * CR, W * CR))
    flick_hd = [np.zeros((H * CR, W * CR, 4)) for _ in (0, 1)]
    pyramid(rgb, al)
    order = sorted(range(len(MID_B)), key=lambda i: MID_B[i]["top"])              # las altas, atrás
    for i in order:
        raise_tower(rgb, al, MID_B[i], .0, 800 + i, flick_hd)
    im = Image.fromarray(rgba(rgb, al), "RGBA"); d = ImageDraw.Draw(im)
    r_ = random.Random(91)
    tall = sorted((b for b in MID_B if b["top"] < 84 and b["bw"] >= 9 and 0 < b["x"] < 236), key=lambda b: b["x"])
    # pasarelas con luz entre torres vecinas
    for a, b in zip(tall, tall[1:]):
        y = max(a["top"], b["top"]) + r_.uniform(9, 14)
        row = min(H * CR - 1, int(y * CR))
        x0, x1 = edges(a)[1][row], edges(b)[0][row]                              # bordes reales a esa altura
        if 1 <= x1 - x0 < 16 and y < 100:
            d.rectangle([x0 * CR, y * CR, x1 * CR, y * CR + 4], fill=(20, 27, 33, 255))
            d.line([x0 * CR, y * CR, x1 * CR, y * CR], fill=(78, 94, 100, 255))
            for q in range(int(x0 * CR), int(x1 * CR), 3):
                d.point((q, y * CR + 2), fill=(214, 170, 110, 255))
    signs = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(signs)   # capa aparte: conserva su color
    # carteles verticales de neón, gastados, con caracteres inventados
    for b, col in zip(tall[1::2], ((176, 72, 70), (112, 164, 176), (190, 136, 78), (150, 84, 96))):
        x = int((b["x"] + b["bw"] * (.2 if not b["flip"] else .74)) * CR); y = int((b["top"] + 13) * CR)
        n_ = r_.randint(4, 6)
        d.rectangle([x - 1, y - 2, x + 6, y + n_ * 8], fill=(12, 16, 21, 255), outline=tuple(int(v * .45) for v in col) + (255,))
        for j in range(n_):
            for q in range(3):
                yy_ = y + j * 8 + q * 2
                d.line([x + 1 + r_.randint(0, 1), yy_, x + 3 + r_.randint(0, 2), yy_], fill=col + (255,))
            xx_ = x + r_.randint(2, 4)
            d.line([xx_, y + j * 8, xx_, y + j * 8 + 5], fill=tuple(min(255, int(v * 1.25)) for v in col) + (255,))
    # firma: una chispa ámbar en lo alto de una torre
    b = min(tall, key=lambda b: abs(b["x"] + b["bw"] / 2 - 100))
    SPARK_AT = (b["x"] + b["bw"] / 2, b["top"] + 8)
    a = np.asarray(im, float)
    svg_ = hd_image(a[..., :3], a[..., 3], 72)
    svg_ += f'<g transform="scale({1 / CR:.5f})">{image(np.asarray(signs), up=1)}</g>'
    for k_, dur in ((0, 9), (1, 13)):
        svg_ += (f'<g transform="scale({1 / CR:.5f})" style="animation:wfl {dur}s infinite steps(1)">'
                 f'{image(flick_hd[k_].astype(np.uint8), up=1)}</g>')
    return svg_, a[..., 3] > 0


def spark_sign():
    x, y = SPARK_AT
    rays = "".join(f'<line x1="{x}" y1="{y}" x2="{x + np.cos(a) * r_:.2f}" y2="{y + np.sin(a) * r_:.2f}"/>'
                   for a, r_ in zip(np.arange(8) * np.pi / 4 + .13, (2.1, 1.7) * 4))
    defs.append('<radialGradient id="spk"><stop offset="0" stop-color="#d97757" stop-opacity=".5"/>'
                '<stop offset="1" stop-color="#d97757" stop-opacity="0"/></radialGradient>')
    css.append("@keyframes spk{0%,100%{opacity:.95}46%{opacity:.95}47%{opacity:.4}48%{opacity:.9}50%{opacity:.5}51%{opacity:.95}}")
    return (f'<g style="animation:spk 8s infinite linear"><circle cx="{x}" cy="{y}" r="7" fill="url(#spk)"/>'
            f'<g stroke="#e39a78" stroke-width=".55" shape-rendering="auto">{rays}</g></g>')


def holo_spill(mask):
    """Luz del holograma sobre las aristas y techos que lo miran; se atenúa con la distancia."""
    left = mask & ~np.roll(mask, 1, 1); right = mask & ~np.roll(mask, -1, 1); top_ = mask & ~np.roll(mask, 1, 0)
    e = np.zeros(mask.shape)
    for b in MID_B:                                                               # arista de cada torre que da a la luz
        L, R_ = edges(b)
        toL = b["x"] + b["bw"] / 2 > HOLO_CX
        E_ = (L if toL else R_)[:, None]
        q = (UX - E_) if toL else (E_ - UX)
        w_ = np.clip(1 - q / 2.6, 0, 1) * (q >= 0)
        e = np.where(mask & (UX >= L[:, None]) & (UX < R_[:, None]), w_ * .75, e)
        t_ = np.abs(UY - b["top"] - .2) < .5
        e = np.maximum(e, (t_ & (UX >= L[:, None]) & (UX < R_[:, None])) * .9)
    dist = np.hypot((UX - HOLO_CX) / 92, (UY - HOLO_CY) / 62)
    e = e * np.clip(1 - dist, 0, 1) ** 1.1 * mask
    return np.round(e * 10) / 10


hd_ = lambda a: np.dstack([np.asarray(Image.fromarray(a[..., i].astype(np.float32), "F").resize((W * CR, H * CR), Image.BICUBIC)) for i in range(3)]).astype(float)
body.append(f'<g transform="scale({1 / CR:.5f})">{image(rgba(posterize(hd_(sky + glow * .6), 64, 5), np.full((H * CR, W * CR), 255)), up=1)}</g>')
body.append(city_far())

# ============================================================ 3. llamaradas (animadas)
css.append("@keyframes flare{0%,100%{transform:scale(.6,.3);opacity:0}5%{transform:scale(1,1);opacity:1}"
           "18%{transform:scale(.9,.8);opacity:.95}26%{transform:scale(.6,.35);opacity:.5}32%{transform:scale(.5,.2);opacity:0}}"
           "@keyframes fglow{0%,100%{opacity:.05}8%{opacity:.4}25%{opacity:.1}}"
           "@keyframes flk{0%,12.49%{opacity:1}12.5%,100%{opacity:0}}")
defs.append('<radialGradient id="fg"><stop offset="0" stop-color="#d9a066" stop-opacity=".8"/>'
            '<stop offset="1" stop-color="#a8623a" stop-opacity="0"/></radialGradient>')


def flame_frames(n=8, res=4, w=12, h=18):
    """Gas quemándose en la punta de una chimenea: lenguas que suben, se angostan y se cortan."""
    gy, gx = np.mgrid[0:h * res, 0:w * res]; s = 1 - (gy + .5) / (h * res); x = (gx + .5) / res - w / 2; out = []
    big, sm = fbm(w * res, h * res * 2, 531, base=3, octaves=3), fbm(w * res, h * res * 2, 537, base=7, octaves=2)
    loop = lambda t, o: np.roll(np.where(np.arange(t.shape[0])[:, None] < t.shape[0], lerp(t, np.roll(t, t.shape[0] // 2, 0), (.5 + .5 * np.cos(np.arange(t.shape[0]) / t.shape[0] * 2 * np.pi))[:, None]), t), -o, 0)[:h * res]
    for f in range(n):
        o = round(f / n * h * res * 2); a, b = loop(big, o), loop(sm, o)
        c = x - (a - .5) * 6.5 * s ** 1.3 - 1.6 * s ** 2; wid = 3.4 * np.clip(s * 7 + .35, 0, 1) * (1 - s) ** .75 + .1
        e = 1 - np.abs(c) / wid - (b - .42) * 2.1 * s - .25 * s
        col = ramp(np.clip(e, 0, 1), [(0, (120, 48, 24)), (.22, (190, 92, 38)), (.5, (228, 156, 74)), (.8, (246, 220, 168)), (1, (250, 238, 210))])
        out.append(rgba(posterize(col, 24, 4), (e > .04) * np.where(e < .2, 170, 245)))
    return out, w, h


FLAME, FW_, FH_ = flame_frames()
for i, sx in enumerate(stacks):
    dur, dl = random.uniform(5, 8), random.uniform(0, 5)
    top = HORIZON - 14
    body.append(f'<ellipse cx="{sx + 1}" cy="{top - 4}" rx="18" ry="14" fill="url(#fg)" '
                f'style="animation:fglow {dur:.1f}s {-dl:.1f}s infinite"/>')
    fr = "".join(f'<g opacity="{int(j == 0)}" style="animation:flk .8s {(j - 8) * .1:.1f}s infinite steps(1)"><g transform="translate({sx + 1 - FW_ / 2} {top - FH_}) scale(.25)">{image(q, up=1)}</g></g>' for j, q in enumerate(FLAME))
    body.append(f'<g opacity="0" style="transform-origin:{sx + 1}px {top}px;animation:flare {dur:.1f}s {-dl:.1f}s infinite">{fr}</g>')

# ============================================================ 4. reflectores desde la ciudad
def beam(length, w0, w1, seed, peak, res=2, color=(208, 222, 236)):
    """Haz de luz visto a través de la bruma, hacia +x: centro denso, bordes que se deshacen, humo adentro."""
    h2 = w1 * 1.5; w_, h_ = round(length * res), round(2 * h2 * res); y, x = np.mgrid[0:h_, 0:w_]; t = (x + .5) / w_; y = (y + .5) / res - h2
    s = w0 + (w1 - w0) * t; q = np.abs(y) / s
    n = np.clip((fbm(w_, h_, seed, base=7, octaves=4) - .5) * 2.2 + .5, 0, 1)
    a = (.62 * np.exp(-(q / .62) ** 2) + .38 * np.exp(-(q / .26) ** 2)) * (1 - t) ** 1.5 * (1 - (1 - np.minimum(1, t * 14)) * .3) * (.5 + .75 * n)
    return f'<g transform="translate(0 {-h2:g}) scale({1 / res:g})">{image(rgba(np.broadcast_to(np.array(color, float), (h_, w_, 3)), np.round(a * peak * 255)), up=1)}</g>'


for i, (ox, d, a0, a1) in enumerate([(52, 11, -28, 10), (138, 14, 18, -16), (206, 9, -10, 22)]):
    k = nid("sw")
    css.append(f"@keyframes {k}{{0%,100%{{transform:rotate({a0}deg)}}50%{{transform:rotate({a1}deg)}}}}")
    body.append(f'<g style="transform-origin:{ox}px 110px;animation:{k} {d}s infinite ease-in-out">'
                f'<g transform="translate({ox} 110) rotate(-90)">{beam(136, 1.2, 13, 520 + i, .62)}</g></g>')


def curve(pts, n=14):
    """Curva suave (Catmull-Rom abierta) por los puntos."""
    p = np.array([pts[0]] + list(pts) + [pts[-1]], float); out = []
    for i in range(1, len(p) - 2):
        a, b, c, e = p[i - 1], p[i], p[i + 1], p[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(tuple(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t * t + (3 * b - a - 3 * c + e) * t ** 3)))
    return out + [tuple(p[-1])]


# ============================================================ autos voladores policiales
# Perfil de 88x30 unidades de diseño (1 = 0.5 unidades de escena), dibujado muy grande y reducido a CAR_R
# píxeles por unidad de escena. La propulsión va empotrada en la panza: persianas de acero que orientan el
# empuje. Lo único que se ve es la brasa entre las láminas y una cortina tenue de aire caliente.
CAR_W, CAR_H, CAR_PX = 88, 30, .5
CAR_R = 5
STROKES = {"P": [[(0, 1), (0, 0), (.62, 0), (.62, .52), (0, .52)], [(0, 0), (0, 1)]], "O": [[(0, 0), (.64, 0), (.64, 1), (0, 1), (0, 0), (.64, 0)]],
           "L": [[(0, 0), (0, 1), (.58, 1)]], "I": [[(.1, 0), (.1, 1)]], "C": [[(.64, 0), (0, 0), (0, 1), (.64, 1)]],
           "E": [[(.6, 0), (0, 0), (0, 1), (.6, 1)], [(0, .5), (.5, .5)]], "2": [[(0, 0), (.6, 0), (.6, .5), (0, .5), (0, 1), (.6, 1)]],
           "6": [[(.6, 0), (0, 0), (0, 1), (.6, 1), (.6, .5), (0, .5)]], "3": [[(0, 0), (.6, 0), (.6, 1), (0, 1)], [(.1, .5), (.6, .5)]],
           "5": [[(.6, 0), (0, 0), (0, .5), (.6, .5), (.6, 1), (0, 1)]], "4": [[(0, 0), (0, .55), (.6, .55)], [(.6, 0), (.6, 1)]], "-": [[(.1, .5), (.5, .5)]]}
VENTS = ((11, 26), (60, 73))                             # bancos de persianas de empuje en la panza


class Hull:
    """Lienzo grande en unidades de diseño: planos con degradé vertical, líneas y ruido de chapa."""
    K = 20

    def __init__(self):
        self.im = Image.new("RGBA", (CAR_W * self.K, CAR_H * self.K), (0, 0, 0, 0))

    def pts(self, p):
        return [(x * self.K, y * self.K) for x, y in p]

    def fill(self, p, top, bot=None, alpha=1.0):
        m = Image.new("L", self.im.size, 0); ImageDraw.Draw(m).polygon(self.pts(p), fill=255)
        y0, y1 = min(q[1] for q in p), max(q[1] for q in p); bot = top if bot is None else bot
        t = np.clip(((np.arange(self.im.height) + .5) / self.K - y0) / max(.01, y1 - y0), 0, 1)[:, None]
        col = np.repeat((np.array(top, float) * (1 - t) + np.array(bot, float) * t)[:, None], self.im.width, 1)
        a = np.asarray(self.im, float).copy(); q = (np.asarray(m, float) / 255 * alpha)[..., None]
        a[..., :3] = np.where(a[..., 3:] > 0, a[..., :3] * (1 - q) + col * q, col); a[..., 3:] = np.maximum(a[..., 3:], q * 255)
        self.im = Image.fromarray(a.astype(np.uint8), "RGBA")

    def line(self, p, c, w=.3):
        ImageDraw.Draw(self.im).line(self.pts(p), fill=tuple(c) + (255,), width=max(1, round(w * self.K)), joint="curve")

    def disc(self, x, y, r, c):
        k = self.K; ImageDraw.Draw(self.im).ellipse([(x - r) * k, (y - r) * k, (x + r) * k, (y + r) * k], fill=tuple(c) + (255,))

    def text(self, s, x, y, h, c, w):
        for ch in s:
            for st in STROKES[ch]:
                self.line([(x + a * h, y + b * h) for a, b in st], c, w)
            x += h * (.5 if ch == "I" else .96)


def car_sprite(ltr):
    """Patrullero aéreo: cuña blindada de planos rectos, sin ruedas a la vista. La panza descarga por dos bancos de persianas."""
    h = Hull(); seam = (7, 10, 13)
    # aletas de cola, la lejana y la cercana
    h.fill([(3.6, 7), (7, 7), (15, 11.6), (7, 12)], (32, 40, 47), (18, 23, 28)); h.fill([(1.6, 5.6), (5.8, 5.6), (17, 11.6), (6.4, 12.6)], (58, 70, 79), (24, 30, 36))
    h.line([(1.6, 5.6), (5.8, 5.6), (16.6, 11.4)], (122, 138, 146), .28); h.line([(4.4, 7.6), (8.4, 11.6)], seam, .2)
    # tobera trasera: rectangular, plana, con la brasa al fondo
    h.fill([(.6, 14.6), (5, 13.4), (5, 19), (1.2, 18.4)], (50, 60, 67), (16, 20, 25)); h.fill([(.6, 15.5), (2.2, 15.2), (2.4, 17.7), (1.1, 17.6)], (132, 70, 36), (74, 34, 22)); h.line([(.8, 16.5), (4.4, 16.3)], seam, .3)
    # casco: planta alta, flanco y panza metida hacia adentro
    top = [(3.6, 13.6), (8, 11.8), (21, 10.4), (31.5, 9.4), (41, 5), (50.5, 4.5), (57, 6.2), (68, 11.6), (80, 15.4), (87.4, 18.4)]
    h.fill(top + [(87.6, 19.3), (62, 18.2), (30, 16.4), (3.4, 16)], (62, 75, 85), (34, 42, 50))
    h.fill([(3.4, 16), (30, 16.4), (62, 18.2), (87.6, 19.3), (82, 21.6), (74, 22.8), (12, 22.8), (4.6, 20)], (26, 33, 40), (12, 16, 20))
    h.fill([(7.4, 21.4), (79, 22), (75.4, 24.8), (10.4, 24.8)], (31, 39, 46), (17, 22, 27)); h.line([(10.4, 24.7), (75.4, 24.7)], (62, 74, 82), .26); h.line([(7.4, 21.5), (79, 22)], seam, .22)
    h.fill([(57, 6.2), (68, 11.6), (80, 15.4), (87.4, 18.4), (72, 16), (63, 12.4)], (104, 119, 127), (58, 70, 78))                    # capó, mira al cielo
    h.fill([(8, 11.8), (21, 10.4), (31.5, 9.4), (33.4, 11.4), (10, 13.4)], (90, 104, 112), (50, 61, 69))                            # tapa del motor
    for q in range(7):
        h.line([(12 + q * 2.4, 12.6 - q * .2), (13.4 + q * 2.4, 11.6 - q * .2)], seam, .5)
    h.line([(3.5, 16), (30, 16.4)], (92, 107, 115), .22); h.line([(62, 18.2), (87.4, 19.2)], (104, 120, 128), .22)
    # cabina: vidrios planos, casi negros
    h.fill([(33.6, 10.8), (41.6, 6), (50.2, 5.5), (56.2, 7), (64.4, 11.6), (63, 12.2), (34, 12)], (22, 34, 42), (6, 9, 12))
    h.fill([(42, 6.3), (45.6, 6.1), (41.4, 11.6), (36, 11.4)], (84, 108, 118), (16, 26, 32), .7); h.fill([(56, 7.4), (57.4, 8.1), (62, 11.6), (59.6, 11.7)], (108, 132, 140), (26, 38, 45), .8)
    h.fill([(51.2, 9.6), (52, 8.7), (53.2, 8.8), (53.7, 9.9), (55, 11.8), (50, 11.8)], (4, 6, 8))                                  # piloto
    h.fill([(46.6, 5.7), (47.9, 5.6), (48.6, 12.1), (47, 12.1)], (30, 38, 45), (18, 23, 28)); h.line([(34, 12), (63, 12.2)], (80, 94, 102), .28)
    # puerta blanca gastada
    h.fill([(35.4, 12.8), (62.6, 13.2), (59.6, 20.4), (35.4, 20.4)], (160, 169, 171), (92, 101, 105)); h.line([(35.4, 12.9), (62.4, 13.3)], (204, 211, 210), .22)
    r_ = random.Random(7)
    for _ in range(46):                                      # mugre que sube desde la junta de abajo
        x = r_.uniform(35.6, 59); l_ = r_.uniform(.4, 2.6); h.fill([(x, 20.4 - l_), (x + .25, 20.4 - l_), (x + .4, 20.4), (x - .1, 20.4)], (88, 94, 94), (56, 61, 61), .5)
    h.line([(35.4, 12.8), (35.4, 20.4), (59.6, 20.4), (62.6, 13.2)], seam, .24); h.line([(48.8, 13), (48.8, 20.4)], (74, 82, 87), .16)
    # toma de aire lateral que alimenta las turbinas, y paneles
    h.fill([(20, 14.2), (32.6, 13.6), (32.6, 19.2), (24, 19.2)], (4, 6, 8)); h.line([(20, 14.2), (32.6, 13.6)], (98, 112, 119), .26)
    for q in range(4):
        h.line([(22.6 + q * 2.5, 14.2), (25.4 + q * 2, 19)], (36, 45, 52), .5)
    h.line([(18, 12.2), (17, 22.6)], seam, .2); h.line([(66, 13.4), (64.4, 22.6)], seam, .22); h.line([(77, 16.8), (75.6, 22.2)], seam, .2); h.line([(66, 20.6), (76, 20.8)], (52, 63, 70), .22); h.line([(6, 20.6), (17, 21)], (46, 56, 63), .22)
    # persianas de empuje, empotradas en la panza
    for x0, x1 in VENTS:
        h.fill([(x0, 22.5), (x1, 22.5), (x1 - .5, 24.2), (x0 - .5, 24.2)], (3, 4, 6)); h.fill([(x0 - .1, 23.6), (x1 - .4, 23.6), (x1 - .5, 24.2), (x0 - .5, 24.2)], (66, 36, 24), (138, 82, 50))
        for x in np.arange(x0 + .4, x1, 1.7):
            h.line([(x + .5, 22.5), (x - .2, 24.2)], (38, 47, 54), .5)
        h.line([(x0 - .2, 22.4), (x1 + .2, 22.4)], (78, 91, 98), .2)
    # aristas con luz de cielo, faro en ranura, luz de cola
    h.line(top[:4], (136, 152, 159), .26); h.line(top[3:7], (120, 137, 145), .28); h.line(top[6:], (176, 191, 196), .3)
    h.fill([(80, 17.2), (87.2, 18.6), (86.8, 19), (80, 18.1)], (240, 245, 242), (190, 204, 206)); h.fill([(79, 19.8), (84.6, 20), (82, 21.4), (78.6, 21.4)], (4, 6, 8))
    h.fill([(3.7, 13.9), (4.7, 13.5), (4.7, 15.3), (3.8, 15.3)], (170, 46, 50), (96, 24, 30))
    # barra de luces apagada, sensor y antenas
    h.fill([(40.6, 4), (51.4, 3.4), (52, 4.8), (40, 5.4)], (28, 35, 41), (9, 12, 15)); h.fill([(41.4, 3.5), (45, 3.3), (45, 4.3), (41.4, 4.5)], (90, 32, 37), (46, 16, 20)); h.fill([(47, 3.2), (50.8, 3), (51, 4), (47, 4.2)], (35, 52, 95), (18, 26, 50))
    h.line([(29.4, 3.6), (31, 9.4)], (74, 87, 95), .22); h.line([(27, 6.2), (27.8, 9.8)], (58, 69, 77), .2)
    if not ltr:
        h.im = h.im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    fx = (lambda x, w: x) if ltr else (lambda x, w: CAR_W - x - w)      # los rótulos nunca se espejan
    h.text("POLICE", fx(36.8, 22), 14.6, 4.2, (18, 24, 31), .84); h.text("26354", fx(66.8, 8.6), 18.9, 1.9, (150, 162, 167), .3)
    return h.im


def exhaust_frames(res, n=8):
    """Aire caliente que baja de las persianas y se deshace: n cuadros de turbulencia. El ruido es periódico, el bucle no salta."""
    X0, X1, Y0, Y1 = -30, 90, 14, 58                         # unidades de diseño
    w, h = round((X1 - X0) * res), round((Y1 - Y0) * res); gy, gx = np.mgrid[0:h, 0:w]; X, Y = X0 + (gx + .5) / res, Y0 + (gy + .5) / res
    r_ = np.random.default_rng(515); G1, G2 = r_.random((16, 64)), r_.random((32, 128))

    def turb(u, v, g):
        gh, gw = g.shape; i, j = np.floor(v).astype(int), np.floor(u).astype(int); a, b = v - i, u - j; a, b = a * a * (3 - 2 * a), b * b * (3 - 2 * b); q = lambda p, s: g[p % gh, s % gw]
        return (q(i, j) * (1 - a) + q(i + 1, j) * a) * (1 - b) + (q(i, j + 1) * (1 - a) + q(i + 1, j + 1) * a) * b
    out = []
    for f in range(n):
        ph = f / n; A = np.zeros((h, w)); hot = np.zeros((h, w))
        for x0, x1 in VENTS:                                 # vaho de aire caliente, corto y parejo
            s = (Y - 24.8) / 15; s_ = np.clip(s, 0, 1); q = (X - (x0 + x1) / 2 + 6 * s_ ** 1.5) / ((x1 - x0) / 2 * (.9 + .35 * s_))
            nz = turb(q * 2 + 9 + x0, s * 3 - ph * 16, G1) * .6 + turb(q * 5 + 40 + x0, s * 5 - ph * 32, G2) * .4
            d = (s > 0) * (1 - s_) ** 2 * np.clip((1 - q ** 2) * 1.3, 0, 1) * (.35 + .65 * nz); A = np.maximum(A, d); hot = np.maximum(hot, d * np.exp(-s_ * 6))
        s = (4 - X) / 30; s_ = np.clip(s, 0, 1); q = (Y - 16.3 - 3 * s_ ** 2) / (1.7 + 2.6 * s_)                         # escape de cola
        nz = turb(q * 2.4 + 20, s * 2.4 - ph * 16, G1) * .5 + turb(q * 6 + 70, s * 4 - ph * 32, G2) * .5
        d = (s > .1) * (1 - s_) ** 1.7 * np.clip(1 - q ** 2, 0, 1) * np.clip(.2 + (nz - .3) * 1.7, 0, 1) * .7; A = np.maximum(A, d)
        col = np.array([134, 150, 158.]) * (1 - hot[..., None]) + np.array([206, 176, 146.]) * hot[..., None]
        out.append(rgba(col, np.floor(np.clip(A, 0, 1) * 16 + bayer(h, w) + .5) / 16 * 92))
    return out, X0, Y0


css.append("@keyframes red{0%,49%{opacity:1}50%,100%{opacity:.08}}"
           # destello doble por color, alternado, como una baliza real
           "@keyframes sr{0%,9%,18%,27%{opacity:1}10%,17%,28%,100%{opacity:0}}"
           "@keyframes sb{0%,49%,60%,67%,78%,100%{opacity:0}50%,59%,68%,77%{opacity:1}}"
           "@keyframes exh{0%,12.49%{opacity:1}12.5%,100%{opacity:0}}"
           "@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(1px)}}")
for gid, c, op in (("lg", "#eef4f4", .6), ("rg", "#e0333f", .5), ("bg", "#3f6fe0", .55)):
    defs.append(f'<radialGradient id="{gid}"><stop offset="0" stop-color="{c}" stop-opacity="{op}"/>'
                f'<stop offset="1" stop-color="{c}" stop-opacity="0"/></radialGradient>')


HEAD = beam(92, .5, 11, 540, .85, 1.5, (228, 238, 242))


def flying_car(scale, ltr):
    """Auto en unidades de escena, dibujado directamente a su tamaño final."""
    f = CAR_PX * scale; res = CAR_R * f                      # píxeles por unidad de diseño
    a = np.asarray(car_sprite(ltr).resize((round(CAR_W * res), round(CAR_H * res)), Image.BOX), float).copy()
    on = a[..., 3] > 110; a[..., :3] = np.where(on[..., None], posterize(a[..., :3], 72, 4), 0); a[..., 3] = on * 255
    flip = "" if ltr else f' transform="translate({CAR_W * f:g} 0) scale(-1 1)"'
    under = f'<g{flip}><g transform="scale({f:g})" shape-rendering="auto"><g transform="translate(86 18.4) rotate(4)">{HEAD}</g>'
    fr, x0, y0 = exhaust_frames(res)
    for i, q in enumerate(fr):
        under += f'<g opacity="{int(i == 0)}" style="animation:exh .96s {(i - 8) * .12:.2f}s infinite steps(1)"><g transform="translate({x0} {y0}) scale({1 / res:.5f})">{image(q, up=1)}</g></g>'
    under += "</g></g>"
    sprite = f'<g transform="scale({1 / CAR_R})">{image(a, up=1)}</g>'
    over = f'<g{flip}><g transform="scale({f:g})" shape-rendering="auto"><ellipse cx="85.6" cy="18.4" rx="4" ry="2.4" fill="url(#lg)"/>'
    for an, gid, x, c, hot in (("sr", "rg", 41.4, "#e8444c", "#ffd2d0"), ("sb", "bg", 47, "#4f7cea", "#d4e0ff")):
        over += (f'<g style="opacity:0;animation:{an} 1.3s infinite steps(1)">'
                 f'<ellipse cx="{x + 1.8}" cy="3.6" rx="13" ry="8" fill="url(#{gid})"/>'
                 + rect(x, 3.1, 3.7, 1.2, c) + rect(x + 1, 3.3, 1.7, .6, hot) + "</g>")
    return under + sprite + over + "</g></g>"


def flight(y, scale, dur, delay, ltr, op):
    k = nid("fly")
    w = CAR_W * CAR_PX * scale
    beam = 48 * scale                                                     # el haz también sale de cuadro
    a, b = (-w - beam, W + 10) if ltr else (W + beam, -w - 10)
    css.append(f"@keyframes {k}{{from{{transform:translate({a:g}px,{y}px)}}to{{transform:translate({b:g}px,{y}px)}}}}")
    return (f'<g style="transform:translate({a:g}px,{y}px);animation:{k} {dur}s {delay}s infinite linear">'
            f'<g style="animation:bob 3.5s infinite ease-in-out"><g opacity="{op}">{flying_car(scale, ltr)}</g></g></g>')


# tráfico aéreo lejano: pares de luces cruzando en carriles
for lane, (ly, n, dur) in enumerate([(30, 5, 34), (44, 6, 28), (58, 4, 22)]):
    for j in range(n):
        ltr = (lane + j) % 2 == 0
        k = nid("tr")
        a, b = (-4, W + 4) if ltr else (W + 4, -4)
        dy = random.randint(-2, 2)
        css.append(f"@keyframes {k}{{from{{transform:translate({a}px,{ly + dy}px)}}to{{transform:translate({b}px,{ly + dy}px)}}}}")
        col = "#dcd0b4" if ltr else "#b0484c"
        body.append(f'<g opacity="{.35 + lane * .15:.2f}" style="transform:translate({a}px,{ly}px);'
                    f'animation:{k} {dur * random.uniform(.8, 1.3):.1f}s {-random.uniform(0, dur):.1f}s infinite linear">'
                    f'{rect(0, .3, .9, .45, col)}{rect(1.5, .3, .45, .45, col)}</g>')
body.append(flight(37, .4, 44, -6, True, .75))    # auto volador muy lejano

# ============================================================ 5. niebla lejana (deriva)
FOG_R = 2


def fog_layer(y0, y1, seed, color, maxa, dur, rev=False):
    w, h = W * FOG_R, H * FOG_R; y = (np.arange(h)[:, None] + .5) / FOG_R
    n = fbm(w, h, seed, base=4, octaves=5, tile=True)
    prof = np.clip(1 - np.abs((y - (y0 + y1) / 2) / ((y1 - y0) / 2)), 0, 1) ** 1.5
    a = np.clip((n - .35) * 2.2, 0, 1) * prof
    a = np.floor(a * 14 + bayer(h, w) + .5) / 14 * maxa * .8                      # escalones chicos y tramados: humo, no manchas
    k = nid("fog"); fid = nid("fo")
    frm, to = (-W, 0) if rev else (0, -W)
    css.append(f"@keyframes {k}{{from{{transform:translateX({frm}px)}}to{{transform:translateX({to}px)}}}}")
    img = image(rgba(np.broadcast_to(np.array(color, float), (h, w, 3)), a * 255), up=1)
    return (f'<g style="animation:{k} {dur}s infinite linear"><g id="{fid}"><g transform="scale({1 / FOG_R})">{img}</g></g>'
            f'<use href="#{fid}" x="{W}"/></g>')


body.append(fog_layer(70, 112, 31, (98, 114, 122), .35, 90))

# ============================================================ 6. edificios medios
mid = np.zeros((H, W)); mid_rgb = np.zeros((H, W, 3)); flick = np.zeros((H, W, 4))
WIN_WARM, WIN_CYAN = np.array([208, 164, 104]), np.array([132, 180, 196])


def paint_building(m, base, light_dir_split=None):
    """Pinta una silueta: sombreado desde la izquierda, bordes iluminados y ventanas."""
    rows = np.nonzero(m.any(1))[0]
    for y in rows:
        xs = np.nonzero(m[y])[0]
        x0, x1 = xs.min(), xs.max()
        if light_dir_split is None:
            t = (xs - x0) / max(1, x1 - x0)
            shade = 1.25 - .45 * t
        else:  # pirámide: cara izquierda iluminada, derecha en sombra
            shade = np.where(xs < light_dir_split, 1.3, .72)
        mid_rgb[y, xs] = base * shade[:, None]
        if y % 3 == 2:
            mid_rgb[y, xs] *= .8                                         # líneas de pisos
    up = m & ~np.roll(m, 1, 0)
    left = m & ~np.roll(m, 1, 1)
    diag = m & ~np.roll(np.roll(m, 1, 0), 1, 1) & ~up
    mid_rgb[left] = base + np.array([14, 20, 24])
    mid_rgb[up | diag] = base + np.array([36, 46, 52])                   # bordes con luz del horizonte
    mid[m] = 1


x = -3
PYR_C, PYR_TOP, PYR_HALF0 = 146, 30, 4
while x < 250:
    bw = random.randint(9, 22)
    top = random.randint(52, 96)
    if x + bw > PYR_C - 26 and x < PYR_C + 26:   # delante de la pirámide: solo edificios bajos
        top = max(top, 88)
    kind = random.choice(KINDS)
    base = np.array(random.choice([(10, 14, 20), (13, 18, 25), (9, 12, 17)]), float)
    m = silhouette(kind, x, bw, top, flip=random.random() < .5)
    SIL[-1]["base"] = base
    paint_building(m, base)
    ys, xs = np.nonzero(m)
    if random.random() < .35 and len(xs):                                # tira de luz vertical
        sx = int(np.median(xs))
        col = random.choice([(84, 138, 152), (140, 62, 60), (176, 136, 84)])
        col_rows = np.nonzero(m[:, sx])[0]
        sel = col_rows[(col_rows > col_rows.min() + 3) & (col_rows < H - 6)]
        mid_rgb[sel, sx] = lerp(base, np.array(col), .55)
    inner = m & np.roll(m, 1, 1) & np.roll(m, -1, 1) & np.roll(m, 1, 0) & np.roll(m, -2, 0)
    for wy, wx in zip(*np.nonzero(inner & (yy % 3 == 0) & (xx % 2 == 0))):
        r = random.random()
        if r < .11:
            mid_rgb[wy, wx] = lerp(base, WIN_WARM, random.uniform(.35, .85))
        elif r < .125:
            mid_rgb[wy, wx] = lerp(base, WIN_CYAN, .6)
        elif r < .14:
            flick[wy, wx] = (212, 170, 112, 255)
    x += bw + random.randint(0, 3)

# --- arcología piramidal (detrás de los edificios bajos, delante del resto)
pyr = np.zeros((H, W), bool)
for y in range(PYR_TOP, H):
    step = (y - PYR_TOP) // 5
    half = PYR_HALF0 + step * 3 + (y - PYR_TOP) % 5 // 3
    pyr[y, max(0, PYR_C - half):min(W, PYR_C + half)] = True
pyr[PYR_TOP - 12:PYR_TOP, PYR_C - 1:PYR_C + 1] = True                  # aguja
pyr[PYR_TOP - 4:PYR_TOP, PYR_C - 2:PYR_C + 2] = True
front = mid.astype(bool) & (yy >= 88)                                   # lo que queda delante
pbase = np.array([14, 19, 27], float)
saved = mid_rgb.copy(); saved_mid = mid.copy()
paint_building(pyr, pbase, light_dir_split=PYR_C)
for y in range(PYR_TOP, H):                                             # terrazas iluminadas
    if (y - PYR_TOP) % 5 == 0:
        xs = np.nonzero(pyr[y])[0]
        mid_rgb[y, xs] = lerp(mid_rgb[y, xs], np.array([150, 142, 120]), np.where(xs < PYR_C, .55, .3)[:, None])
    elif (y - PYR_TOP) % 5 == 2:                                        # bandas de ventanas
        for wx in np.nonzero(pyr[y])[0][1:-1:2]:
            r = random.random()
            if r < .3:
                mid_rgb[y, wx] = lerp(mid_rgb[y, wx], WIN_WARM, random.uniform(.4, .8))
            elif r < .34:
                flick[y, wx] = (212, 170, 112, 255)
mid_rgb[PYR_TOP:H, PYR_C] = lerp(mid_rgb[PYR_TOP:H, PYR_C], np.array([80, 92, 98]), .5)  # arista central
mid_rgb[front] = saved[front]; mid[front] = saved_mid[front]
flick[front] = 0
BILL = (PYR_C - 9, 52, 18, 30)
bx_, by_ = BILL[0], BILL[1]
flick[by_ - 1:by_ + BILL[3] + 1, bx_ - 1:bx_ + BILL[2] + 1] = 0

# bruma sobre la parte baja de los edificios
hz = np.clip((yy - 88) / 40, 0, 1)[..., None]
mid_rgb = lerp(mid_rgb, np.array([38, 50, 58]), hz * .55)
MID_B = SIL
mid_svg, mid_mask = city_mid()
body.append(mid_svg)
css.append("@keyframes wfl{0%,100%{opacity:1}40%{opacity:1}41%{opacity:.1}63%{opacity:.1}64%{opacity:1}}")
body.append(spark_sign())

# ============================================================ 7. proyección holográfica en el smog
# Publicidad gigante proyectada sobre la bruma, sin marco: los bordes se deshacen en el humo.
# Cuatro escenas inspiradas en las dos Blade Runner, dibujadas a cinco píxeles por unidad:
#   el ojo que refleja la ciudad en llamas | la geisha de los anuncios | el unicornio de origami |
#   el caminante en el desierto naranja
HRES = 5                                                 # píxeles por unidad de escena
HOLO_W, HOLO_H = 64, 52                                  # tamaño en unidades
HOLO_CX, HOLO_CY = PYR_C, 64
SCREENS = [(118, 176, 192), (188, 78, 84), (158, 176, 188), (214, 136, 66)]   # luz que cada escena tira al entorno
CYC, NS = 28, len(SCREENS)                               # 7 s por escena
SP = 100 / NS
SS = 3                                                   # supermuestreo del dibujo
hw, hh = HOLO_W * HRES * SS, HOLO_H * HRES * SS
hy, hx = np.mgrid[0:hh, 0:hw]
HX, HY = (hx + .5 - hw / 2) / (hh / 2), (hy + .5 - hh / 2) / (hh / 2)   # y: -1..1, x: -1.2..1.2


def smooth(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(img, col, a):
    a = np.asarray(a, float)[..., None]
    return img * (1 - a) + np.array(col, float) * a


def pil_layer(draw, k=1.0, dx=0.0, dy=0.0):
    """Dibuja con PIL en coordenadas (x, y) de la escena, a escala k; devuelve (rgb, alfa 0..1)."""
    im = Image.new("RGBA", (hw, hh), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    P = lambda pts: [((x * k + dx) * hh / 2 + hw / 2, (y * k + dy) * hh / 2 + hh / 2) for x, y in pts]
    draw(d, P, lambda w: max(1, int(w * k * hh / 2)))
    a = np.asarray(im, float)
    return a[..., :3], a[..., 3] / 255


def over(img, layer):
    rgb, a = layer
    return img * (1 - a[..., None]) + rgb * a[..., None]


def holo_eye():
    """Primer plano de un ojo; en la córnea, el horizonte industrial con sus llamaradas."""
    g = np.zeros((hh, hw, 3)); g[:] = (40, 62, 72)
    n = fbm(hw, hh, 301, base=8)
    g += (n[..., None] - .5) * 40
    q = np.clip(1 - (HX / 1.06) ** 2, 0, 1)
    up, lo = -.56 * q ** .72 - .06 * HX, .4 * q ** .9 - .06 * HX
    g = mix(g, (92, 122, 130), .7 * smooth(.32, 0, np.abs(HY - (up - .34))))                 # párpado iluminado
    g = mix(g, (14, 24, 30), .9 * smooth(.09, 0, np.abs(HY - (up - .19))))                    # pliegue
    g = mix(g, (96, 124, 130), .55 * smooth(.2, 0, np.abs(HY - (lo + .17))))
    eye = (HY > up) & (HY < lo)
    g = mix(g, (150, 172, 176), eye); g = mix(g, (44, 62, 70), eye * smooth(.3, 1.0, np.abs(HX)) * .8)
    r, ang = np.hypot(HX, HY + .07), np.arctan2(HY + .07, HX)
    fib = .5 + .5 * np.sin(ang * 46 + 5 * np.sin(ang * 7)) * np.sin(ang * 19 + r * 9)
    iris = eye & (r < .5)
    g = mix(g, (46, 128, 146), iris); g = mix(g, (150, 214, 218), iris * fib * .55 * smooth(.12, .3, r))
    g = mix(g, (8, 26, 34), iris * smooth(.38, .5, r))
    g = mix(g, (3, 6, 9), eye & (r < .19))
    # reflejo: chimeneas y fuego sobre la curva de la córnea
    base = .2 - .25 * HX ** 2
    sky_ = np.zeros((hh, hw))
    for cx_, w_, t_ in ((-.33, .04, .13), (-.24, .03, .2), (-.12, .05, .1), (0, .03, .24), (.1, .06, .12), (.22, .03, .19), (.32, .04, .1)):
        sky_ = np.maximum(sky_, (np.abs(HX - cx_) < w_) & (HY > base - t_))
    g = mix(g, (255, 140, 48), iris * .9 * smooth(.3, 0, np.abs(HY - base + .02)))
    g = mix(g, (14, 16, 18), iris * np.maximum(sky_, HY > base) * .9)
    for cx_, cy_, s_ in ((-.24, -.06, .1), (.0, -.12, .13), (.22, -.06, .09)):
        f_ = np.exp(-((HX - cx_) / (s_ * .42)) ** 2 - ((HY - cy_) / s_) ** 2)
        g = mix(g, (255, 176, 74), iris * np.clip(f_ * 1.5, 0, 1))
    g = mix(g, (236, 246, 246), eye * smooth(.075, .04, np.hypot(HX + .19, HY + .3)))          # brillo
    g = mix(g, (10, 18, 24), eye * smooth(.17, 0, HY - up) * .8)                              # sombra del párpado

    def lashes(d, P, w):
        for x in np.linspace(-.98, .98, 27):
            q_ = max(0, 1 - (x / 1.06) ** 2); y = -.56 * q_ ** .72 - .06 * x
            d.line(P(curve([(x, y), (x * 1.09, y - .1), (x * 1.2, y - .15)], 5)), fill=(6, 10, 13, 255), width=w(.022))
        for x in np.linspace(-.8, .85, 19):
            y = .4 * (1 - (x / 1.06) ** 2) ** .9 - .06 * x
            d.line(P([(x, y), (x * 1.08, y + .08)]), fill=(12, 20, 25, 255), width=w(.012))
        lid = [(x, -.56 * max(0, 1 - (x / 1.06) ** 2) ** .72 - .06 * x) for x in np.linspace(-1.05, 1.05, 60)]
        d.line(P(lid), fill=(6, 10, 13, 255), width=w(.05))
    return over(g, pil_layer(lashes))


def blur(a, r):
    """Desenfoque gaussiano de un campo 0..1; r en unidades de la escena del holograma."""
    k = r * hh / 2; f = max(1, int(k / 3)); im = Image.fromarray(np.asarray(a, np.float32), "F")
    if f > 1:                                                # radios grandes: se calcula en chico
        im = im.resize((hw // f, hh // f), Image.BOX)
    x = np.arange(-int(3 * k / f) - 1, int(3 * k / f) + 2); g = np.exp(-(x * f / k) ** 2 / 2); g /= g.sum(); a = np.asarray(im, float); p = len(x) // 2
    a = np.apply_along_axis(np.convolve, 0, np.pad(a, ((p, p), (0, 0)), "edge"), g, "valid"); a = np.apply_along_axis(np.convolve, 1, np.pad(a, ((0, 0), (p, p)), "edge"), g, "valid")
    return np.asarray(Image.fromarray(a.astype(np.float32), "F").resize((hw, hh), Image.BICUBIC), float) if f > 1 else a


def normals(z):
    """Normales de un relieve z(x, y) en las mismas unidades que HX, HY."""
    gy, gx = np.gradient(z, 2 / hh); n = 1 / np.sqrt(gx ** 2 + gy ** 2 + 1)
    return -gx * n, -gy * n, n


def lit(n, d):
    d = np.array(d, float) / np.linalg.norm(d)
    return n[0] * d[0] + n[1] * d[1] + n[2] * d[2]


def holo_geisha():
    """El anuncio de la geisha: retrato en primer plano, apenas girado, maquillaje blanco y luz de estudio.

    La cara es un relieve (cráneo, órbitas, nariz, labios) iluminado de verdad; los rasgos se pintan encima.
    """
    G = lambda x, y, sx, sy: np.exp(-(x / sx) ** 2 - (y / sy) ** 2)
    S = .98; X, Y = HX / S + .02, (HY - .03) / S
    smoke = fbm(hw, hh, 311, base=5); g = np.zeros((hh, hw, 3)); g[:] = (58, 12, 20)
    g = mix(g, (164, 44, 48), smooth(1.2, .1, np.hypot(X * .9, Y + .1)) * (.55 + .7 * smoke))
    # óvalo de la cara y giro de la cabeza
    prof = np.array(curve([(-.66, .2), (-.54, .345), (-.36, .41), (-.1, .425), (.12, .41), (.3, .35), (.44, .262), (.55, .165), (.62, .075), (.645, .0)], 10))
    w = np.interp(Y, prof[:, 0], prof[:, 1], left=.01, right=.0); w = np.maximum(w, 1e-3); u = X / w; face = (np.abs(u) < 1) & (Y > -.62) & (Y < .645)
    yaw = .24; th = np.arcsin(np.clip(u, -1, 1)) - yaw; a = np.sin(th) * .43                    # a: posición sobre la cara, de frente
    noseX = a - .012                                                                             # la nariz sobresale: el giro la corre
    z = .4 * np.sqrt(np.clip(1 - u ** 2, 0, 1)) * smooth(-.1, .3, w) + .34 * np.sqrt(np.clip(1 - ((Y + .02) / .72) ** 2, 0, 1))
    for sx in (-1, 1):
        e = a - sx * .178
        z += -.026 * G(e, Y + .12, .105, .07) + .014 * G(e, Y + .09, .075, .04) + .01 * G(a - sx * .15, Y + .21, .13, .05) + .02 * G(a - sx * .22, Y - .1, .12, .11)
        z += .02 * G(noseX - sx * .046, Y - .176, .026, .028)
    ridge = np.interp(Y, [-.3, -.2, -.1, .05, .14, .18, .222], [0, .004, .013, .034, .052, .046, 0]); wd = np.interp(Y, [-.2, 0, .14, .2], [.05, .042, .046, .05])
    z += ridge * np.exp(-(noseX / wd) ** 2) + .016 * G(noseX, Y - .15, .036, .034)
    lipU, lipL = np.exp(-((np.abs(a) - .028) / .062) ** 2 - ((Y - .318) / .022) ** 2), G(a, Y - .378, .07, .03)
    z += .012 * lipU + .018 * lipL - .005 * G(a, Y - .347, .085, .008) + .016 * G(a, Y - .55, .1, .07) - .008 * G(a, Y - .45, .09, .03) - .003 * G(a, Y - .262, .014, .03)
    n = normals(blur(z, .014))
    key, fill, rim = np.clip(lit(n, (-.55, -.5, .72)), 0, 1), np.clip(lit(n, (.8, .1, .5)), 0, 1), np.clip(lit(n, (.97, -.1, -.05)), 0, 1)
    ao = 1 - .38 * sum(G(a - s_ * .178, Y + .135, .085, .03) for s_ in (-1, 1)) - .3 * G(noseX, Y - .222, .06, .016) - .22 * G(a, Y - .43, .07, .02)
    skin = np.array([96, 48, 56.]) + (key ** 1.25 * ao)[..., None] * np.array([172, 206, 188.]) + (fill * ao)[..., None] * np.array([58, 32, 36.]) + (rim ** 2.4)[..., None] * np.array([92, 14, 20.])
    spec = np.clip(lit(n, (-.3, -.3, 1)), 0, 1) ** 40; skin += spec[..., None] * 26
    # rubor y sombra de ojos carmín
    for sx in (-1, 1):
        e = a - sx * .178
        skin = mix(skin, (206, 92, 92), .34 * G(a - sx * .27, Y - .07, .1, .085)); skin = mix(skin, (176, 26, 40), .72 * G(e - sx * .055, Y + .135 + sx * e * .25, .085, .03))
        # ojo: párpados, esclerótica, iris, brillo y delineado
        q = e / .098; in_ = np.clip(1 - q ** 2, 0, 1); tilt = -.024 * q * sx; up_, lo_ = -.096 - .046 * in_ ** .75 + tilt, -.094 + .02 * in_ + tilt; eye = (Y > up_) & (Y < lo_) & (np.abs(q) < 1)
        skin = mix(skin, (212, 196, 192), eye); gaze = e + .006; r = np.hypot(gaze, Y + .112)
        skin = mix(skin, (38, 18, 18), eye * smooth(.043, .038, r)); skin = mix(skin, (112, 58, 40), eye * smooth(.037, .02, r) * (Y > -.112) * .7); skin = mix(skin, (6, 4, 6), eye * smooth(.018, .014, r))
        skin = mix(skin, (60, 24, 30), eye * smooth(.03, 0, Y - up_) * .75); skin = mix(skin, (255, 246, 240), smooth(.0105, .006, np.hypot(gaze + .015, Y + .126)))
        lid = smooth(.0135, .006, np.abs(Y - up_ + .004)) * (np.abs(q) < 1.0); wing = smooth(.012, .004, np.abs(Y + .123 + .05 * (sx * q - 1))) * (sx * q > .93) * (sx * q < 1.34)
        skin = mix(skin, (14, 6, 10), np.clip(lid + wing, 0, 1)); skin = mix(skin, (150, 30, 40), smooth(.008, .003, np.abs(Y - lo_)) * (sx * q > -.2) * (np.abs(q) < 1) * .8)
        skin = mix(skin, (96, 44, 50), smooth(.007, .002, np.abs(Y - up_ + .03)) * (np.abs(q) < .85) * .5)                  # pliegue
        # ceja: una mancha suave de carbón
        b = (a - sx * .185) / .1; by = -.243 - .022 * (1 - b ** 2) - .012 * b * sx; skin = mix(skin, (44, 18, 22), .84 * smooth(.02, .006, np.abs(Y - by)) * smooth(1.05, .6, np.abs(b)))
    # nariz: aletas y narinas en sombra
    for sx in (-1, 1):
        skin = mix(skin, (74, 20, 26), .8 * G(noseX - sx * .027, Y - .2, .015, .008))
    # labios: chicos, de laca roja
    m = np.abs(a) / .104; ut, ub, lb = .346 - .048 * np.clip(1 - m ** 1.8, 0, 1) + .012 * np.exp(-(a / .016) ** 2), .347 + .003 * np.cos(a * 60), .346 + .06 * np.clip(1 - m ** 2.2, 0, 1) ** .8
    lips = smooth(.004, 0, ut - Y) * smooth(.004, 0, Y - lb) * (m < 1)
    skin = mix(skin, np.clip(np.array([112, 4, 16.]) + (key ** 1.5)[..., None] * np.array([126, 22, 30.]) + (np.clip(lit(n, (-.35, -.5, 1)), 0, 1) ** 30)[..., None] * np.array([90, 96, 92.]), 0, 255), lips * .97)
    skin = mix(skin, (44, 0, 8), lips * smooth(.007, .002, np.abs(Y - ub)))
    # cuello, con la sombra del mentón, y kimono
    nx = (X + .015) / (.17 + .1 * smooth(.62, .95, Y)); neck = (np.abs(nx) < 1) & (Y > .35); nk = np.clip(.3 + .75 * np.sqrt(np.clip(1 - nx ** 2, 0, 1)) - .42 * nx, 0, 1) * (1 - .62 * smooth(.3, 0, Y - .52 - .2 * np.abs(X)))
    g = mix(g, np.array([72, 24, 34.]) + nk[..., None] * np.array([160, 158, 148.]), neck)

    def cloth(d, P, w_):
        d.polygon(P([(-1.3, 1.2), (-1.05, .92), (-.5, .78), (-.2, .7), (.06, 1.2)]), fill=(92, 16, 28, 255)); d.polygon(P([(1.3, 1.2), (1.05, .9), (.52, .76), (.2, .69), (-.12, 1.2)]), fill=(122, 24, 34, 255))
        for i, c in enumerate(((226, 206, 196), (150, 34, 42), (214, 190, 178))):
            o = i * .055; d.line(P([(-.2 - o, .69 + o * .4), (.05 - o, 1.2)]), fill=c + (255,), width=w_(.042)); d.line(P([(.2 + o, .68 + o * .4), (-.1 + o, 1.2)]), fill=tuple(int(v * .9) for v in c) + (255,), width=w_(.042))
    cl, ca = pil_layer(cloth, S, -.02 * S, .03); fold = .72 + .5 * fbm(hw, hh, 317, base=9); g = over(g, (cl * fold[..., None], ca)); g = over(g, (skin, face.astype(float)))

    # peinado: rodete, casco y alas laterales, con mechones que siguen el volumen
    vol = [(0, -.6, .47, .3), (-.45, -.2, .25, .37), (.45, -.2, .235, .37), (0, -.86, .25, .2)]
    hz_, own = np.zeros((hh, hw)) - 1, np.zeros((hh, hw), int)
    for i, (cx, cy, rx, ry) in enumerate(vol):
        q = 1 - ((X - cx) / rx) ** 2 - ((Y - cy) / ry) ** 2; h_ = np.where(q > 0, np.sqrt(np.clip(q, 0, 1)) * min(rx, ry) + (.1 if i in (1, 2) else 0), -1); own = np.where(h_ > hz_, i, own); hz_ = np.maximum(hz_, h_)
    hairline = -.44 + .16 * (np.abs(X + .03) / .36) ** 3 - .03 * np.exp(-((X + .03) / .05) ** 2); hair = (hz_ > -1) & ~(face & (Y > hairline))
    n2 = normals(blur(np.clip(hz_, 0, 1), .01)); st = np.random.default_rng(319).random(900); shade = np.zeros((hh, hw))
    for i, (cx, cy, rx, ry) in enumerate(vol):
        t = ((X - cx) / np.sqrt(np.clip(1 - ((Y - cy) / ry) ** 2, .02, 1)) / rx) if i in (0, 3) else (np.arctan2((Y - cy) / ry, (X - cx) / rx * (1 if i == 2 else -1)) * .0 + ((X - cx) / rx) + .25 * ((Y - cy) / ry) ** 2)
        s_ = .45 * st[np.clip((t + 2) * 62, 0, 899).astype(int)] + .55 * st[np.clip((t + 2) * 21 + 300, 0, 899).astype(int)]; shade = np.where(own == i, s_, shade)
    k1 = np.clip(lit(n2, (-.45, -.75, .55)), 0, 1); band = k1 ** 7
    hc = np.array([15, 7, 11.]) + (k1 * (.4 + .6 * shade))[..., None] * np.array([34, 16, 20.]) + (band * (.25 + 1.1 * shade))[..., None] * np.array([150, 92, 92.]) + (np.clip(lit(n2, (.95, .1, .1)), 0, 1) ** 3 * (.4 + .8 * shade))[..., None] * np.array([150, 30, 34.])
    g = mix(g, (30, 8, 14), smooth(.05, 0, Y - hairline) * face * (Y > hairline) * .55); g = over(g, (hc, blur(hair, .004)))

    def jewels(d, P, w_):
        E = lambda x, y, r, c, ry=None: d.ellipse(P([(x - r, y - (ry or r))])[0] + P([(x + r, y + (ry or r))])[0], fill=c + (255,))
        for y, c in ((-.7, (92, 60, 30)), (-.712, (206, 158, 86)), (-.722, (250, 222, 160))):                              # peineta
            d.line(P(curve([(-.24, y + .06), (-.1, y), (.1, y), (.24, y + .06)])), fill=c + (255,), width=w_(.03 if c[0] < 100 else .014))
        for x0, y0, x1, y1 in ((.2, -.8, .74, -.98), (-.2, -.82, -.68, -1.0)):                                               # agujas
            d.line(P([(x0, y0 + .008), (x1, y1 + .008)]), fill=(96, 58, 30, 255), width=w_(.026)); d.line(P([(x0, y0), (x1, y1)]), fill=(238, 198, 124, 255), width=w_(.012)); E(x1, y1, .04, (150, 30, 36)); E(x1 - .01, y1 - .012, .02, (240, 130, 116))
        r_ = random.Random(23)
        for x, y, r in ((-.5, -.47, .1), (-.37, -.6, .085), (-.6, -.33, .075), (-.42, -.42, .06)):                           # flores de seda
            for ring, (k_, m_) in enumerate(((1, 8), (.7, 7), (.4, 5))):
                for i in range(m_):
                    an = i * 2 * np.pi / m_ + ring * .4; px_, py_ = x + np.cos(an) * r * .62 * k_, y + np.sin(an) * r * .62 * k_; l_ = .72 + .34 * (-np.cos(an) * .5 - np.sin(an) * .7) + .12 * ring
                    E(px_ + .004, py_ + .006, r * .36 * k_ + .008, (96, 20, 34)); E(px_, py_, r * .36 * k_, tuple(int(min(255, v * l_)) for v in (232, 138, 140)))
            for _ in range(5):
                E(x + r_.uniform(-.012, .012), y + r_.uniform(-.012, .012), .006, (255, 226, 150))
        for k_ in range(6):                                                                                               # flecos de metal
            x = -.69 + k_ * .036
            for j in range(9 - k_ % 2):
                yy_ = -.27 + j * .042; E(x + .003, yy_ + .004, .0115, (92, 48, 30), .018); E(x, yy_, .009, (240, 200, 138), .016)
    return over(g, pil_layer(jewels, S, -.02 * S, .03))


def holo_unicorn():
    """Unicornio de origami: facetas de papel plateado."""
    g = np.zeros((hh, hw, 3)); g[:] = (18, 28, 36)
    g = mix(g, (92, 116, 128), smooth(1.05, .05, np.hypot(HX * .85, HY - .1)))
    g = mix(g, (30, 42, 50), smooth(.74, .8, HY) * .8)

    def art(d, P, w):
        T = [(232, 238, 240), (196, 206, 212), (158, 172, 180), (118, 134, 144), (80, 96, 108), (52, 66, 78)]
        F = lambda c, *pts: d.polygon(P(pts), fill=T[c] + (255,))
        d.ellipse(P([(-.62, .74)])[0] + P([(.72, .86)])[0], fill=(12, 18, 24, 190))
        # patas de atrás del papel (lado lejano)
        F(5, (-.2, .2), (-.02, .24), (-.2, .78), (-.27, .78)); F(5, (.34, .18), (.5, .2), (.36, .78), (.29, .78))
        # cola
        F(2, (.56, -.1), (.84, .02), (.7, .46)); F(4, (.56, -.1), (.7, .46), (.58, .18))
        # cuerpo
        F(1, (-.3, -.12), (.14, -.02), (-.06, .3)); F(0, (-.3, -.12), (.2, -.2), (.14, -.02)); F(2, (.14, -.02), (.2, -.2), (.58, -.12))
        F(3, (.14, -.02), (.58, -.12), (.56, .24)); F(4, (-.06, .3), (.14, -.02), (.56, .24)); F(3, (-.3, -.12), (-.06, .3), (-.3, .22))
        # patas de adelante
        F(1, (-.32, .12), (-.12, .28), (-.34, .8), (-.41, .8)); F(3, (-.12, .28), (-.2, .28), (-.34, .8))
        F(2, (.38, .12), (.58, .1), (.62, .46), (.52, .8), (.45, .8), (.48, .46)); F(4, (.58, .1), (.62, .46), (.52, .8), (.54, .46))
        # cuello y crin
        F(0, (-.3, -.12), (-.34, -.62), (-.1, -.16)); F(2, (-.34, -.62), (-.16, -.6), (.02, -.17), (-.1, -.16)); F(4, (-.16, -.6), (.1, -.3), (.02, -.17))
        F(1, (-.34, -.62), (-.46, -.36), (-.3, -.12))
        # cabeza, oreja y cuerno
        F(0, (-.34, -.64), (-.74, -.3), (-.46, -.32)); F(2, (-.74, -.3), (-.68, -.21), (-.46, -.32)); F(1, (-.34, -.64), (-.46, -.32), (-.26, -.44))
        F(3, (-.34, -.64), (-.2, -.82), (-.2, -.58)); F(0, (-.4, -.61), (-.86, -1.06), (-.5, -.5)); F(2, (-.86, -1.06), (-.5, -.5), (-.45, -.555))
        for a_, b_ in (((-.3, -.12), (.14, -.02)), ((.14, -.02), (.56, .24)), ((-.34, -.62), (-.1, -.16)), ((.2, -.2), (.14, -.02))):
            d.line(P([a_, b_]), fill=(246, 250, 250, 255), width=w(.012))                    # dobleces
    return over(g, pil_layer(art, .8, .05, .1))


def holo_desert():
    """Un caminante de abrigo largo entre colosos en ruinas, en la bruma naranja."""
    g = np.zeros((hh, hw, 3))
    t = np.clip((HY + 1) / 2, 0, 1)
    g[:] = lerp(np.array([166, 76, 24]), np.array([240, 164, 82]), smooth(0, .7, t)[..., None])
    g = mix(g, (255, 210, 134), .85 * smooth(.75, 0, np.hypot(HX - .15, (HY + .02) * 1.3)))
    dust = fbm(hw, hh, 331, base=5); g += (dust[..., None] - .5) * 46
    for x, w_, top, k_ in ((-1.05, .16, -.42, .35), (-.72, .1, -.7, .28), (.95, .14, -.62, .3), (.72, .08, -.3, .35), (.45, .05, -.42, .16), (-.3, .06, -.5, .14)):
        crown = top + .05 * (np.abs(HX - x) > w_ * .6) + .03 * (np.sin(HX * 90) > .3)
        g = mix(g, (146, 66, 26), k_ * (np.abs(HX - x) < w_) * smooth(crown, crown + .03, HY) * (.8 + .4 * ((HY * 34) % 1 > .4)))      # torres lejanas, con pisos
    er, fine = fbm(hw, hh, 337, base=9, octaves=5), fbm(hw, hh, 341, base=30, octaves=3)

    def stone(shape, cuts, sun, haze):
        """Escultura: el contorno se infla, los cortes se hunden y todo recibe el sol a través del polvo."""
        m = pil_layer(shape, .8, 0, .02)[1]; c = pil_layer(cuts, .8, 0, .02)[0][..., 0] / 255 * pil_layer(cuts, .8, 0, .02)[1]
        z = .3 * blur(m, .2) + .26 * blur(m, .09) + .13 * blur(m, .035) + .02 * blur(m, .012) - .034 * blur(c, .012) - .05 * blur(c, .035) + (er - .5) * .02 + (fine - .5) * .006
        n = normals(z); li = np.clip(lit(n, sun), 0, 1); strata = .96 + .05 * np.sin((HY + (er - .5) * .06) * 90)
        col = np.array([58, 22, 12.]) + (li ** 1.15 * strata)[..., None] * np.array([196, 116, 56.]) - (blur(c, .012) * 26)[..., None] * np.array([1, .6, .4])
        fog = np.clip(haze + .5 * smooth(.25, .62, HY) * (.6 + .8 * dust), 0, .85)[..., None]
        return col * (1 - fog) + np.array([222, 136, 62.]) * fog, blur(m, .004)

    def head(d, P, w):                                        # cabeza monumental medio enterrada, de perfil
        d.polygon(P(curve([(-1.02, .74), (-1.1, .42), (-1.14, .12), (-1.06, -.14), (-.88, -.32), (-.68, -.37), (-.5, -.31), (-.4, -.17), (-.375, -.05), (-.385, .0), (-.372, .04), (-.325, .13),
                           (-.275, .2), (-.285, .232), (-.345, .245), (-.35, .272), (-.312, .312), (-.342, .348), (-.32, .392), (-.352, .432), (-.32, .49), (-.345, .55), (-.44, .585), (-.6, .6), (-.62, .74)], 8)), fill=(255, 255, 255, 255))

    def head_cuts(d, P, w):
        L = lambda p, k, v=255: d.line(P(curve(p, 8)), fill=(v,) * 3 + (255,), width=w(k))
        d.polygon(P(curve([(-.545, .03), (-.47, -.012), (-.4, .008), (-.405, .05), (-.47, .07), (-.545, .03)])), fill=(235,) * 3 + (255,))                         # órbita
        L([(-.53, .044), (-.47, .064), (-.415, .05)], .014); L([(-.36, .235), (-.385, .21), (-.372, .18)], .014); L([(-.335, .35), (-.4, .355), (-.445, .372)], .016); L([(-.4, .24), (-.45, .3), (-.462, .36)], .01, 130)
        L([(-.79, .02), (-.73, -.03), (-.68, .02), (-.7, .1), (-.75, .16), (-.78, .1), (-.79, .02)], .018); L([(-.75, .03), (-.715, .04), (-.74, .1)], .016)                  # oreja
        L([(-.72, .22), (-.64, .43), (-.5, .55)], .014, 80)
        L([(-.4, -.16), (-.52, -.2), (-.64, -.12), (-.68, -.05), (-.8, -.02), (-.86, .14), (-.88, .34)], .014, 210)
        L([(-.62, -.36), (-.57, -.2), (-.63, -.06), (-.58, .1), (-.64, .24)], .012); L([(-.58, .1), (-.52, .16), (-.53, .22)], .008)                                       # grieta

    FING = [((.7, .3), (.655, .08), (.66, -.06)), ((.775, .28), (.755, .02), (.765, -.17)), ((.855, .28), (.86, .04), (.872, -.13)), ((.93, .32), (.955, .14), (.965, .01))]

    def hand(d, P, w):                                        # mano que sale de la arena
        d.polygon(P(curve([(.655, .74), (.64, .5), (.655, .32), (.72, .24), (.9, .24), (.975, .34), (.985, .5), (.96, .74)])), fill=(255,) * 4)
        for a_, b_, c_ in FING:
            pts = curve([a_, b_, c_], 10); d.line(P(pts), fill=(255,) * 4, width=w(.07), joint="curve")
            for x, y in (pts[-1], pts[0]):
                d.ellipse(P([(x - .035, y - .035)])[0] + P([(x + .035, y + .035)])[0], fill=(255,) * 4)
        th = curve([(.665, .52), (.585, .4), (.53, .27), (.52, .2)], 10); d.line(P(th), fill=(255,) * 4, width=w(.075), joint="curve"); d.ellipse(P([(.483, .165)])[0] + P([(.557, .235)])[0], fill=(255,) * 4)

    def hand_cuts(d, P, w):
        L = lambda p, k, v=255: d.line(P(curve(p, 8)), fill=(v,) * 3 + (255,), width=w(k))
        for (a_, b_, c_), (a2, b2, c2) in zip(FING, FING[1:]):
            L([((b_[0] + b2[0]) / 2, b_[1]), ((a_[0] + a2[0]) / 2, .3)], .012)
        for a_, b_, c_ in FING:
            for q in (.35, .75):
                x, y = b_[0] * (1 - q) + (c_[0] if q > .5 else a_[0]) * q, b_[1] * (1 - q) + (c_[1] if q > .5 else a_[1]) * q; L([(x - .03, y), (x, y + .008), (x + .03, y)], .009, 190)
        L([(.68, .4), (.78, .36), (.95, .4)], .012, 170); L([(.7, .56), (.74, .46), (.86, .42)], .012, 150); L([(.9, .3), (.88, .42), (.92, .55)], .01)
    g = over(g, stone(head, head_cuts, (.75, -.42, .5), .2)); g = over(g, stone(hand, hand_cuts, (-.75, -.35, .52), .24))
    # arena: dunas con ondas de viento y polvo rasante
    for base_, amp, f_, c0, c1, sd in ((.5, .035, 2.1, (206, 116, 52), (150, 70, 28), 1.2), (.66, .04, 1.6, (170, 84, 36), (92, 38, 18), 3.9)):
        top = base_ + amp * np.sin(HX * f_ + sd) + .012 * np.sin(HX * 7 + sd); d_ = HY - top
        rip = np.sin((d_ * 60 + HX * 9 + (er - .5) * 5) * (1.4 - d_)) * smooth(0, .1, d_); sun_ = np.exp(-((HX - .15) / .5) ** 2)
        c = lerp(np.array(c0, float), np.array(c1, float), np.clip(d_ / .34, 0, 1)[..., None]) * (1 + .07 * rip + .28 * sun_ * (1 - np.clip(d_ / .3, 0, 1)))[..., None] + (smooth(.014, 0, np.abs(d_)) * 34 * (.4 + sun_))[..., None]
        g = over(g, (c, smooth(-.004, .004, d_)))

    def walker(d, P, w):                                      # de espaldas, con el sol al frente
        k = (24, 11, 9, 255); O = lambda x, y, rx, ry, c: d.ellipse(P([(x - rx, y - ry)])[0] + P([(x + rx, y + ry)])[0], fill=c)
        d.polygon(P([(.08, .9), (.24, .88), (-.18, 1.12), (-.36, 1.12)]), fill=(62, 25, 13, 220))
        d.line(P([(.125, .7), (.115, .9)]), fill=k, width=w(.05)); d.line(P([(.195, .7), (.21, .865)]), fill=k, width=w(.048)); O(.105, .905, .034, .014, k); O(.216, .868, .03, .013, k)
        d.polygon(P(curve([(.135, .13), (.075, .165), (.055, .27), (.068, .42), (.05, .6), (.038, .77), (.1, .755), (.165, .78), (.25, .765), (.262, .6), (.245, .42), (.265, .27), (.248, .165), (.19, .13)])), fill=k)
        d.polygon(P([(.115, .145), (.13, .095), (.2, .095), (.213, .145)]), fill=(32, 15, 11, 255)); O(.165, .062, .036, .05, k); O(.165, .04, .039, .034, (18, 8, 7, 255))
        d.line(P(curve([(.06, .22), (.05, .36), (.052, .46)])), fill=k, width=w(.036), joint="curve"); d.line(P(curve([(.262, .22), (.276, .36), (.27, .46)])), fill=k, width=w(.036), joint="curve")
        for p, k_ in (([(.245, .165), (.27, .225), (.287, .34), (.284, .45)], .009), ([(.25, .5), (.268, .62), (.255, .765)], .008), ([(.2, .035), (.203, .07), (.196, .1)], .008), ([(.128, .035), (.126, .07)], .006)):
            d.line(P(curve(p)), fill=(250, 172, 92, 255), width=w(k_), joint="curve")
        d.line(P(curve([(.162, .15), (.158, .5), (.166, .775)])), fill=(52, 24, 16, 255), width=w(.008)); d.line(P(curve([(.11, .4), (.165, .412), (.22, .4)])), fill=(50, 23, 15, 255), width=w(.012))
    g = mix(g, (238, 156, 78), .5 * smooth(.14, 0, np.abs(HY - .46 - .1 * (dust - .5))) * dust)               # polvo rasante
    return over(g, pil_layer(walker, .8, 0, .02))


def hologram(img, seed):
    """Baja a resolución final y la vuelve luz sobre humo: grano, líneas de barrido y borde deshecho."""
    small = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
                       .resize((HOLO_W * HRES, HOLO_H * HRES), Image.BOX), dtype=float)
    h, w, _ = small.shape
    sy, sx = np.mgrid[0:h, 0:w]
    X_, Y_ = (sx + .5 - w / 2) / (w / 2), (sy + .5 - h / 2) / (h / 2)
    small = posterize(small, 200, 4)
    n = fbm(w, h, seed, base=4, octaves=4)
    n = np.clip((n - .5) * 2.4 + .5, 0, 1)
    r = (np.abs(X_) ** 2.3 + np.abs(Y_) ** 2.3) ** (1 / 2.3)
    a = 1 - smooth(.55, 1.02, r + (n - .5) * .5)              # contorno irregular, comido por la bruma
    a *= smooth(1, .74, np.abs(X_)) * smooth(1, .74, np.abs(Y_))   # nunca llega al borde del lienzo
    a *= .78 + .22 * smooth(.25, .6, n)
    a *= np.where(sy % 3 == 2, .8, 1)                        # barrido
    lum_ = (small @ np.array([.3, .59, .11])) / 255
    a *= .78 + .22 * smooth(.02, .35, lum_)                   # lo oscuro deja ver la pirámide
    return rgba(small, np.round(a * 20) / 20 * 252)


def glow_haze(col, seed):
    """Luz que la proyección derrama en la bruma: manchas de humo iluminado en lugar de un óvalo liso."""
    w, h = W * 2, H * 2; y, x = np.mgrid[0:h, 0:w] / 2
    n = np.clip((fbm(w, h, seed, base=6, octaves=5) - .5) * 2.2 + .5, 0, 1)
    a = np.clip(1 - np.hypot((x - HOLO_CX) / 74, (y - HOLO_CY) / 48), 0, 1) ** 1.5 * (.35 + .9 * n)
    a = np.floor(a * 24 + bayer(h, w) + .5) / 24             # tramado fino: se funde sin escalones
    return f'<g transform="scale(.5)">{image(rgba(np.broadcast_to(np.array(col, float), (h, w, 3)), np.clip(a, 0, 1) * 200), up=1)}</g>'


def screen_keys(name, i):
    """Opacidad de la escena i: aparece con un parpadeo, se sostiene y se funde con la siguiente."""
    p0, p1, f = i * SP, (i + 1) * SP, 3.2
    k = [(p0, 0), (p0 + f * .35, .55), (p0 + f * .5, .25), (p0 + f, 1), (p0 + SP * .55, 1), (p0 + SP * .55 + .35, .72), (p0 + SP * .55 + .7, 1), (p1, 1)]
    k += [(p1 + f, 0)] if i < NS - 1 else []
    if i == NS - 1:                                           # la última se apaga al empezar la vuelta siguiente
        k = [(0, 1), (f, 0)] + k
    else:
        k = ([(0, 0)] if p0 > 0 else []) + k + [(100, 0)]
    css.append(f"@keyframes {name}{{" + "".join(f"{p:.2f}%{{opacity:{o}}}" for p, o in k) + "}")


spill = holo_spill(mid_mask)
HOLO_ART = []                                            # se guardan para el reflejo en los anteojos
for i, (make, hi) in enumerate(zip((holo_eye, holo_geisha, holo_unicorn, holo_desert), SCREENS)):
    k = nid("scr")
    screen_keys(k, i)
    art_ = make()
    HOLO_ART.append(np.clip(art_, 0, 255).astype(np.uint8))
    lay = hologram(art_, 400 + i * 10)
    body.append(f'<g opacity="{1 if i == 0 else 0}" style="animation:{k} {CYC}s infinite linear">{glow_haze(hi, 440 + i)}'
                f'<g transform="scale({1 / CR:.5f})">{image(rgba(np.broadcast_to(np.array(hi, float), spill.shape + (3,)), spill * 235), up=1)}</g>'
                f'<g transform="translate({HOLO_CX - HOLO_W / 2:g} {HOLO_CY - HOLO_H / 2:g}) scale({1 / HRES:.5f})">{image(lay, up=1)}</g></g>')
# humo industrial que pasa por delante de la proyección
body.append(fog_layer(38, 92, 61, (92, 106, 112), .28, 75))
body.append(fog_layer(62, 104, 67, (70, 82, 88), .32, 48, rev=True))

body.append(f'<g style="animation:red 2.2s infinite steps(1)"><circle cx="{PYR_C}" cy="{PYR_TOP - 13}" r="4" fill="url(#rg)" shape-rendering="auto"/>{rect(PYR_C - .4, PYR_TOP - 13.4, .8, .8, "#ec5a60")}</g>')
body.append(flight(25, .68, 32, 4, False, .95))   # auto volador medio
body.append(fog_layer(96, 128, 47, (62, 76, 86), .3, 60, rev=True))

body.append(flight(11, 1, 25, 10, True, 1))      # auto volador cercano (pasa detrás del personaje)

# ============================================================ 8. azotea en primer plano
ROOF = 112
ROOF_R = 4


def rooftop():
    """Azotea mojada: losa, cordón de hormigón, baranda de caño, equipos de aire, conductos y un mástil."""
    K = 2; k = ROOF_R * K; T0 = 80; im = Image.new("RGBA", (W * k, (H - T0) * k), (0, 0, 0, 0)); d = ImageDraw.Draw(im); r_ = random.Random(404)
    B = lambda x0, y0, x1, y1, c: d.rectangle([x0 * k, (y0 - T0) * k, max(x0 * k, x1 * k - 1), max((y0 - T0) * k, (y1 - T0) * k - 1)], fill=c)
    L = lambda p, c, w=.25: d.line([(x * k, (y - T0) * k) for x, y in p], fill=c, width=max(1, round(w * k)))
    rail, hi, dk = (17, 22, 28), (72, 86, 94), (8, 11, 15)
    # mástil reticulado con antenas y tensores
    L([(33.2, 112), (33.8, 86)], rail, .3); L([(35.4, 112), (34.8, 86)], (12, 16, 21), .3); L([(34.3, 86), (34.3, 82)], rail, .25)
    for i in range(10):
        y = 111 - i * 2.5; t = i / 10; a, b = 33.2 + .6 * t, 35.4 - .6 * t; L([(a, y), (b, y - 2.5)], rail, .18); L([(b, y), (a, y - 2.5)], (13, 17, 22), .18)
    for y, w_ in ((88, 2.6), (90.4, 3.4), (92.8, 2)):
        L([(34.3 - w_, y), (34.3 + w_, y)], rail, .22); L([(34.3 - w_, y - .12), (34.3 + w_, y - .12)], (48, 59, 66), .1)
    d.pieslice([(35 * k), (96 - T0) * k, 39.4 * k, (100.4 - T0) * k], 120, 300, fill=(26, 33, 40)); L([(35.2, 98.2), (39.4, 97.4)], rail, .25)
    L([(34.3, 88), (18, 112)], (15, 19, 24), .12); L([(34.3, 88), (52, 112)], (15, 19, 24), .12)
    # baranda: caños redondos con brillo arriba
    for i, x in enumerate(range(4, 236, 14)):
        B(x - .35, 103, x + .35, 112, rail); B(x - .35, 103, x - .1, 112, (44, 54, 61)); B(x - .9, 111.3, x + .9, 112, (28, 35, 42))
    for y, c in ((103, .85), (106, .5), (109, .5)):
        B(0, y, 236, y + c, rail); B(0, y, 236, y + .25, hi if y == 103 else (46, 56, 63))
    # conductos y equipos de aire
    B(120, 108.6, 176, 110.4, (20, 26, 32)); B(120, 108.6, 176, 108.9, (58, 70, 77))
    for x in range(124, 176, 9):
        B(x, 108.3, x + .7, 110.7, (30, 38, 45)); B(x, 110.4, x + .5, 112, dk)
    for x0, x1, y0 in ((178, 194, 101.6), (197, 214, 100)):
        B(x0, y0, x1, 111.4, (22, 28, 34)); B(x0 + (x1 - x0) * .66, y0, x1, 111.4, (15, 19, 24)); B(x0, y0, x1, y0 + .35, (92, 106, 112)); B(x0, y0, x0 + .25, 111.4, (56, 67, 74)); B(x0 + .6, 111.4, x1 - .6, 112, dk)
        for j in range(8):
            B(x0 + 1, y0 + 1.6 + j * .95, x0 + (x1 - x0) * .6, y0 + 2 + j * .95, (8, 11, 14)); B(x0 + 1, y0 + 2 + j * .95, x0 + (x1 - x0) * .6, y0 + 2.12 + j * .95, (44, 54, 60))
        cx, cy = x0 + (x1 - x0) * .82, y0 + 4.2; d.ellipse([(cx - 2.2) * k, (cy - 2.2 - T0) * k, (cx + 2.2) * k, (cy + 2.2 - T0) * k], fill=(7, 10, 13), outline=(42, 52, 58))
        for q in range(4):
            a = q * np.pi / 2 + .5; L([(cx, cy), (cx + np.cos(a) * 1.9, cy + np.sin(a) * 1.9)], (30, 38, 44), .5)
        for _ in range(9):
            x = r_.uniform(x0 + .5, x1 - 1); B(x, y0 + .4, x + .2, y0 + r_.uniform(1, 6), (34, 34, 33))
    B(60, 107, 63.4, 112, (24, 30, 36)); B(59.4, 106.4, 64, 107.2, (70, 82, 88)); B(60, 107.2, 60.4, 112, (52, 62, 68))                    # ventilación
    a = np.asarray(im.resize((W * ROOF_R, (H - T0) * ROOF_R), Image.BOX), float).copy(); a[..., 3] = (a[..., 3] > 110) * 255
    # losa: cordón y piso mojado que refleja las luces de la ciudad en franjas verticales
    y, x = np.mgrid[0:a.shape[0], 0:a.shape[1]]; y, x = T0 + (y + .5) / ROOF_R, (x + .5) / ROOF_R; n = fbm(a.shape[1], a.shape[0], 611, base=24)
    fl = y >= ROOF; c = np.full(a.shape[:2] + (3,), (9., 12, 16)) + (n[..., None] - .5) * 9
    c = np.where((y < ROOF + 1.6)[..., None], np.array([36, 44, 50.]) + (n[..., None] - .5) * 26, c); c = np.where((y < ROOF + .3)[..., None], [94, 108, 114], c); c = np.where(((y >= ROOF + 1.6) & (y < ROOF + 2.1))[..., None], [4, 6, 8], c)
    c = np.where(((y < ROOF + 1.6) & (x % 23 < .25))[..., None], [12, 15, 19], c)
    rip = fbm(a.shape[1], a.shape[0], 617, base=40, octaves=3); wet = np.clip((fbm(a.shape[1], a.shape[0], 613, base=9, octaves=3) - .47) * 7, 0, 1) * (y > ROOF + 2.3)
    c += wet[..., None] * np.array([10, 15, 18])
    for lx_, col in ((25, (190, 104, 48)), (36, (150, 46, 48)), (66, (180, 100, 48)), (72, (74, 128, 142)), (97, (204, 116, 74)), (103, (176, 118, 58)), (118, (180, 100, 48)), (146, (150, 128, 90)), (192, (140, 60, 72)), (206, (96, 112, 120)), (228, (84, 100, 108))):
        w_ = 1.3 + (y - ROOF) * .16; c += (np.exp(-((x - lx_ + (rip - .5) * 9) / w_) ** 2) * wet * (.4 + .6 * (rip > .5)) * .62)[..., None] * np.array(col, float)
    a[fl, :3] = c[fl]; a[fl, 3] = 255
    a[..., :3] = posterize(a[..., :3], 72, 4)
    # luz del holograma sobre caños, techos de equipos y agua
    lum_ = a[..., :3].max(-1); near_h = np.clip(1 - np.abs(x - HOLO_CX) / 96, 0, 1) ** 1.4
    glow_ = np.where(fl, wet * np.exp(-((x - HOLO_CX + (rip - .5) * 30) / 26) ** 2) * (rip > .46) * .5, np.clip((lum_ - 40) / 60, 0, 1) * .5) * near_h * (a[..., 3] > 0)
    glow_ = np.where((y >= ROOF) & (y < ROOF + .3), near_h * .7, glow_)
    return a, np.round(glow_ * 10) / 10, T0


roof_, roof_glow, RT0 = rooftop()
body.append(f'<g transform="translate(0 {RT0}) scale({1 / ROOF_R})">{image(roof_, up=1)}</g>')
for i, hi in enumerate(SCREENS):
    k = nid("rf"); screen_keys(k, i)
    lay = rgba(np.broadcast_to(np.array(hi, float), roof_glow.shape + (3,)), roof_glow * 230)
    body.append(f'<g opacity="{1 if i == 0 else 0}" style="animation:{k} {CYC}s infinite linear"><g transform="translate(0 {RT0}) scale({1 / ROOF_R})">{image(lay, up=1)}</g></g>')
body.append(f'<circle cx="34.3" cy="82" r="2.4" fill="url(#rg)" shape-rendering="auto" style="animation:red 1.8s infinite steps(1)"/>' + rect(34, 81.7, .6, .6, "#e8555c", ' style="animation:red 1.8s infinite steps(1)"'))

# ============================================================ 9. el personaje (tu avatar)
AR = 4                                                         # píxeles por unidad de escena
cut = Image.open(ROOT / "assets" / "avatar-cutout.png").convert("RGBA")
cut = cut.crop(cut.getchannel("A").getbbox())                  # 287x460
CH = 122 * AR
CW = round(cut.width * CH / cut.height / AR) * AR
small = np.asarray(cut.resize((CW, CH), Image.LANCZOS), dtype=float)
CX, CY = W - CW // AR, H - CH // AR
alpha = (small[..., 3] > 120).astype(float)
rgb = small[..., :3]
lum = (rgb @ np.array([.3, .59, .11])) / 255
ly, lx = np.mgrid[0:CH, 0:CW] / AR
put = lambda a: f'<g transform="translate({CX} {CY}) scale({1 / AR})">{image(a, up=1)}</g>'
# luz principal desde la izquierda (la ciudad) y caída hacia abajo / derecha
key = np.clip(1.18 - lx / (CW / AR) * .7 - np.clip((ly - 70) / 60, 0, 1) * .55, .2, 1.1)
graded = ramp(lum * key, [(0, (6, 8, 12)), (.18, (18, 23, 31)), (.38, (52, 54, 61)),
                          (.6, (124, 104, 95)), (.85, (204, 172, 148)), (1, (232, 210, 188))])
graded = lerp(graded, rgb * key[..., None], .22)
graded = posterize(graded, 64, strength=5)
body.append(put(rgba(graded, alpha * 255)))

# luz de borde (rim) del color del cartel, sincronizada: fuerte en el filo y sigue el relieve hacia adentro
soft = np.asarray(Image.fromarray((lum * 255).astype(np.uint8)).resize((CW // 6, CH // 6), Image.BOX).resize((CW, CH), Image.BICUBIC), float) / 255
rim = np.zeros((CH, CW))
for d in range(1, 5 * AR + 1):                                 # distancia al vacío por la izquierda
    gap = np.zeros((CH, CW), bool); gap[:, d:] = alpha[:, :-d] == 0; gap[:, :d] = True
    rim = np.maximum(rim, gap * (1 - (d - 1) / (5 * AR)) ** 1.7)
for d in range(1, 2 * AR + 1):                                 # y por arriba
    gap = np.zeros((CH, CW), bool); gap[d:] = alpha[:-d] == 0
    rim = np.maximum(rim, gap * .7 * (1 - (d - 1) / (2 * AR)) ** 1.7)
relief = np.clip(.62 + (lum - soft) * 5, .2, 1.15)             # mechones y poros atrapan o pierden luz
rim = np.clip(rim * relief * alpha * (ly < 100) * np.clip(1.2 - lx / (CW / AR), 0, 1), 0, 1)
rim = np.round(rim * 8) / 8

# los anteojos espejan la proyección que está mirando
lm = Image.new("L", (CW * 2, CH * 2), 0); d_ = ImageDraw.Draw(lm); sc = CH / cut.height * 2
LENS = ([(84, 184), (89, 178), (130, 172.5), (136, 177), (140, 210), (136, 220), (108, 225), (96, 222), (87, 208)],
        [(46, 190), (61, 190), (70.5, 195), (74, 211), (65.5, 227), (56, 220), (48, 204)])
for p in LENS:
    d_.polygon([(x * sc, y * sc) for x, y in p], fill=255)
lens = (np.asarray(lm.resize((CW, CH), Image.BOX), float) / 255) * alpha
for i, hi in enumerate(SCREENS):
    lay = rgba(np.broadcast_to(np.array(hi, float), (CH, CW, 3)), rim * 230)
    ref = np.zeros((CH, CW, 4)); s2 = CH / cut.height
    for (x0, x1, y0, y1) in ((80, 144, 168, 230), (42, 78, 184, 232)):
        a0, a1, b0, b1 = [round(v * s2) for v in (x0, x1, y0, y1)]
        q = np.asarray(Image.fromarray(HOLO_ART[i], "RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT).resize((a1 - a0, b1 - b0), Image.BOX), float)
        ref[b0:b1, a0:a1, :3] = q; ref[b0:b1, a0:a1, 3] = (.2 + .8 * q.max(-1) / 255) * 150
    ref[..., 3] = np.round(ref[..., 3] * lens / 12) * 12
    ref[..., :3] = posterize(ref[..., :3], 40, 5)
    lid = nid("rim")
    screen_keys(lid, i)
    body.append(f'<g opacity="{1 if i == 0 else 0}" style="animation:{lid} {CYC}s infinite linear">{put(ref)}{put(lay)}</g>')

# un brillo que cruza los cristales
css.append("@keyframes glint{0%,100%{transform:translateX(-14px)}50%{transform:translateX(14px)}}")
s = CH / cut.height / AR
clip = nid("lc")
defs.append(f'<clipPath id="{clip}">' + "".join('<polygon points="' + " ".join(f"{CX + x * s:.2f},{CY + y * s:.2f}" for x, y in p) + '"/>' for p in LENS) + '</clipPath>')
gx, gy = CX + 28, CY + 53
body.append(f'<g clip-path="url(#{clip})" shape-rendering="auto"><g style="animation:glint 6s infinite ease-in-out" fill="#dee9f0">'
            f'<polygon points="{gx},{gy - 12} {gx + 2.2},{gy - 12} {gx - 9.8},{gy + 12} {gx - 12},{gy + 12}" opacity=".26"/>'
            f'<polygon points="{gx + 3.2},{gy - 12} {gx + 3.9},{gy - 12} {gx - 8.1},{gy + 12} {gx - 8.8},{gy + 12}" opacity=".2"/></g></g>')


# ============================================================ 10. lluvia
css.append(f"@keyframes rain{{from{{transform:translate(0,0)}}to{{transform:translate(-8px,{H}px)}}}}")
for n, op, dur, ln, sw in [(210, .15, .95, 4, .22), (130, .2, .7, 6.5, .3), (34, .2, .5, 11, .45)]:   # tres distancias: fina y lenta, media, y pocas gotas cerca
    p = []
    for _ in range(n):
        x, y, l_ = random.uniform(0, W + 8), random.uniform(0, H), ln * random.uniform(.6, 1.2)
        p += [f"M{x + dx:.1f} {y + dy:.1f}l{-l_ / 16:.2f} {l_:.1f}" for dx, dy in ((0, 0), (8, -H))]
    body.append(f'<g style="animation:rain {dur}s infinite linear"><path d="{"".join(p)}" stroke="#c8d4e8" stroke-width="{sw}" opacity="{op}" shape-rendering="auto"/></g>')

# ============================================================ 11. viñeta
defs.append('<radialGradient id="vig" cx=".5" cy=".5" r=".75"><stop offset=".55" stop-color="#000" stop-opacity="0"/>'
            '<stop offset="1" stop-color="#000" stop-opacity=".65"/></radialGradient>')
body.append(rect(0, 0, W, H, "url(#vig)"))
body.append(rect(0, 0, W, 6, "#000") + rect(0, H - 6, W, 6, "#000"))  # franjas cinemascope

# ============================================================ salida
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{OUT_W}" height="{OUT_H}" '
       f'shape-rendering="crispEdges"><defs>{"".join(defs)}</defs><style>{"".join(css)}</style>'
       f'{rect(0, 0, W, H, "#05060c")}{"".join(body)}</svg>')
out = ROOT / "assets" / "lucas-himelfarb-banner-v3.svg"
out.write_text(svg)
print(f"{out} ({len(svg) // 1024} KB)")
