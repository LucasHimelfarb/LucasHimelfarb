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


def image(rgba, x=0, y=0, attrs=""):
    """Incrusta un array RGBA (uint8) recortado a su bbox como <image>."""
    a = np.asarray(rgba, dtype=np.uint8)
    ys, xs = np.nonzero(a[..., 3])
    if len(xs) == 0:
        return ""
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop = Image.fromarray(a[y0:y1, x0:x1], "RGBA")
    crop = crop.resize((crop.width * UP, crop.height * UP), Image.NEAREST)
    buf = io.BytesIO()
    crop.save(buf, "PNG", optimize=True)
    uri = base64.b64encode(buf.getvalue()).decode()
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
def silhouette(kind, x, bw, top, flip=False):
    """Máscara (H,W) de un edificio con forma no rectangular."""
    m = np.zeros((H, W), bool)
    bh = H - top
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
            m[max(0, top - random.randint(4, 9)):top, cx] = True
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

far_col = lerp(np.array([16, 24, 32]), haze_col(yy), .55)
scene = np.where(far[..., None] > 0, far_col, sky)
lights_col = np.array([214, 178, 122])
scene = np.where(far_lights[..., None] > 0, lerp(far_col, lights_col, far_lights[..., None] * .7), scene)

# resplandor del horizonte sobre todo
glow = np.exp(-((yy - HORIZON) / 18) ** 2)[..., None] * np.array([40, 34, 22])
scene = scene + glow * .6
layer_bg = posterize(scene, 40)
body.append(image(rgba(layer_bg, np.full((H, W), 255))))

# ============================================================ 3. llamaradas (animadas)
css.append("@keyframes flare{0%,100%{transform:scaleY(.2);opacity:.2}8%{transform:scaleY(1);opacity:1}"
           "18%{transform:scaleY(.7);opacity:.9}30%{transform:scaleY(.1);opacity:0}}"
           "@keyframes fglow{0%,100%{opacity:.05}8%{opacity:.45}25%{opacity:.1}}")
defs.append('<radialGradient id="fg"><stop offset="0" stop-color="#d9a066" stop-opacity=".9"/>'
            '<stop offset="1" stop-color="#a8623a" stop-opacity="0"/></radialGradient>')
for i, sx in enumerate(stacks):
    dur, dl = random.uniform(5, 8), random.uniform(0, 5)
    top = HORIZON - 14
    body.append(f'<ellipse cx="{sx + 1}" cy="{top - 4}" rx="16" ry="12" fill="url(#fg)" '
                f'style="animation:fglow {dur:.1f}s {dl:.1f}s infinite"/>')
    flame = (rect(sx, top - 3, 2, 3, "#f0dcb0") + rect(sx - 1, top - 7, 4, 4, "#d9a860")
             + rect(sx, top - 11, 2, 4, "#b87840") + rect(sx + 1, top - 13, 1, 2, "#8a5234"))
    body.append(f'<g style="transform-origin:{sx + 1}px {top}px;animation:flare {dur:.1f}s {dl:.1f}s infinite">{flame}</g>')

# ============================================================ 4. reflectores desde la ciudad
defs.append('<linearGradient id="sl" x1="0" y1="1" x2="0" y2="0">'
            '<stop offset="0" stop-color="#d8e8ff" stop-opacity=".22"/>'
            '<stop offset="1" stop-color="#d8e8ff" stop-opacity="0"/></linearGradient>')
for i, (ox, d, a0, a1) in enumerate([(52, 11, -28, 10), (138, 14, 18, -16), (206, 9, -10, 22)]):
    k = nid("sw")
    css.append(f"@keyframes {k}{{0%,100%{{transform:rotate({a0}deg)}}50%{{transform:rotate({a1}deg)}}}}")
    body.append(f'<g style="transform-origin:{ox}px 110px;animation:{k} {d}s infinite ease-in-out">'
                f'<polygon points="{ox - 1},110 {ox + 1},110 {ox + 12},-20 {ox - 12},-20" fill="url(#sl)"/></g>')

# ============================================================ autos voladores policiales
# Sprite de 88x30 px dibujado al doble de densidad que la escena (1 px = 0.5 unidades).
CAR_W, CAR_H, CAR_PX = 88, 30, .5
FONT = {"P": "110101110100100", "O": "111101101101111", "L": "100100100100111",
        "I": "111010010010111", "C": "111100100100111", "E": "111100110100111"}


def car_sprite(ltr):
    """Patrullero aéreo blindado, de perfil. Devuelve RGBA (CAR_H, CAR_W, 4)."""
    im = Image.new("RGBA", (CAR_W, CAR_H))
    d = ImageDraw.Draw(im)
    poly = lambda pts, c: d.polygon(pts, fill=c)
    line = lambda pts, c: d.line(pts, fill=c)
    box = lambda x0, y0, x1, y1, c: d.rectangle((x0, y0, x1, y1), fill=c)
    # alerón de cola
    poly([(6, 4), (11, 4), (20, 11), (9, 11)], "#151c25")
    line([(6, 4), (11, 4), (19, 10)], "#5d6f7c")
    # casco: mitad superior, flanco y panza en tres planos de luz
    poly([(4, 14), (10, 11), (28, 10), (36, 5), (51, 5), (63, 11), (80, 15), (84, 18), (80, 20), (6, 20)], "#1f2933")
    poly([(4, 15), (84, 18), (80, 21), (66, 23), (14, 23), (5, 20)], "#161e27")
    poly([(8, 21), (79, 21), (66, 24), (14, 24)], "#131b23")
    # luz de cielo sobre las aristas superiores
    line([(5, 14), (10, 11), (28, 10), (36, 5), (51, 5)], "#7d909c")
    line([(52, 6), (63, 11), (80, 15), (83, 17)], "#8fa1ab")
    line([(12, 12), (30, 12)], "#2f3c48")
    # cabina: vidrio oscuro, parantes y reflejos
    poly([(38, 7), (50, 7), (59, 11), (35, 11)], "#0d171f")
    line([(37, 8), (49, 8)], "#1d3440")
    line([(52, 8), (58, 11)], "#4f7482")
    line([(41, 11), (44, 7)], "#35525f")
    line([(47, 7), (47, 11)], "#1f2933")
    line([(34, 12), (61, 12)], "#0b1016")
    # puerta y paneles
    poly([(41, 13), (60, 13), (63, 19), (41, 19)], "#8d989e")
    line([(41, 13), (60, 13)], "#b4bdc0")
    line([(41, 19), (63, 19)], "#5f6a71")
    line([(52, 13), (52, 19)], "#4a555d")
    box(54, 15, 56, 15, "#39434b")
    line([(64, 13), (66, 20)], "#0b1016")
    line([(67, 15), (78, 17)], "#3a4854")
    line([(68, 18), (77, 19)], "#0b1016")
    # franja inferior y rejillas del motor
    line([(8, 20), (78, 20)], "#4a5a66")
    for gx in (7, 9, 11):
        line([(gx, 14), (gx, 18)], "#070a0e")
    # toberas orientables
    for x0, x1 in ((10, 27), (60, 73)):
        poly([(x0, 21), (x1, 21), (x1 - 2, 26), (x0 + 2, 26)], "#2b3843")
        line([(x0, 21), (x1, 21)], "#566773")
        line([(x0 + 2, 23), (x1 - 2, 23)], "#0b1016")
        box(x0 + 3, 26, x1 - 3, 26, "#4a5b67")
    # barra de luces apagada, antena, faros
    box(38, 3, 48, 4, "#10161d")
    box(39, 3, 42, 3, "#4a1c22"); box(44, 3, 47, 3, "#1c2c54")
    line([(31, 4), (31, 8)], "#3a4854")
    box(81, 17, 83, 18, "#e6eef0")
    box(4, 16, 4, 18, "#a8323a")
    if not ltr:
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        d = ImageDraw.Draw(im)
    x = 15 if ltr else CAR_W - 15 - 23                                    # rótulo, nunca espejado
    for ch in "POLICE":
        for i, bit in enumerate(FONT[ch]):
            if bit == "1":
                d.point((x + i % 3, 14 + i // 3), "#c3ccd0")
        x += 4
    return im


css.append("@keyframes red{0%,49%{opacity:1}50%,100%{opacity:.08}}"
           # destello doble por color, alternado, como una baliza real
           "@keyframes sr{0%,9%,18%,27%{opacity:1}10%,17%,28%,100%{opacity:0}}"
           "@keyframes sb{0%,49%,60%,67%,78%,100%{opacity:0}50%,59%,68%,77%{opacity:1}}"
           "@keyframes thr{0%,100%{opacity:.8}30%{opacity:.6}60%{opacity:.9}80%{opacity:.7}}"
           "@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(1px)}}")
defs.append('<linearGradient id="hl" x1="0" y1="0" x2="1" y2="0">'
            '<stop offset="0" stop-color="#e4eef2" stop-opacity=".34"/>'
            '<stop offset="1" stop-color="#e4eef2" stop-opacity="0"/></linearGradient>')
for gid, c, op in (("tg", "#8fc0d4", .55), ("rg", "#e0333f", .6), ("bg", "#3f6fe0", .65)):
    defs.append(f'<radialGradient id="{gid}"><stop offset="0" stop-color="{c}" stop-opacity="{op}"/>'
                f'<stop offset="1" stop-color="{c}" stop-opacity="0"/></radialGradient>')


def flying_car(scale, ltr):
    """Auto en unidades de escena. El sprite se remuestrea para conservar el tamaño de píxel."""
    f = CAR_PX * scale
    im = car_sprite(ltr)
    if scale != 1:
        a = np.asarray(im.resize((round(CAR_W * scale), round(CAR_H * scale)), Image.LANCZOS)).copy()
        a[..., 3] = np.where(a[..., 3] > 110, 255, 0)
        im = Image.fromarray(a)
    flip = "" if ltr else f' transform="translate({CAR_W * f:g} 0) scale(-1 1)"'
    under = f'<g{flip}><g transform="scale({f:g})">'
    under += '<polygon points="83,17 83,19 176,40 176,14" fill="url(#hl)"/>'
    for cx, rx, dl in ((18.5, 11, 0), (66.5, 9, .15)):
        under += (f'<g style="animation:thr .5s {dl}s infinite"><ellipse cx="{cx}" cy="28" rx="{rx}" ry="5" fill="url(#tg)"/>'
                  + rect(cx - 5, 27, 10, 1, "#c4dde6") + rect(cx - 3, 28, 6, 1, "#7fa9ba") + "</g>")
    under += "</g></g>"
    sprite = f'<g transform="scale({CAR_PX})">{image(np.asarray(im))}</g>'
    over = f'<g{flip}><g transform="scale({f:g})">'
    for an, gid, x, c, hot in (("sr", "rg", 39, "#f04a52", "#ffd2d0"), ("sb", "bg", 44, "#5a86f0", "#d4e0ff")):
        over += (f'<g style="opacity:0;animation:{an} 1.3s infinite steps(1)">'
                 f'<ellipse cx="{x + 2}" cy="4" rx="15" ry="9" fill="url(#{gid})"/>'
                 + rect(x, 2, 4, 2, c) + rect(x + 1, 2, 2, 1, hot) + "</g>")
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
                    f'{rect(0, 0, 2, 1, col)}</g>')
body.append(flight(37, .4, 44, -6, True, .75))    # auto volador muy lejano

# ============================================================ 5. niebla lejana (deriva)
def fog_layer(y0, y1, seed, color, maxa, dur, rev=False):
    n = fbm(W, H, seed, base=4, octaves=3, tile=True)
    prof = np.clip(1 - np.abs((yy - (y0 + y1) / 2) / ((y1 - y0) / 2)), 0, 1) ** 1.5
    a = np.clip((n - .35) * 2.2, 0, 1) * prof
    a = np.round(a * 4) / 4 * maxa  # alfa escalonado (look pixel)
    a = np.where(bayer(H, W) + .5 < (a / maxa) * 1.2, a, a * .5)
    layer = rgba(np.broadcast_to(np.array(color, float), (H, W, 3)), a * 255)
    k = nid("fog")
    frm, to = (-W, 0) if rev else (0, -W)
    css.append(f"@keyframes {k}{{from{{transform:translateX({frm}px)}}to{{transform:translateX({to}px)}}}}")
    img = image(layer)
    img2 = image(layer, x=W)
    return f'<g style="animation:{k} {dur}s infinite linear">{img}{img2}</g>'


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
layer_mid = posterize(mid_rgb, 32, strength=8)
body.append(image(rgba(layer_mid, mid * 255)))
css.append("@keyframes wfl{0%,100%{opacity:1}40%{opacity:1}41%{opacity:.1}63%{opacity:.1}64%{opacity:1}}")
body.append(image(flick.astype(np.uint8), attrs=' style="animation:wfl 11s infinite steps(1)"'))

# ============================================================ 7. cartel holográfico (3 pantallas)
CYC = 20  # 4 pantallas x 5 s
SCREENS = [((178, 62, 62), (38, 10, 14)), ((124, 190, 208), (10, 28, 40)), ((212, 160, 92), (44, 28, 14)),
           ((138, 158, 104), (18, 28, 20))]
NS = len(SCREENS); SP = 100 / NS
bx, by, bw_, bh_ = BILL
for i, (hi, lo) in enumerate(SCREENS):
    g = np.zeros((bh_, bw_, 3))
    t = np.linspace(0, 1, bh_)[:, None]
    g[:] = lerp(np.array(lo), np.array(hi), (.25 + .5 * t * (i != 1) + .5 * (1 - t) * (i == 1))[..., None] * .7)
    rr = np.random.default_rng(100 + i)
    if i == 0:   # columnas de glifos
        for cx in range(2, bw_ - 2, 4):
            for cy in range(2, bh_ - 2, 3):
                if rr.random() < .7:
                    w_ = rr.integers(1, 3)
                    g[cy:cy + 2, cx:cx + w_] = (236, 216, 208)
    elif i == 1:  # ojo / iris
        cy, cx = bh_ // 2, bw_ // 2
        m = ((np.mgrid[0:bh_, 0:bw_][0] - cy) / 7) ** 2 + ((np.mgrid[0:bh_, 0:bw_][1] - cx) / 8) ** 2
        g[m < 1] = (192, 222, 230); g[m < .45] = (30, 78, 98); g[m < .12] = (5, 10, 20)
    elif i == 2:  # franjas + bloque de texto
        g[::4] = lerp(g[::4], np.array([226, 206, 170]), .5)
        g[bh_ // 2 - 4:bh_ // 2 + 4, 3:bw_ - 3] = (232, 218, 190)
        for cx in range(4, bw_ - 4, 3):
            g[bh_ // 2 - 2:bh_ // 2 + 2, cx] = (90, 30, 10)
    else:        # Limao: rodaja de lima
        gy, gx = np.mgrid[0:bh_, 0:bw_]
        cy, cx = 11, bw_ / 2 - .5
        d = np.hypot(gy - cy, gx - cx)
        ang = np.arctan2(gy - cy, gx - cx)
        g[d < 8] = (62, 98, 44); g[d < 7] = (146, 166, 106); g[d < 6] = (194, 206, 160)
        seg = (np.abs(np.sin(ang * 3.5)) < .22) & (d < 6) & (d > 1.2)
        g[seg] = (128, 148, 90)
        g[d < 1.2] = (222, 232, 196)
    g[::2] *= .82  # scanlines
    full = np.zeros((H, W, 4))
    full[by:by + bh_, bx:bx + bw_, :3] = posterize(g, 12, 10)
    full[by:by + bh_, bx:bx + bw_, 3] = 255
    k = nid("scr")
    p0, p1 = i * SP, (i + 1) * SP
    css.append(f"@keyframes {k}{{0%,100%{{opacity:0}}{max(p0 - .5, 0):.2f}%{{opacity:0}}{p0 + .01:.2f}%{{opacity:1}}"
               f"{p0 + 1:.2f}%{{opacity:.3}}{p0 + 1.6:.2f}%{{opacity:1}}{p1 - .01:.2f}%{{opacity:1}}{p1:.2f}%{{opacity:0}}}}"
               if i else
               f"@keyframes {k}{{0%{{opacity:1}}{SP - .01:.2f}%{{opacity:1}}{SP:.2f}%,99.99%{{opacity:0}}100%{{opacity:1}}}}")
    # halo de luz del cartel
    defs.append(f'<radialGradient id="bh{i}"><stop offset="0" stop-color="{hexc(hi)}" stop-opacity=".38"/>'
                f'<stop offset="1" stop-color="{hexc(hi)}" stop-opacity="0"/></radialGradient>')
    body.append(f'<g style="animation:{k} {CYC}s infinite steps(1)">'
                f'<ellipse cx="{bx + bw_ / 2}" cy="{by + bh_ / 2}" rx="38" ry="34" fill="url(#bh{i})"/>'
                f'{image(full.astype(np.uint8))}</g>')
body.append(rect(bx - 1, by - 1, bw_ + 2, 1, "#0c0b12") + rect(bx - 1, by + bh_, bw_ + 2, 1, "#0c0b12"))

body.append(rect(PYR_C - 1, PYR_TOP - 13, 2, 1, "#d23a44", ' style="animation:red 2.2s infinite steps(1)"'))
body.append(flight(19, .68, 32, 4, False, .95))   # auto volador medio
body.append(fog_layer(96, 128, 47, (62, 76, 86), .3, 60, rev=True))

body.append(flight(11, 1, 25, 10, True, 1))      # auto volador cercano (pasa detrás del personaje)

# ============================================================ 8. azotea en primer plano
near = np.zeros((H, W)); near_rgb = np.zeros((H, W, 3))
ROOF = 112
near[ROOF:, :] = 1
near_rgb[ROOF:, :] = (7, 10, 14)
near_rgb[ROOF, :] = (58, 68, 74)            # borde con luz del horizonte
near_rgb[ROOF + 1, :] = (20, 26, 32)
for px in range(4, 236, 14):                # baranda
    near[ROOF - 9:ROOF, px] = 1; near_rgb[ROOF - 9:ROOF, px] = (12, 16, 21)
near[ROOF - 9, 0:236] = 1; near_rgb[ROOF - 9, 0:236] = (40, 50, 56)
near[ROOF - 5, 0:236] = 1; near_rgb[ROOF - 5, 0:236] = (15, 20, 26)
# equipos de aire y antena en la azotea
near[ROOF - 7:ROOF, 196:212] = 1; near_rgb[ROOF - 7:ROOF, 196:212] = (11, 15, 20)
near_rgb[ROOF - 7, 196:212] = (46, 56, 62)
near[ROOF - 26:ROOF, 34] = 1; near_rgb[ROOF - 26:ROOF, 34] = (11, 15, 20)
for ry in range(ROOF + 4, H, 3):            # charcos que reflejan
    for rx in range(0, 240, 5):
        if random.random() < .18:
            near_rgb[ry, rx:rx + random.randint(2, 6)] = random.choice([(28, 38, 46), (24, 44, 52), (62, 52, 38)])
body.append(image(rgba(near_rgb, near * 255)))
body.append(rect(34, ROOF - 27, 1, 1, "#d23a44", ' style="animation:red 1.8s infinite steps(1)"'))

# ============================================================ 9. el personaje (tu avatar)
cut = Image.open(ROOT / "assets" / "avatar-cutout.png").convert("RGBA")
cut = cut.crop(cut.getchannel("A").getbbox())                  # 287x460
CH = 122
CW = round(cut.width * CH / cut.height)
small = np.asarray(cut.resize((CW, CH), Image.LANCZOS), dtype=float)
CX, CY = W - CW, H - CH
alpha = (small[..., 3] > 120).astype(float)
rgb = small[..., :3]
lum = (rgb @ np.array([.3, .59, .11])) / 255
ly, lx = np.mgrid[0:CH, 0:CW]
# luz principal desde la izquierda (la ciudad) y caída hacia abajo / derecha
key = np.clip(1.18 - lx / CW * .7 - np.clip((ly - 70) / 60, 0, 1) * .55, .2, 1.1)
graded = ramp(lum * key, [(0, (6, 8, 12)), (.18, (18, 23, 31)), (.38, (52, 54, 61)),
                          (.6, (124, 104, 95)), (.85, (204, 172, 148)), (1, (232, 210, 188))])
graded = lerp(graded, rgb * key[..., None], .22)
graded = posterize(graded, 28, strength=10)
body.append(image(rgba(graded, alpha * 255), CX, CY))

# luz de borde (rim) y relleno del color del cartel, sincronizada
left_edge = np.zeros((CH, CW))
for d, w_ in [(1, 1.0), (2, .8), (3, .45), (5, .2)]:
    sh = np.zeros_like(alpha); sh[:, d:] = alpha[:, :-d]
    left_edge = np.maximum(left_edge, (alpha - sh > 0) * 0 + ((alpha > 0) & (np.roll(alpha, d, 1) == 0) | (lx < d) & (alpha > 0)) * w_)
top_edge = ((alpha > 0) & (np.roll(alpha, 1, 0) == 0)).astype(float) * .7
rim = np.clip(np.maximum(left_edge, top_edge) * (lum > .08) * (ly < 100) * np.clip(1.2 - lx / CW, 0, 1), 0, 1)
rim = np.round(rim * 3) / 3
for i, (hi, _) in enumerate(SCREENS):
    k = f"scr{[n for n in range(1, 100)][0]}"
    lay = rgba(np.broadcast_to(np.array(hi, float), (CH, CW, 3)), rim * 230)
    lid = nid("rim")
    p0, p1 = i * SP, (i + 1) * SP
    if i == 0:
        css.append(f"@keyframes {lid}{{0%,{SP - .01:.2f}%{{opacity:1}}{SP:.2f}%,99.99%{{opacity:0}}100%{{opacity:1}}}}")
    else:
        css.append(f"@keyframes {lid}{{0%,{p0 - .01:.2f}%{{opacity:0}}{p0:.2f}%,{p1 - .01:.2f}%{{opacity:1}}{p1:.2f}%,100%{{opacity:0}}}}")
    body.append(f'<g style="animation:{lid} {CYC}s infinite steps(1)">{image(lay, CX, CY)}</g>')

# reflejo de la ciudad en los anteojos
s = CH / cut.height
ox = (cut.getchannel("A").getbbox() if False else (173, 0))[0]
LX0, LY0, LX1, LY1 = [round(v) for v in ((214 - 173) * s, 176 * s, (318 - 173) * s, 226 * s)]
lens = np.zeros((CH, CW))
lens[LY0:LY1, LX0:LX1] = 1
lens *= (alpha > 0) * (rgb[..., 2] > rgb[..., 0] * .95) * (lum > .25)
css.append("@keyframes glint{0%,100%{transform:translateX(-14px)}50%{transform:translateX(14px)}}")
gl = np.zeros((CH, CW, 4))
for d in range(-30, 30):
    m = (lx - ly == d) | (lx - ly == d + 1)
    if d in (0, 1, 2):
        gl[m & (lens > 0)] = (222, 234, 240, 120)
lens_tint = rgba(np.broadcast_to(np.array([150, 188, 204], float), (CH, CW, 3)), lens * 40)
body.append(image(lens_tint, CX, CY))
clip = nid("lc")
defs.append(f'<clipPath id="{clip}"><rect x="{CX + LX0}" y="{CY + LY0}" width="{LX1 - LX0}" height="{LY1 - LY0}"/></clipPath>')
body.append(f'<g clip-path="url(#{clip})"><g style="animation:glint 6s infinite ease-in-out">{image(gl.astype(np.uint8), CX, CY)}</g></g>')


# ============================================================ 10. lluvia
css.append(f"@keyframes rain{{from{{transform:translate(0,0)}}to{{transform:translate(-8px,{H}px)}}}}")
for n, op, dur, ln in [(160, .16, 1.1, 3), (90, .26, .7, 5)]:
    drops = []
    for _ in range(n):
        x, y = random.randrange(0, W + 8), random.randrange(0, H)
        for dx, dy in [(0, 0), (8, -H)]:
            drops.append(f'<rect x="{x + dx}" y="{y + dy}" width="1" height="{ln}"/>')
    body.append(f'<g fill="#c8d4e8" opacity="{op}" style="animation:rain {dur}s infinite linear">{"".join(drops)}</g>')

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
