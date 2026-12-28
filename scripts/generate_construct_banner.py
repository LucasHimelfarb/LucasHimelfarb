#!/usr/bin/env python3
"""Genera assets/lucas-himelfarb-construct.svg: segundo banner del perfil.

Guiño a la escena del programa de entrenamiento: Claude (un mentor canoso de anteojos ámbar,
con la chispa de Claude en la solapa) camina adelante
y Lucas (Neo) lo sigue entre la multitud. Aparece de repente
una mujer de vestido rojo, Lucas se da vuelta a mirarla y ella se convierte en un
agente; después la calle se congela en código verde.

Uso:
    pip install pillow numpy
    python3 scripts/generate_construct_banner.py

Mismo formato que el banner principal (320x128 escalado a 800x320, franjas
cinemascope, viñeta).

Resolución: la escena se piensa en un espacio lógico de 320x128 (viewBox), pero
todo lo rasterizado (fondo, vereda, autos, árboles, gente) se dibuja a S veces esa
resolución y se coloca con el mismo tamaño lógico. Con el zoom de cámara el banner
se ve a ~3.1 px de pantalla por píxel lógico: con S = 3 cada píxel dibujado cae
casi 1:1 en la pantalla y los detalles (caras, ruedas, ventanas) salen nítidos.
"""
import base64
import io
import random
import re
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
W, H = 320, 128
OUT_W, OUT_H = 800, 320
S = 3                    # píxeles dibujados por píxel lógico (ver docstring)
HR = 6                   # ídem para Claude y Lucas: el doble, se aprecia en pantallas retina
SEED = 1999
random.seed(SEED)
rng = np.random.default_rng(SEED)

T = 32.0                 # ciclo maestro (s)
SHIFT = 4.0              # todos los eventos se corren 4 s: el congelado cierra la vuelta
F0, F1 = 24.0, 32.0      # congelado: los últimos 8 s; al terminar, todo empieza de nuevo (perfect loop)
WALK = T - (F1 - F0)     # tiempo efectivo caminando
TW = 2 * W               # ancho del tramo de fondo que se repite (una sola esquina: cuadra larga)
NEAR_SPEED = TW / WALK   # px/s de la fachada cercana (cámara que sigue a los protagonistas, ~1 m/s)

css = ["image{image-rendering:pixelated}"]
defs, body = [], []
uid = [0]


def nid(p):
    uid[0] += 1
    return f"{p}{uid[0]}"


def pct(t):
    return t / T * 100


# ============================================================ utilidades
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16) - .5


def bayer(h, w):
    return np.tile(BAYER, (h // 4 + 1, w // 4 + 1))[:h, :w]


def posterize(rgb, colors=40, strength=10):
    h, w, _ = rgb.shape
    x = np.clip(rgb + bayer(h, w)[..., None] * strength, 0, 255).astype(np.uint8)
    q = Image.fromarray(x, "RGB").quantize(colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    return np.asarray(q.convert("RGB"), dtype=float)


def to_palette(im, max_colors=255):
    """PNG indexado (mucho más liviano que RGBA). Alfa binario: índice 0 transparente.
    Si la imagen ya tiene pocos colores la conversión es exacta; si no, se cuantiza (median cut)."""
    if im.mode not in ("RGB", "RGBA"):
        return im
    a = np.asarray(im.convert("RGBA"))
    alpha = a[..., 3]
    if not np.isin(alpha, (0, 255)).all():
        return im                                            # alfa parcial: queda en RGBA
    op = alpha > 0
    cols = a[..., :3][op]
    if not len(cols):
        return im
    uniq, inv = np.unique(cols, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    if len(uniq) > max_colors:
        strip = Image.fromarray(cols[None].astype(np.uint8), "RGB")
        q = strip.quantize(max_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        inv = np.asarray(q).reshape(-1).astype(np.int64)
        uniq = np.asarray(q.getpalette()[:3 * max_colors], dtype=np.uint8).reshape(-1, 3)
    idx = np.zeros(alpha.shape, np.uint8)
    idx[op] = inv + 1
    p = Image.fromarray(idx, "P")
    pal = np.zeros((len(uniq) + 1, 3), np.uint8)
    pal[1:] = uniq
    p.putpalette(pal.reshape(-1).tolist())
    if not op.all():
        p.info["transparency"] = 0
    return p


def _png_bytes(im, **kw):
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True, **kw)
    return buf.getvalue()


# ------------------------------------------------ gradación de color
# Día nublado y verdoso, como la película: todo raster pasa por acá al incrustarse. Modos:
#   scene: la ciudad (desaturada y oscura) | hero: protagonistas (suave, conserva la piel)
#   crowd: los extras (apenas más vivos que la ciudad) | led: pantallas, que emiten luz
#   red: la mujer del vestido, único color fuerte de la escena | keep: sin tocar (lluvia de código)
GRADE = "scene"


def grade(rgb, mode):
    """rgb: array (..., 3) 0..255."""
    c = np.asarray(rgb, float) / 255
    if mode == "keep":
        return c * 255
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    lum = (c @ np.array([.3, .59, .11]))[..., None]
    if mode == "scene":
        green = np.clip((g - np.maximum(r, b)) * 4, 0, 1)[..., None]
        blue = np.clip((b - np.maximum(r, g)) * 4, 0, 1)[..., None]
        keep, gamma, gain, tone = .74 - .2 * green - .14 * blue, 1.22, .86, .4
    elif mode == "crowd":
        keep, gamma, gain, tone = .72, 1.16, .92, .3
    elif mode == "led":
        keep, gamma, gain, tone = .95, 1.06, .97, .1
    elif mode == "hero":
        keep, gamma, gain, tone = .74, 1.12, .95, .25
    else:
        keep, gamma, gain, tone = .92, 1.12, .95, .12
    out = lum + (c - lum) * keep
    out = np.clip(out, 0, 1) ** gamma * gain
    l2 = np.clip(lum ** gamma * gain, 0, 1)
    tint = np.array([.035, .058, .055]) * (1 - l2) + np.array([.90, .985, .89]) * l2   # sombras petróleo, luces verdosas
    return np.clip(out * (1 - tone) + tint * tone, 0, 1) * 255


def graded(im):
    a = np.asarray(im.convert("RGBA")).copy()
    a[..., :3] = np.round(grade(a[..., :3], im.info.get("grade", GRADE)))     # un raster puede traer su propio modo
    out = Image.fromarray(a, "RGBA")
    return out if im.mode == "RGBA" else out.convert("RGB")


def png_uri(im):
    """PNG embebido: prueba indexado (exacto si entra en 255 colores) y RGBA, y se queda con el más liviano.
    Con alfa parcial (brillos de la lluvia de código) el indexado lleva alfa por color."""
    im = graded(im)
    im.info = {}
    cands = [_png_bytes(im)]
    p = to_palette(im)
    if p.mode == "P":
        cands.append(_png_bytes(p, transparency=0) if "transparency" in p.info else _png_bytes(p))
    elif im.mode == "RGBA":
        cands.append(_png_bytes(im.quantize(128, method=Image.Quantize.FASTOCTREE)))
    return "data:image/png;base64," + base64.b64encode(min(cands, key=len)).decode()


def fnum(v):
    """Número corto para el SVG (los rasters a S x caen en fracciones de píxel lógico)."""
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"


def lw(im):
    """Ancho lógico de un sprite dibujado a S x."""
    return im.info.get("lw", im.width / im.info.get("res", S))


def lh(im):
    """Alto lógico de un sprite dibujado a S x."""
    return im.height / im.info.get("res", S)


def image(arr_or_im, x=0, y=0, attrs="", res=S):
    """<image> de un raster dibujado a `res` píxeles por píxel lógico, recortado a su contenido."""
    im = arr_or_im if isinstance(arr_or_im, Image.Image) else Image.fromarray(np.asarray(arr_or_im, np.uint8), "RGBA")
    if im.mode != "RGBA":
        im = im.convert("RGBA")
    res = im.info.get("res", res); x += im.info.get("ox", 0); y += im.info.get("oy", 0)      # sprites con escala propia
    bb = im.getchannel("A").getbbox()
    if not bb:
        return ""
    im = im.crop(bb)
    w, h = im.size
    return (f'<image x="{fnum(x + bb[0] / res)}" y="{fnum(y + bb[1] / res)}" width="{fnum(w / res)}" '
            f'height="{fnum(h / res)}" preserveAspectRatio="none" href="{png_uri(im)}"{attrs}/>')


def rect(x, y, w, h, fill, extra=""):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"{extra}/>'


def limb(d, p0, p1, w0, w1, col):
    """Segmento de extremidad con volumen: trapecio que se afina de w0 a w1, con extremos redondeados."""
    (x0, y0), (x1, y1) = p0, p1
    dx_, dy_ = x1 - x0, y1 - y0
    L_ = max(1e-6, np.hypot(dx_, dy_))
    nx_, ny_ = -dy_ / L_, dx_ / L_
    d.polygon([(x0 + nx_ * w0 / 2, y0 + ny_ * w0 / 2), (x1 + nx_ * w1 / 2, y1 + ny_ * w1 / 2),
               (x1 - nx_ * w1 / 2, y1 - ny_ * w1 / 2), (x0 - nx_ * w0 / 2, y0 - ny_ * w0 / 2)], fill=col)
    for (x, y), w_ in ((p0, w0), (p1, w1)):
        d.ellipse([x - w_ / 2, y - w_ / 2, x + w_ / 2, y + w_ / 2], fill=col)


def runs(px):
    rows = {}
    for x, y in px:
        rows.setdefault(y, []).append(x)
    out = []
    for y, xs in sorted(rows.items()):
        xs.sort(); s = p = xs[0]
        for x in xs[1:] + [None]:
            if x is not None and x == p + 1:
                p = x; continue
            out.append(f'<rect x="{s}" y="{y}" width="{p - s + 1}" height="1"/>')
            if x is not None: s = p = x
    return "".join(out)


def ramp(t, stops):
    t = np.clip(t, 0, 1)
    out = np.zeros(t.shape + (3,))
    for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
        m = (t >= p0) & (t <= p1)
        k = ((t - p0) / (p1 - p0))[..., None]
        out[m] = (np.array(c0) + (np.array(c1) - np.array(c0)) * k)[m]
    return out


MINI = {
 "A": ["010", "101", "111", "101", "101"], "B": ["110", "101", "110", "101", "110"],
 "C": ["011", "100", "100", "100", "011"], "D": ["110", "101", "101", "101", "110"],
 "E": ["111", "100", "110", "100", "111"], "F": ["111", "100", "110", "100", "100"],
 "G": ["011", "100", "101", "101", "011"], "H": ["101", "101", "111", "101", "101"],
 "I": ["111", "010", "010", "010", "111"], "J": ["001", "001", "001", "101", "010"],
 "K": ["101", "101", "110", "101", "101"], "L": ["100", "100", "100", "100", "111"],
 "M": ["101", "111", "111", "101", "101"], "N": ["110", "101", "101", "101", "101"],
 "O": ["010", "101", "101", "101", "010"], "P": ["110", "101", "110", "100", "100"],
 "Q": ["010", "101", "101", "110", "011"], "R": ["110", "101", "110", "101", "101"],
 "S": ["011", "100", "010", "001", "110"], "T": ["111", "010", "010", "010", "010"],
 "U": ["101", "101", "101", "101", "111"], "V": ["101", "101", "101", "101", "010"],
 "W": ["101", "101", "111", "111", "101"], "X": ["101", "101", "010", "101", "101"],
 "Y": ["101", "101", "010", "010", "010"], "Z": ["111", "001", "010", "100", "111"],
 "0": ["111", "101", "101", "101", "111"], "1": ["010", "110", "010", "010", "111"],
 "2": ["110", "001", "010", "100", "111"], "3": ["110", "001", "010", "001", "110"],
 "4": ["101", "101", "111", "001", "001"], "5": ["111", "100", "110", "001", "110"],
 "6": ["011", "100", "111", "101", "111"], "7": ["111", "001", "010", "010", "010"],
 "8": ["111", "101", "111", "101", "111"], "9": ["111", "101", "111", "001", "110"],
 " ": ["000"] * 5, ".": ["000", "000", "000", "000", "010"], ",": ["000", "000", "000", "010", "100"],
 ":": ["000", "010", "000", "010", "000"], "/": ["001", "001", "010", "100", "100"],
 ">": ["100", "010", "001", "010", "100"], "+": ["000", "010", "111", "010", "000"],
 "-": ["000", "000", "111", "000", "000"], "?": ["110", "001", "010", "000", "010"],
 "!": ["010", "010", "010", "000", "010"], "'": ["010", "010", "000", "000", "000"],
}


def mini_px(text, x0, y0):
    return {(x0 + i * 4 + x, y0 + y) for i, ch in enumerate(text)
            for y, r in enumerate(MINI[ch]) for x, b in enumerate(r) if b == "1"}


def window(t0, t1, name=None, fade=0.0):
    """Keyframes de opacidad: visible solo entre t0 y t1 del ciclo."""
    k = name or nid("w")
    a, b = pct(t0), pct(t1)
    if fade:
        f = pct(fade)
        css.append(f"@keyframes {k}{{0%,{max(a - f, 0):.3f}%{{opacity:0}}{a:.3f}%,{max(b - f, a):.3f}%{{opacity:1}}"
                   f"{b:.3f}%,100%{{opacity:0}}}}")
    else:
        css.append(f"@keyframes {k}{{0%,{max(a - .001, 0):.3f}%{{opacity:0}}{a:.3f}%,{b - .001:.3f}%{{opacity:1}}"
                   f"{b:.3f}%,100%{{opacity:0}}}}")
    return f"animation:{k} {T}s infinite linear"


def eff_to_real(e):
    return e if e < F0 else e + (F1 - F0)


def track(x0, v, span, margin, y):
    """Movimiento horizontal que se detiene durante el congelado y da la vuelta sin saltos."""
    x0 = x0 % span
    pts = [(0.0, x0)]
    pos = x0
    e = 0.0
    events = []
    # vueltas (wraps) en tiempo efectivo
    while True:
        if v > 0:
            dt = (span - pos) / v
        else:
            dt = pos / -v
        if e + dt >= WALK - 1e-9:
            break
        e += dt
        events.append(e)
        pos = 0.0 if v > 0 else span
    for e in sorted(events + [F0]):
        p = (x0 + v * e) % span
        if e in events:
            end, start = (span, 0.0) if v > 0 else (0.0, span)
            r = eff_to_real(e)
            pts += [(r, end), (r + .002, start)]
        else:  # inicio y fin del congelado
            pts += [(F0, p), (F1, p)]
    pts.append((T, pos + v * (WALK - e)))
    pts.sort(key=lambda q: q[0])
    k = nid("tk")
    frames = "".join(f"{pct(t):.3f}%{{transform:translate({x - margin:.2f}px,{y}px)}}" for t, x in pts)
    css.append(f"@keyframes {k}{{{frames}}}")
    return f"transform:translate({x0 - margin:.2f}px,{y}px);animation:{k} {T}s infinite linear"


# ============================================================ fondo: ciudad del constructo (de día, verdosa)
yy, xx = np.mgrid[0:H, 0:W]
LANE_FAR, LANE_NEAR = 103, 107                            # carriles de la vereda: van (derecha) / vienen (izquierda, como nosotros)
                                                         # (por delante de los canteros, que ocupan y 99..101.6 contra el cordón)
CAM_DY = 4                                               # la cámara baja un poco la mirada: entra más vereda abajo
ZOOM = 1.25                                              # cámara más cerca: la escena se agranda hacia el horizonte
PERSP_K, HORIZON = .67, 46                               # alto de una persona = PERSP_K * (pies - HORIZON)
GROUND = 96                                              # nuestra vereda (la avenida suma un carril de estacionamiento)
NEAR_LANE = 91                                           # base del carril de circulación cercano
sky = ramp(yy / H, [(0, (150, 172, 150)), (.5, (196, 210, 186)), (1, (210, 218, 196))])
# (el skyline plano del fondo se retiró: solo queda el cielo con bruma. El bucle se conserva
#  sin dibujar para no alterar la secuencia aleatoria del resto de la escena)
far = np.zeros((H, W), bool); far_rgb = sky.copy(); _discard = sky.copy()
x = 0
while x < W:
    bw, top = random.randint(14, 34), random.randint(6, 40)
    c = np.array(random.choice([(120, 138, 122), (132, 148, 128), (110, 126, 112)]), float)
    _discard[top:92, x:x + bw] = c
    _discard[top:92, x] = c + 18
    for wy in range(top + 3, 92, 4):
        for wx in range(x + 2, min(W, x + bw - 2), 3):
            _discard[wy:wy + 2, wx] = c - 22 if random.random() < .85 else c + 30
    x += bw + random.randint(0, 2)
# cielo con bruma, a S x (centro de cada píxel dibujado en coordenadas lógicas)
ys_S = (np.arange(H * S) + .5) / S
xs_S = (np.arange(W * S) + .5) / S
yyS = np.broadcast_to(ys_S[:, None], (H * S, W * S))
far_rgb = ramp(yyS / H, [(0, (150, 172, 150)), (.5, (196, 210, 186)), (1, (210, 218, 196))])
haze = np.clip((yyS - 20) / 70, 0, 1)[..., None]
far_rgb = far_rgb * (1 - haze * .35) + np.array([200, 212, 190]) * haze * .35
body.append(image(Image.fromarray(np.dstack([posterize(far_rgb, 24, 8), np.full((H * S, W * S), 255)]).astype(np.uint8), "RGBA")))

def stable_hash(x):
    """Hash estable entre ejecuciones (hash() de Python cambia en cada corrida con strings)."""
    return zlib.crc32(repr(x).encode())


# Escala de fachada a la distancia de la vereda de enfrente (una persona ~20 px = 1.75 m):
G_FLOOR, FLOOR_H, BAY = 32.0, 26.0, 18.0              # planta baja, piso y ancho de vano
BRICKS = [(150, 84, 66), (128, 74, 60), (110, 70, 58), (176, 150, 116), (164, 132, 100)]
CANOPY = [(40, 70, 52), (110, 36, 40), (30, 40, 70), (24, 26, 28)]


_LAT = np.random.default_rng(1999).random((256, 256))


def lat(i, j):
    """Valor al azar fijo por celda (ladrillo, sillar, ventana)."""
    return _LAT[np.asarray(i).astype(int) % 256, np.asarray(j).astype(int) % 256]


def vnoise(u, v, cu, cv_, k=0):
    """Ruido suave 0..1 en coordenadas de fachada: sirve igual de frente que en perspectiva."""
    x, y = u / cu + k * 17.3, v / cv_ + k * 7.7
    i, j = np.floor(x), np.floor(y); a, b = x - i, y - j; a, b = a * a * (3 - 2 * a), b * b * (3 - 2 * b)
    return (lat(i, j) * (1 - a) + lat(i + 1, j) * a) * (1 - b) + (lat(i, j + 1) * (1 - a) + lat(i + 1, j + 1) * a) * b


class Face:
    """Color de una cara, con mezclas que se esfuman con la distancia (det: 1 cerca, 0 lejos)."""

    def __init__(self, u, base, det):
        self.det = np.broadcast_to(np.asarray(det, float), u.shape)
        self.c = np.broadcast_to(np.asarray(base, float), u.shape + (3,)).copy()

    def mix(self, m, col, a=1.0):
        w = (m * a * self.det)[..., None]; self.c = self.c * (1 - w) + np.asarray(col, float) * w

    def mul(self, m, k):
        self.c *= 1 - (m * (1 - np.asarray(k)) * self.det)[..., None]


def bevel(x, y, x0, x1, y0, y1, e):
    """Luz de un tablero en relieve hundido: sombra arriba y a la izquierda, luz abajo y a la derecha. (y crece hacia arriba)"""
    ins = (x >= x0) & (x < x1) & (y >= y0) & (y < y1); dark = ins & ((x < x0 + e) | (y > y1 - e)); light = ins & ~dark & ((x > x1 - e) | (y < y0 + e))
    return ins, dark, light


def fire_escape(u, v, d):
    """Escalera de incendios: plataformas, barandas y tramos; un cuerpo de dos vanos cada cuatro. Devuelve (hierro, canto iluminado)."""
    rr, t = (v - G_FLOOR) % FLOOR_H, u - (np.floor(u / (BAY * 4)) * BAY * 4 + BAY)
    on = (v > G_FLOOR + 2) & (t >= -.4) & (t < 2 * BAY + .4) & (d > 14)
    plat = (rr >= 3) & (rr < 3.9); brace = (np.abs((3 - rr) - np.minimum(np.abs(t - 1.5), np.abs(t - 2 * BAY + 1.5)) * .9) < .22) & (rr < 3) & (rr > .4)
    top = (rr >= 10.9) & (rr < 11.4); mid = (rr >= 7.4) & (rr < 7.65); bal = ((t % 1.5) < .24) & (rr >= 3.9) & (rr < 11); post = ((t % 11.8) < .5) & (rr >= 3.9) & (rr < 11.9)
    s = (rr - 4) - (t - 4) * (FLOOR_H / 24); run = (t > 4) & (t < 28)
    string = run & ((np.abs(s) < .28) | (np.abs(s - 2.1) < .28)); tread = run & (s > 0) & (s < 2.1) & (((t - 4) % 1.25) < .26); hand = run & (np.abs(s - 6.4) < .16)
    iron = on & (plat | brace | top | mid | bal | post | string | tread | hand)
    return iron, on & ((plat & (rr > 3.65)) | (rr > 11.2) & top | run & (np.abs(s - 2.28) < .1))


def facade(u, v, hb, base, aw, det, bid, kind="shop", corner_edge=False, width=None):
    """Fachada de un barrio de Nueva York de los 90, a escala real, común a toda la ciudad.

    u: posición horizontal sobre la cara, v: altura sobre el piso, hb: altura del edificio.
    Cada edificio (bid) elige material y detalles con un hash estable: sillares de caliza (la mayoría), ladrillo rojo u
    ocre con hiladas, o hierro fundido estilo SoHo. Luz de arriba a la izquierda: vanos hundidos, salientes que arrojan
    sombra, hollín bajo las cornisas y chorreado bajo los alféizares.
    """
    hsh = stable_hash(bid)
    mat = ["stone", "stone", "stone", "brick", "brick", "tan", "iron"][hsh % 7]
    tone = np.asarray(base, float).mean() / 200
    base = np.array(BRICKS[hsh % 3] if mat == "brick" else BRICKS[3 + hsh % 2] if mat == "tan" else (208, 203, 188), float) * tone if mat != "stone" else np.asarray(base, float)
    trim = np.array([202, 197, 184]) * (base.mean() / 170 if mat in ("brick", "tan") else tone); trim = np.minimum(trim, 214)
    f = Face(u, base, det); D = f.det; near_ = np.clip(D * 2.2 - 1.2, 0, 1)                       # lo más fino, sólo de cerca
    d = hb - v; up = v >= G_FLOOR
    rr, fl = (v - G_FLOOR) % FLOOR_H, np.floor((v - G_FLOOR) / FLOOR_H); bx, bay = u % BAY, np.floor(u / BAY)
    if mat in ("brick", "tan"):
        rh, bl = .84, 2.5; r_ = np.floor(v / rh); uo = u + (r_ % 2) * bl / 2; h_ = lat(r_, np.floor(uo / bl))
        f.mul(up * near_, .8 + .32 * h_); f.mul((up & (h_ > .9)) * near_, .74)
        mort = up & (((v % rh) < .17) | ((uo % bl) < .17)); f.mix(mort * near_, base * .5 + 62, .62); f.mul((up & ((v % rh) > rh - .16) & ~mort) * near_, 1.14)
    elif mat == "stone":
        rh, bl = FLOOR_H / 6, BAY / 2; r_ = np.floor((v - G_FLOOR) / rh); uo = u + (r_ % 2) * bl / 2
        f.mul(up, .93 + .11 * lat(r_ + 40, np.floor(uo / bl))); q, w = (v - G_FLOOR) % rh, uo % bl
        f.mul((up & ((q < .22) | (w < .2))) * (.3 + .7 * near_), .7); f.mul((up & (((q > .22) & (q < .45)) | ((w > .2) & (w < .4)))) * near_, 1.07)
    else:
        col = up & (bx < 2.6); f.mul(col, np.interp(bx, [0, .5, 1.2, 2, 2.6], [.86, 1.16, 1.04, .8, .62])); f.mul(col & (np.abs((bx - 1.3) % .8 - .4) < .12), .84)
        cap = up & (bx < 3) & (rr > 22) & (rr < 24); f.mix(cap, trim * np.where(rr > 23.4, 1.1, .92)[..., None])
    grime = vnoise(u, v, 9, 14, 1) * .6 + vnoise(u, v, 2.4, 4, 2) * .4; f.mul(up, .9 + .17 * grime)
    streak = np.clip(vnoise(u, v, 1.1, 60, 3) - .5, 0, 1)
    if mat != "iron":                                                                             # pilastras entre vanos
        f.mul(up & (bx < .5), 1.09); f.mul(up & (bx >= BAY - 1.2) & (bx < BAY - .5), .85)
    # moldura de piso en tres cuerpos, y su sombra
    f.mix(up & (rr < 1.5), trim * np.interp(rr, [0, .3, .35, .9, .95, 1.4, 1.5], [.68, .74, .96, 1.0, .86, 1.12, 1.12])[..., None]); f.mul(up & (rr > FLOOR_H - 2.2), np.interp(rr, [FLOOR_H - 2.2, FLOOR_H], [1, .66]))
    # ventanas de guillotina
    w0, w1 = (3.0, 15.0) if mat == "iron" else (4.5, 13.5); h0, h1 = 6.0, (22.0 if mat == "iron" else 20.0)
    ok = up & (d > 10); in_u, s, t = (bx >= w0) & (bx < w1), (bx - w0) / (w1 - w0), (rr - h0) / (h1 - h0)
    win = ok & in_u & (rr >= h0) & (rr < h1); wid = (fl * 31 + bay * 17 + hsh) % 23
    if bid == ("f", 4):                                                                           # dos ventanas iguales, con luz: el déjà vu
        wid = np.where((fl == 0) & ((bay == 0) | (bay == 1)), 11, wid)
    if mat in ("stone", "iron"):                                                                  # marco de piedra moldurado
        ar = ok & (bx >= w0 - 1) & (bx < w1 + 1) & (rr >= h0) & (rr < h1) & ~win
        f.mix(ar, trim * np.where(bx < w0, np.interp(bx, [w0 - 1, w0 - .7, w0], [1.12, 1.02, .9]), np.interp(bx, [w1, w1 + .7, w1 + 1], [1.04, .9, .66]))[..., None])
    gl = np.array([25, 32, 36.]) + (np.clip(t, 0, 1) ** 1.6)[..., None] * np.array([66, 80, 82.])
    skyline = .32 + .3 * lat(np.floor(u / 2.3), wid); gl = gl * np.where(t < skyline, .74, 1)[..., None]
    diag = (s + t * .8 + wid * .13) % 1.3; gl = gl + (((diag > .3) & (diag < .42)) | ((diag > .47) & (diag < .5)))[..., None] * np.array([26, 32, 32.])
    fold = .8 + .2 * np.sin(bx * 8.5 + wid)
    warm = (wid == 11); gl = np.where(warm[..., None], np.array([206, 168, 108.]) * np.interp(t, [0, .5, .9, 1], [.62, .9, 1.12, .9])[..., None] * (1 - .25 * np.abs(s - .5))[..., None], gl)
    dr = ((wid % 5 == 1) | warm) & (np.abs(s - .5) > .27 + .12 * (1 - t)); gl = np.where(dr[..., None], np.array([168, 160, 140.]) * (fold * (.72 + .2 * t))[..., None], gl)
    drop = .9 - .5 * lat(wid, 7); sh_on = (wid % 7 == 3); gl = np.where((sh_on & (t > drop))[..., None], np.array([164, 156, 132.]) * (.86 + .12 * t)[..., None], gl); gl = np.where((sh_on & (np.abs(t - drop) < .02))[..., None], [104, 98, 82], gl)
    bl_ = (wid % 7 == 5) & (t > .12); gl = np.where(bl_[..., None], np.where((rr % .8 < .3)[..., None], [70, 74, 72], [146, 148, 140]), gl)
    pl = (wid % 9 == 4) & (t < .1 + .3 * vnoise(u, v, .8, .8, 5)); gl = np.where(pl[..., None], np.array([58, 80, 52.]) * (.7 + .7 * vnoise(u, v, .5, .5, 6))[..., None], gl)
    fr_c = np.array([(196, 194, 182), (54, 66, 60), (92, 66, 52)][(hsh // 7) % 3 if mat != "iron" else 1], float) * min(1, tone * 1.05)
    a_, b_ = bx - w0, w1 - bx; me = np.abs(rr - (h0 + h1) / 2)
    frame = (a_ < .62) | (b_ < .62) | (h1 - rr < .6) | (rr - h0 < .75) | (me < .38)
    munt = (np.abs(s - .5) < .014) & (hsh % 2 == 0)
    gl = np.where(munt[..., None], fr_c * .84, gl); gl = np.where(frame[..., None], fr_c * np.where((a_ < .16) | ((me < .38) & (rr < (h0 + h1) / 2 - .2)) | (b_ < .62) & (b_ > .46), .62, 1.0)[..., None], gl)
    gl = gl * np.where((rr > (h0 + h1) / 2 - 1) & (rr < (h0 + h1) / 2 - .38) & ~frame, .7, 1)[..., None]                                       # la hoja de arriba asoma sobre la de abajo
    gl = gl * (np.interp(h1 - rr, [0, 1.3, 2.2], [.36, .62, 1]) * np.interp(a_, [0, .8, 1.5], [.5, .72, 1]))[..., None]                           # derrame en sombra
    f.mix(win, gl)
    # dintel, alféizar, chorreado
    lin = ok & (bx >= w0 - 1.1) & (bx < w1 + 1.1) & (rr >= h1) & (rr < h1 + 2.3); f.mix(lin, trim * np.interp(rr, [h1, h1 + .3, h1 + 1.7, h1 + 1.8, h1 + 2.3], [.78, .96, 1.02, 1.16, 1.16])[..., None])
    key = lin & (np.abs(s - .5) < .07 + .02 * (rr - h1)); f.mul(key, 1.1); f.mul(lin & (np.abs(np.abs(s - .5) - .08 - .02 * (rr - h1)) < .012), .66)
    sil = ok & (bx >= w0 - 1.3) & (bx < w1 + 1.3) & (rr >= h0 - 1.4) & (rr < h0); f.mix(sil, trim * np.interp(rr, [h0 - 1.4, h0 - 1.1, h0 - .5, h0 - .4, h0], [.7, .9, .98, 1.18, 1.2])[..., None])
    un = ok & (bx >= w0 - .9) & (bx < w1 + 1.9) & (rr < h0 - 1.4) & (rr >= 1.5); f.mul(un, np.interp(rr, [h0 - 4, h0 - 2.6, h0 - 1.4], [1, .82, .58])); f.mul(ok & in_u & (rr < h0 - 1.4), 1 - .5 * streak)
    f.mul(ok & (bx >= w1 + 1.1) & (bx < w1 + 2) & (rr > h1 - .8) & (rr < h1 + 1.6), .8)
    # aire acondicionado de ventana
    ac = ok & (wid % 6 == 2) & (bx >= w0 + 1.6) & (bx < w1 - 1.6) & (rr >= h0 - .5) & (rr < h0 + 4.4); f.mix(ac, np.array([142, 144, 138]) * np.interp(rr, [h0 - .5, h0 + .2, h0 + 3.9, h0 + 4, h0 + 4.4], [.6, .86, .98, 1.26, 1.26])[..., None])
    f.mul(ac & (rr > h0 + .5) & (rr < h0 + 3.5) & (bx > w0 + 2.2) & (bx < w1 - 2.2) & ((bx % .5) < .22), .5); f.mul(ok & (wid % 6 == 2) & (bx >= w0 + 2.2) & (bx < w1 - .8) & (rr >= h0 - 2.6) & (rr < h0 - .5), .6)
    if mat in ("brick", "tan"):                                                                   # la sombra cae hacia abajo y a la derecha
        sd, _ = fire_escape(u - .9, v + 1.3, d - 1.3); f.mul(sd & up, .66); ir, hi = fire_escape(u, v, d); f.mix(ir, [30, 34, 35], .96); f.mix(hi, [92, 100, 98])
    gf, e = v < G_FLOOR, u % 40
    if kind == "lobby":
        ston = np.array([198, 194, 182]) * tone; g = v % 4.4; blk = lat(np.floor(v / 4.4) + 90, np.floor((u + (np.floor(v / 4.4) % 2) * 5) / 10))
        f.mix(gf, ston); f.mul(gf, (.92 + .12 * blk) * (.92 + .14 * grime)); f.mul(gf & (g < .5), .58); f.mul(gf & (g >= .5) & (g < .85), 1.1); f.mul(gf & (v < 2.4), .6)
        x = np.abs(e - 20); f.mix(gf & (x < 8) & (v < 23.6), ston * np.where(e < 20, 1.12, .82)[..., None])
        o = gf & (x < 6.8) & (v < 22.8); inn = np.array([222, 184, 122.]) * np.interp(v, [0, 8, 18, 22.8], [.42, .72, 1.06, .9])[..., None] * (1 - .05 * x)[..., None]
        bar = (x > 6.2) | (x < .42) | (np.abs(v - 18) < .5) | (v < 1.8) | ((v > 18) & (np.abs(x - 3.2) < .2)); inn = np.where(bar[..., None], np.array([84, 66, 42.]) * np.where(e < 14, .7, 1)[..., None], inn); inn = np.where(((np.abs(x - 1.1) < .22) & (v > 7) & (v < 12))[..., None], [226, 198, 130], inn)
        f.mix(o, inn); f.mul(o & (v > 20.6), .66)
        for q in (10, 30):                                                                        # apliques
            f.mix(gf & True, [255, 214, 146], .42 * np.exp(-(((e - q) / 3.2) ** 2 + ((v - 15) / 4.6) ** 2))); f.mix(gf & (np.abs(e - q) < .8) & (v > 13) & (v < 16.6), [250, 226, 170]); f.mix(gf & (np.abs(e - q) < 1) & ((np.abs(v - 12.8) < .3) | (np.abs(v - 16.8) < .3)), [34, 34, 32])
        can = gf & (x < 11) & (v >= 23.8) & (v < 27.4); f.mix(can, np.array(CANOPY[hsh % 4]) * np.interp(v, [23.8, 27.4], [.8, 1.35])[..., None]); f.mix(can & ((v < 24.4) | (v > 26.9)), [172, 146, 90]); f.mul(gf & (x < 11.5) & (v >= 21) & (v < 23.8), .64)
        f.mix(gf & (v > 30.2), trim * np.where(v > 31.3, 1.12, .84)[..., None])
    else:
        f.mix(gf, np.array([70, 74, 70]) * tone); sc = np.array(CANOPY[(hsh // 3) % 4], float) + 8
        sg = gf & (v >= 24.4) & (v < 31); f.mix(sg, sc * np.interp(v, [24.4, 25, 31], [.7, .95, 1.25])[..., None]); f.mix(sg & (np.abs(np.abs(v - 27.7) - 2.6) < .18), [168, 150, 104]); f.mix(gf & (v >= 31), trim * .96)
        gly = sg & (np.abs(v - 27.7) < 1.35) & (e > 8) & (e < 32) & ((e % 2.2) < 1.5) & (lat(np.floor(e / 2.2), hsh) > .16); f.mix(gly, [206, 196, 164], .9); f.mul(gly & (lat(np.floor(e / .7), np.floor(v / .8)) > .66), .4)
        for q in (10, 20, 30):
            f.mix(sg, [255, 224, 164], .3 * np.exp(-(((e - q) / 3) ** 2 + ((v - 30) / 3) ** 2)))
        sw = gf & (v >= 3) & (v < 22.6) & (e > 2) & (e < 38); it = v < 4.4 + 6.5 * lat(np.floor(e / 1.7), hsh + 5)
        inn = np.array([196, 158, 104.]) * np.interp(v, [3, 9, 19, 22.6], [.34, .55, 1.0, .7])[..., None] * (.8 + .3 * lat(np.floor(e / 13), hsh))[..., None]
        inn = np.where((it & (v < 13))[..., None], np.array([92, 70, 56.]) * (.5 + .9 * lat(np.floor(e / 1.7), hsh + 9))[..., None], inn); dg = (e * .9 + v * .6) % 13; inn = inn + (((dg < 1.3) | ((dg > 1.9) & (dg < 2.3))))[..., None] * 26
        f.mix(sw, inn); f.mix(sw & ((np.abs(e - 9) < .3) | (np.abs(e - 31) < .3) | (e < 2.7) | (e > 37.3) | (v < 3.6)), [34, 40, 38])
        dd = gf & (e > 16) & (e < 24) & (v < 22.6); f.mix(dd, np.array([28, 32, 31])); f.mix(gf & (e > 17.4) & (e < 22.6) & (v > 4) & (v < 18), np.array([150, 124, 84]) * np.interp(v, [4, 18], [.5, .95])[..., None]); f.mix(gf & (np.abs(e - 22) < .25) & (v > 8) & (v < 11), [190, 176, 130])
        f.mul(gf & (v < 3), np.where(np.abs((e % 9) - 4.5) > 4, .6, .86)); f.mul(gf & (v > 20.6) & (v < 24.4), .62)
        if aw is not None:
            k = np.floor(u / 2.6) % 2; edge = 17.6 + .55 * np.abs(np.sin(u / 2.6 * np.pi)); b = gf & (v >= edge) & (v < 24.4) & (e > 1) & (e < 39)
            f.mix(b, np.where(k[..., None] > 0, np.asarray(aw, float) * .8, np.array([196, 190, 170.])) * np.interp(v, [17.6, 19, 19.1, 24.4], [.62, .7, .8, 1.16])[..., None]); f.mul(gf & (v < edge) & (v > 13) & (e > 1) & (e < 39), np.interp(v, [13, 17.6], [1, .55]))
    # cornisa con dentículos, y el hollín que deja debajo
    cor = (d < 6) & (d >= 0); f.mix(cor, trim * np.interp(d, [0, .8, .9, 2.4, 2.5, 4.4, 4.5, 6], [1.2, 1.16, .94, 1.0, .62, .7, .98, .9])[..., None]); f.mix(cor & (d > 2.5) & (d < 4.3) & ((u % 1.9) < 1.05), trim * 1.08); f.mul((d >= 6) & (d < 11), np.interp(d, [6, 11], [.56, 1]))
    c = f.c
    if kind == "billboard_led":
        c = led_frame(c, u, v, D[..., None])
    elif kind.startswith("billboard"):
        c = billboard(c, u, v, D[..., None], {"billboard_soda": 0, "billboard_rabbit": 1, "billboard_fashion": 2}.get(kind, hsh % 3), width)
    elif kind == "grand":
        c = grand_entrance(c, u, v, D[..., None], base, width)
    if corner_edge:
        c = np.where((u < .7)[..., None], c * 1.12 + 6, c)                                        # arista de la esquina
    return np.clip(c, 0, 255)


LED_U0, LED_U1, LED_V0, LED_V1 = 4, 60, 33, 55       # pantalla LED (en la cara del edificio; libre de la franja de arriba)


def led_frame(c, u, v, det):
    """Marco metálico, soportes y fondo apagado de la pantalla LED."""
    fr = (u >= LED_U0 - 2) & (u < LED_U1 + 2) & (v >= LED_V0 - 2) & (v < LED_V1 + 2)
    c = np.where(fr[..., None], c * (1 - det) + np.array([52, 54, 58]) * det, c)
    edge = fr & ((u < LED_U0 - 1.2) | (v >= LED_V1 + 1.2))
    c = np.where(edge[..., None], c * (1 - det) + np.array([120, 124, 128]) * det, c)
    inner = (u >= LED_U0) & (u < LED_U1) & (v >= LED_V0) & (v < LED_V1)
    c = np.where(inner[..., None], c * (1 - det) + np.array([16, 16, 18]) * det, c)
    brk = (v >= LED_V0 - 6) & (v < LED_V0 - 2) & ((np.abs(u - (LED_U0 + 8)) < 1) | (np.abs(u - (LED_U1 - 8)) < 1))
    return np.where(brk[..., None], c * (1 - det) + np.array([40, 42, 44]) * det, c)


def billboard(c, u, v, det, design, width):
    """Cartel publicitario gigante sobre los pisos altos (gráfica sin texto) con reflectores abajo."""
    W_ = width if width else 60.0
    u_ = u if width else u % 60
    u0, u1, v0, v1 = 3.0, W_ - 3.0, G_FLOOR + 3, G_FLOOR + 70
    pu, pv = (u_ - u0) / (u1 - u0), (v - v0) / 26.0                 # pv: 0..1 en la parte visible
    inside = (u_ >= u0) & (u_ < u1) & (v >= v0) & (v < v1)
    border = inside & ((u_ - u0 < 1.5) | (u1 - u_ < 1.5) | (v - v0 < 1.5))
    g_ = np.zeros(u.shape + (3,))
    if design == 0:                                                  # gaseosa: ola blanca y una lata
        g_[:] = (196, 30, 40)
        g_ = np.where((pv > .55)[..., None], [170, 22, 34], g_)
        wave = np.abs(pv - (.45 + .14 * np.sin(pu * 7))) < .09
        g_ = np.where(wave[..., None], [244, 240, 236], g_)
        can = (pu > .66) & (pu < .86) & (pv > .08) & (pv < .95)
        g_ = np.where(can[..., None], [214, 30, 44], g_)
        g_ = np.where((can & (pu > .69) & (pu < .72))[..., None], [250, 200, 200], g_)
        g_ = np.where((can & (pv > .38) & (pv < .5))[..., None], [240, 236, 232], g_)
        g_ = np.where(((pu > .66) & (pu < .86) & (pv >= .95) & (pv < 1.05))[..., None], [196, 198, 202], g_)
    elif design == 1:                                                # fondo del conejo blanco (ver rabbit_art)
        g_[:] = (12, 22, 20)
    else:                                                            # moda: perfil sobre fondo oscuro
        g_[:] = (34, 34, 46)
        g_ = np.where((np.abs(pu - pv * .5 - .45) < .05)[..., None], [214, 90, 140], g_)
        hx, hy = .3 * (u1 - u0), .5 * 26.0
        du, dv = (u_ - u0) - hx, (v - v0) - hy
        head = (du / 7) ** 2 + (dv / 8.5) ** 2 < 1
        g_ = np.where(head[..., None], [226, 196, 170], g_)
        hair = ((du + 1.5) / 8) ** 2 + ((dv - 2) / 8.5) ** 2 < 1
        g_ = np.where((hair & ~head)[..., None] | (hair & (du > 2))[..., None], [28, 22, 26], g_)
        g_ = np.where(((np.hypot(du - 22, dv) > 6.5) & (np.hypot(du - 22, dv) < 8))[..., None], [220, 186, 90], g_)
    g_ = np.where(border[..., None], [30, 32, 34], g_)
    c = np.where(inside[..., None], c * (1 - det) + g_ * det, c)
    # reflectores bajo el cartel
    lamp = (v >= v0 - 3) & (v < v0) & ((((u_ - u0) % 14) < 1.2) | ((((u_ - u0) % 14) < 3) & (v >= v0 - 1)))
    lamp = lamp & (u_ >= u0) & (u_ < u1)
    c = np.where(lamp[..., None], c * (1 - det) + np.array([40, 42, 44]) * det, c)
    return c


def grand_entrance(c, u, v, det, base, width):
    """Entrada monumental Beaux-Arts: columnas jónicas acanaladas, archivolta con clave, puerta de bronce hundida, montante
    en abanico, faroles y entablamento con dentículos."""
    W_ = width if width else 40.0; u_ = u if width else u % 40; uc = W_ / 2; DW = 9.0; du = u_ - uc; ad = np.abs(du)
    stone = np.array([218, 213, 199.]); f = Face(u, stone, 1.0)
    r_ = np.floor(v / 5.6); uo = u_ + (r_ % 2) * 5.5; q, w = v % 5.6, uo % 11                                              # sillares
    f.mul(True, .93 + .1 * lat(r_ + 7, np.floor(uo / 11))); f.mul(True, .91 + .15 * (vnoise(u_, v, 8, 12, 8) * .6 + vnoise(u_, v, 2, 3, 9) * .4))
    f.mul((q < .24) | (w < .22), .66); f.mul(((q > .24) & (q < .5)) | ((w > .22) & (w < .45)), 1.06); f.mul(v < 14, np.interp(v, [3, 14], [.86, 1]))
    offs = [uc + s * o for o in (DW + 7, DW + 19) for s in (-1, 1) if 3 <= uc + s * o <= W_ - 3]
    for cx in offs:                                                                                                       # sombra que arrojan las columnas
        k = u_ - cx; f.mul((v > 3.4) & (v < 50) & (k > 0) & (k < 7), np.interp(k, [0, 2.6, 4.6, 7], [.6, .6, .76, 1]))
    f.mul((v > 42) & (v < 50), np.interp(v, [42, 50], [1, .7]))
    # archivolta: molduras concéntricas, dovelas y clave
    ar = np.hypot(du, v - 30); rad = np.where(v >= 30, ar, ad); m = rad - DW; ring = (m >= 0) & (m < 3) & (v >= 3.4)
    f.mix(ring, stone * (np.interp(m, [0, .35, .4, 1.3, 1.4, 2.2, 2.3, 2.8, 3], [.62, 1.14, .84, 1.06, .78, 1.12, .92, 1.14, .8]) * np.where(du < 0, 1.03, np.interp(v, [30, 39], [.86, 1])))[..., None])
    ang = np.degrees(np.arctan2(v - 30, du)); f.mul(ring & (v >= 30) & (((ang + 7.5) % 15) < .9), .66); f.mul(ring & (v < 30) & (((v - 3.4) % 5.3) < .22), .66); f.mul((m >= 3) & (m < 4.2) & (v > 3.4) & (du > 0), np.interp(m, [3, 4.2], [.74, 1]))
    ky = (ad < 1.35 + .13 * (v - 38.4)) & (v > 38.2) & (v < 43.6); f.mix(ky, stone * np.interp(du, [-1.9, -1.2, .6, 1.9], [1.2, 1.12, 1.0, .72])[..., None]); f.mul(ky & (np.abs(ad - .6) < .12), .72); f.mul(ky & (v > 42.7), 1.12)
    # hueco: derrame de piedra, puerta de bronce, montante
    op = (rad < DW) & (v >= 3.4); f.mix(op, stone * np.where(du < 0, .46, .8)[..., None] * np.where((v > 30), .72, 1)[..., None]); IW = DW - 1.3; ins = (rad < IW) & (v >= 3.4)
    br = np.array([124, 90, 48.]) * (.74 + .4 * vnoise(u_, v, 1.6, 5, 11) + .12 * np.cos(ad * 1.2))[..., None]
    f.mix(ins, br)
    for x0, x1 in ((-IW + .9, -.75), (.75, IW - .9)):
        for y0, y1 in ((4.6, 9.4), (10.2, 17.4), (18.2, 24.6)):
            i_, dk, lt = bevel(du, v, x0, x1, y0, y1, .38); f.mul(i_, .74); f.mul(dk, .5); f.mul(lt, 1.75)
            i_, dk, lt = bevel(du, v, x0 + .9, x1 - .9, y0 + .9, y1 - .9, .26); f.mul(i_, 1.22); f.mul(dk, 1.4); f.mul(lt, .6)
            rs = np.hypot(du - (x0 + x1) / 2, v - (y0 + y1) / 2); f.mul(ins & (rs < 1.05), np.interp(rs, [0, .4, .5, .8, 1.05], [1.7, 1.4, .6, 1.5, .7]))
    f.mix(ins & (ad < .2), [26, 20, 14]); f.mul(ins & (v < 5.2), 1.2)
    for s in (-1, 1):                                                                                                     # tiradores
        k = du - s * 1.25; f.mul(ins & (np.abs(k - .35) < .3) & (v > 11.6) & (v < 17.6), .5); f.mix(ins & (np.abs(k) < .3) & (v > 12) & (v < 18), np.array([232, 202, 124]) * np.interp(k, [-.3, -.1, .3], [.8, 1.1, .6])[..., None])
    tr = ins & (v >= 25.4) & (v < 27.6); f.mix(tr, np.array([148, 110, 60]) * np.interp(v, [25.4, 25.7, 26.2, 27.2, 27.6], [.45, .8, 1.0, 1.3, .7])[..., None]); f.mul(tr & (np.abs(v - 26.4) < .4) & ((u_ % 1.1) < .5), .6)
    fan = ins & (v >= 27.6); a2 = np.degrees(np.arctan2(v - 27.6, du)); r2 = np.hypot(du, v - 27.6); pane = lat(np.floor(a2 / 20), np.floor(r2 / 5.4))
    f.mix(fan, np.array([232, 200, 134.]) * (np.interp(r2, [0, 3, 10], [1.1, 1.0, .6]) * (.84 + .24 * pane))[..., None]); f.mul(fan & (((du + v) % 6) < .9), 1.12)
    bars = fan & ((np.abs((a2 + 10) % 20 - 10) * np.pi / 180 * r2 < .17) & (r2 > 2.3) | (np.abs(r2 - 2.5) < .26) | (np.abs(r2 - 6.4) < .2) | (r2 < 1.1)); f.mix(bars, [70, 52, 32])
    f.mul(op & (v < 30), np.interp(du + DW, [0, 2.4, 4.2], [.62, .7, 1])); f.mul(op & (v >= 30), np.interp(DW - ar, [0, 1.6, 3], [.6, .74, 1])); f.mul(ins & (v < 25.4) & (v > 22.6), np.interp(v, [22.6, 25.4], [1, .6]))
    # faroles
    for s in (-1, 1):
        k = u_ - (uc + s * (DW + 3.1)); k = k if s < 0 else k; f.mix(v > 3.4, [255, 216, 150], .5 * np.exp(-((k / 3.6) ** 2 + ((v - 24.6) / 5.4) ** 2)) * ((m >= 0) | (v < 3.4)))
        f.mix((np.abs(k) < .3) & (v > 19.4) & (v < 21.8), [34, 34, 32]); f.mix((np.abs(k) < 1.35 - .1 * (27 - v)) & (v >= 21.8) & (v < 27), np.array([250, 222, 160]) * (1.08 - .34 * np.minimum(1, np.hypot(k / 1.4, (v - 24.2) / 3)))[..., None])
        cage = ((np.abs(np.abs(k) - (1.3 - .1 * (27 - v))) < .2) | (np.abs(k) < .11)) & (v >= 21.6) & (v < 27); f.mix(cage | ((np.abs(k) < 1.1) & (np.abs(v - 21.6) < .3)) | ((np.abs(k) < 1.9 - .9 * (v - 27)) & (v >= 27) & (v < 28.6)) | ((np.abs(k) < .22) & (v >= 28.4) & (v < 29.6)), [36, 36, 33])
    # columnas
    cyl = [-1, -.72, -.3, .2, .7, 1]
    for cx in offs:
        k = u_ - cx; R_ = 2.75 - .35 * np.clip((v - 14) / 32, 0, 1); n = np.clip(k / R_, -1, 1)
        sh = (np.abs(k) < R_) & (v >= 6.4) & (v < 45.6); fl_ = (np.arcsin(n) / np.pi * 11) % 1
        f.mix(sh, stone * (np.interp(n, cyl, [.74, 1.1, 1.12, .96, .68, .56]) * np.where((v > 7.2) & (v < 44.8), np.interp(fl_, [0, .12, .3, .75, .9, 1], [1.08, 1.0, .72, .92, 1.06, 1.08]), 1) * (.95 + .08 * vnoise(u_, v, 2, 9, 12)))[..., None])
        for y0, y1, r1 in ((3.4, 4.5, 3.8), (4.5, 5.6, 3.5), (5.6, 6.4, 3.05), (45.0, 45.6, 2.8)):                         # basa y collarino
            b = (np.abs(k) < r1) & (v >= y0) & (v < y1); f.mix(b, stone * (np.interp(k / r1, cyl, [.8, 1.1, 1.1, .98, .74, .62]) * np.interp((v - y0) / (y1 - y0), [0, .3, .8, 1], [.62, .92, 1.1, 1.14]))[..., None])
        cp = (np.abs(k) < 3.7) & (v >= 45.6) & (v < 50); f.mix(cp, stone * np.interp(k, [-3.7, -2.6, 1, 3.7], [1.08, 1.1, .98, .72])[..., None]); f.mul(cp & (np.abs(k) < 1.7) & (v < 48) & (np.abs((k + 5) % 1.1 - .55) > .36), .6)
        for s in (-1, 1):                                                                                                 # volutas
            x, y = k - s * 2.35, v - 47.3; r = np.hypot(x, y); vo = r < 1.75; f.mix(vo, stone * np.interp(x - y * .6, [-2, 0, 2], [1.14, 1.0, .72])[..., None]); f.mul(vo & (((r * 1.75 - s * np.arctan2(y, x) / (2 * np.pi)) % 1) < .3), .5)
        ab = (np.abs(k) < 3.9) & (v >= 49.1) & (v < 50); f.mix(ab, stone * np.interp(v, [49.1, 49.3, 49.9, 50], [.7, 1.0, 1.14, 1.14])[..., None])
    # entablamento
    en = v >= 50; f.mix(en, stone * (np.interp(v, [50, 50.9, 51, 51.8, 51.9, 52.3, 52.4, 55, 55.1, 56.6, 56.7, 57.2, 58.8, 59.5, 60], [.86, .92, .98, 1.02, 1.14, 1.16, .94, .9, .62, .56, .6, 1.06, 1.1, 1.2, 1.2]) * (.95 + .08 * vnoise(u_, v, 6, 3, 14)))[..., None])
    f.mix((v >= 55.2) & (v < 56.5) & ((u_ % 1.7) < 1.0), stone * np.interp(u_ % 1.7, [0, .3, 1], [1.12, 1.02, .84])[..., None])
    # escalinata
    st = v < 3.4; sv = v % 1.134; f.mix(st, stone * (np.interp(sv, [0, .1, .72, .76, 1.134], [.5, .72, .8, 1.14, 1.08]) * (.9 + .14 * vnoise(u_, v, 3, 1, 15)))[..., None]); f.mul(st & (((u_ + np.floor(v / 1.134) * 6) % 13) < .2), .7)
    a = (det if np.ndim(det) else np.full(u.shape + (1,), det)) * (v < 60)[..., None]
    return c * (1 - a) + f.c * a


# ============================================================ vehículos (dibujados a 4x y reducidos)
VS = 4                                                   # supermuestreo


def _shade(c, k):
    return tuple(int(max(0, min(255, v * k))) for v in c)


def _finish(big, w, h):
    """Reduce el dibujo supermuestreado a pixel art: color promediado, alfa binario."""
    sm = big.resize((w, h), Image.BOX)
    a = np.asarray(sm, dtype=float)
    out = a.copy()
    alpha = a[..., 3] > 110
    # (resize ya promedia RGBA con alfa premultiplicado: volver a dividir quemaba los bordes a blanco)
    out[..., 3] = alpha * 255
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA")


SPOKES, SPIN_N = 5, 6                                    # cuadros para girar un rayo (72°); después se repite
WHEEL_CSS = []                                           # aparte de css: no altera los desfasajes ligados a len(css)


def draw_rim(d, cx, cy, r, ang=0.0, kind="alloy"):
    """Llanta girada `ang` radianes: alloy (aleación), steel (chapa con taza) o bus. Todas repiten cada quinto de vuelta."""
    disc = lambda k, c, x=0, y=0: d.ellipse([cx + x * r - r * k, cy + y * r - r * k, cx + x * r + r * k, cy + y * r + r * k], fill=c)
    if kind == "alloy":
        disc(.98, (152, 158, 156)); disc(.86, (28, 30, 32))
    else:
        disc(.98, (112, 118, 118)); disc(.9, (66, 70, 72) if kind == "steel" else (140, 146, 143))
    for i_ in range(SPOKES):
        a_ = i_ * 2 * np.pi / SPOKES - np.pi / 2 + ang; q = np.array([np.cos(a_), np.sin(a_)])
        if kind == "alloy":
            c = (170, 176, 173) if q[1] < .3 else (122, 128, 128)
            for w_ in (-.16, .16):                       # rayos dobles
                e = np.array([-q[1], q[0]]) * w_
                limb(d, (cx + e[0] * r * .7, cy + e[1] * r * .7), (cx + (q[0] * .88 + e[0]) * r, cy + (q[1] * .88 + e[1]) * r), r * .2, r * .15, c)
        else:
            disc(.17 if kind == "steel" else .14, (12, 13, 14), q[0] * .68, q[1] * .68)
    if kind == "alloy":
        disc(.25, (94, 99, 100)); disc(.14, (186, 191, 186))
    else:                                                # el brillo de la taza no gira
        disc(.46, (100, 106, 107)); disc(.4, (160, 166, 164)); disc(.24, (222, 226, 220), -.04, -.08); disc(.18, (112, 118, 119), .05, .08)


def spinning_wheels(im, speed, x, y):
    """Llantas animadas para superponer a un vehículo ubicado en (x, y); sus ruedas vienen en im.info.
    speed: px/s respecto del asfalto (con signo): define el sentido y la vuelta, para que la rueda no patine."""
    r, kind = im.info["rr"], im.info["rim"]
    dur = (2 * np.pi / SPOKES) * (r / .7) / abs(speed)   # tiempo en avanzar un rayo
    K, n = 8, int(np.ceil(r * HR)) + 1
    out = ""
    for i in range(SPIN_N):
        big = Image.new("RGBA", (2 * n * K, 2 * n * K), (0, 0, 0, 0))
        draw_rim(ImageDraw.Draw(big), n * K, n * K, r * HR * K, np.sign(speed) * i / SPIN_N * 2 * np.pi / SPOKES, kind)
        fr = _finish(big, 2 * n, 2 * n); fr.info = dict(res=HR)
        cells = "".join(image(fr, x + (round(wx * HR) - n) / HR, y + (round(wy * HR) - n) / HR) for wx, wy in im.info["wheels"])
        out += f'<g opacity="{1 if i == 0 else 0}" style="animation:sp{i} {dur:.4f}s infinite steps(1)">{cells}</g>'
    return out


for i_ in range(SPIN_N):
    a0_, a1_ = i_ / SPIN_N * 100, (i_ + 1) / SPIN_N * 100
    WHEEL_CSS.append(f"@keyframes sp{i_}{{0%,100%{{opacity:0}}{a0_:.2f}%,{a1_ - .01:.2f}%{{opacity:1}}{min(a1_, 99.995):.3f}%{{opacity:0}}}}"
                     if i_ else f"@keyframes sp0{{0%,{a1_ - .01:.2f}%{{opacity:1}}{a1_:.2f}%,100%{{opacity:0}}}}")


VEH_COLS = [(150, 36, 40), (52, 72, 110), (196, 194, 184), (36, 40, 44), (80, 98, 72), (120, 120, 124), (96, 60, 44)]


# fachadas y vereda de enfrente: un tramo de TW que se repite y se desplaza, dibujado a BS x
BS = HR
AVE_TOP = 74                                                          # base de los edificios (vereda de enfrente)


near = np.zeros(((AVE_TOP + 4) * BS, TW * BS, 4))


def sl(a, b):
    """Tramo lógico [a, b) como slice de píxeles dibujados."""
    return slice(int(round(a * BS)), int(round(b * BS)))


def centers(a, b):
    """Centros (en coordenadas lógicas) de los píxeles dibujados del tramo [a, b)."""
    return a + (np.arange(int(round((b - a) * BS))) + .5) / BS


class SDraw:
    """ImageDraw sobre un lienzo a BS x con las coordenadas de píxel lógico de antes:
    rect/ellipse con extremos inclusivos (como PIL a 1x) y líneas de un píxel lógico de grueso."""

    def __init__(self, im):
        self.d = ImageDraw.Draw(im)

    def rect(self, xy, fill):
        x0, y0, x1, y1 = xy
        self.d.rectangle([x0 * BS, y0 * BS, (x1 + 1) * BS - 1, (y1 + 1) * BS - 1], fill=fill)

    def ellipse(self, xy, fill):
        x0, y0, x1, y1 = xy
        self.d.ellipse([x0 * BS, y0 * BS, (x1 + 1) * BS - 1, (y1 + 1) * BS - 1], fill=fill)

    def hline(self, x0, x1, y, fill):
        self.rect([x0, y, x1, y], fill)

    def point(self, xy, fill):
        self.rect([xy[0], xy[1], xy[0], xy[1]], fill)


JOINT = max(1, BS * 2 // 3)                                            # grosor de las juntas entre edificios
x = 0
# piedra caliza clara, como los monumentos de Washington DC
KIND_OVERRIDE = {0: "grand", 1: "billboard_led", 5: "grand", 7: "billboard_rabbit"}   # índices de edificios de frente
FRONT_PAL = [(206, 204, 196), (196, 196, 190), (216, 213, 204), (188, 190, 184), (224, 221, 212), (200, 198, 188)]
AWN = [(52, 104, 74), (128, 120, 92), (70, 80, 76), (120, 60, 56)]
blds = []                                                             # (x, ancho, techo, color, toldo, tipo)
fi = 0


def front_building(x, bw, c, top, kind, aw, fi):
    xe = min(TW, x + bw)
    n_ = 2                                                # supermuestreo
    yy_, xx_ = np.meshgrid((np.arange(AVE_TOP * BS * n_) + .5) / (BS * n_), x + (np.arange((xe - x) * BS * n_) + .5) / (BS * n_), indexing="ij")
    u_f = xx_ - x if kind == "grand" or kind.startswith("billboard") else xx_ - x - (bw % 40) / 2
    face = facade(u_f, AVE_TOP - yy_, AVE_TOP - top, c, aw, 1.0, ("f", fi), kind, width=bw)
    near[sl(0, AVE_TOP), sl(x, xe), :3] = face.reshape(AVE_TOP * BS, n_, (xe - x) * BS, n_, 3).mean((1, 3))
    near[sl(0, AVE_TOP), sl(x, xe), 3] = 255
    x0_ = int(round(x * BS)); x1_ = int(round(xe * BS))
    near[sl(0, AVE_TOP), x0_:x0_ + JOINT, :3] = np.clip(c + 14, 0, 255)            # juntas entre edificios
    near[sl(0, AVE_TOP), x1_ - JOINT:x1_, :3] = c * .78


while x < W:
    bw = random.randint(46, 78)
    bw = min(bw, W - x) if W - x < 40 else bw
    c = np.array(random.choice(FRONT_PAL), float)
    top = -random.randint(30, 110)                                    # muy altos: el techo queda fuera de cuadro
    kind = "lobby" if random.random() < .45 else "shop"
    aw = np.array(random.choice(AWN), float) if kind == "shop" and random.random() < .7 else None
    kind = KIND_OVERRIDE.get(fi, kind)
    front_building(x, bw, c, top, kind, aw, fi)
    blds.append((x, bw, top, c.copy(), aw, kind))
    fi += 1
    x += bw
# segunda mitad del tramo (cuadra larga), con su propio generador para no alterar el resto
_main_random = random
random = random.Random(4242)
while x < TW:
    aw = None
    bw = random.randint(46, 78)
    bw = min(bw, TW - x) if TW - x < 40 else bw
    c = np.array(random.choice(FRONT_PAL), float)
    top = -random.randint(30, 110)
    kind = "lobby" if random.random() < .45 else "shop"
    aw = np.array(random.choice(AWN), float) if kind == "shop" and random.random() < .7 else None
    kind = KIND_OVERRIDE.get(fi, kind)
    front_building(x, bw, c, top, kind, aw, fi)
    blds.append((x, bw, top, c.copy(), aw, kind))
    fi += 1
    x += bw
random = _main_random
def _smooth(pts, n=10):
    """Contorno curvo (Catmull-Rom cerrado) que pasa por los puntos."""
    p = np.array(pts, float); out = []
    for i in range(len(p)):
        a, b, c, e = p[i - 1], p[i], p[(i + 1) % len(p)], p[(i + 2) % len(p)]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(tuple(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t * t + (3 * b - a - 3 * c + e) * t ** 3)))
    return out


# ------------------------------------------------------------ tipografía de carteles (5x7)
SIGN = {
    "A": "01110100011000111111100011000110001", "B": "11110100011000111110100011000111110", "C": "01111100001000010000100001000001111",
    "D": "11110100011000110001100011000111110", "E": "11111100001000011110100001000011111", "F": "11111100001000011110100001000010000",
    "H": "10001100011000111111100011000110001", "K": "10001100101010011000101001001010001",
    "L": "10000100001000010000100001000011111", "M": "10001110111010110101100011000110001", "N": "10001110011100110101100111001110001",
    "O": "01110100011000110001100011000101110", "P": "11110100011000111110100001000010000", "R": "11110100011000111110101001001010001",
    "S": "01111100001000001110000010000111110", "T": "11111001000010000100001000010000100", "U": "10001100011000110001100011000101110",
    "V": "10001100011000110001100010101000100", "W": "10001100011000110101101011101110001", "Y": "10001100010101000100001000010000100",
}


def sign_px(text):
    """Píxeles encendidos y ancho total; el espacio y el punto son angostos."""
    px_, x = [], 0
    for ch in text:
        if ch == " ":
            x += 2
        elif ch == "I":
            px_ += [(x + i % 3, i // 3) for i, b in enumerate("111010010010010010111") if b == "1"]; x += 4
        elif ch == ".":
            px_.append((x, 6)); x += 2
        else:
            px_ += [(x + i % 5, i // 5) for i, b in enumerate(SIGN[ch]) if b == "1"]; x += 6
    return px_, x - 1


def rabbit_art(w, h):
    """Cartel del conejo blanco: silueta iluminada sobre negro verdoso, con código apenas visible."""
    K = 4
    im = Image.new("RGB", (w * K, h * K), (12, 22, 20)); d = ImageDraw.Draw(im); r = random.Random(12)
    yy_, xx_ = np.mgrid[0:h * K, 0:w * K]
    u = h * K / 26.0                                     # píxeles por unidad: la parte visible mide ~26 de alto
    g = np.clip(1 - np.hypot((xx_ - 59 * u) / (22 * u), (yy_ - 16 * u) / (15 * u)), 0, 1)[..., None] ** 1.3
    im = Image.fromarray((np.array([12, 24, 21]) * (1 - g) + np.array([78, 122, 98]) * g).astype(np.uint8), "RGB"); d = ImageDraw.Draw(im)
    for x in np.arange(1, w * K / u, 1.6):
        top = r.uniform(-8, 18); n_ = r.randint(5, 13)
        for j in range(n_):
            k_ = j / n_; c = (int(18 + 14 * k_), int(38 + 46 * k_), int(30 + 26 * k_))
            y = top + j * 1.25
            d.rectangle([x * u, y * u, (x + .7) * u, (y + .28) * u], fill=c); d.rectangle([(x + r.choice([0, .45])) * u, y * u, (x + .7) * u * 1.0, (y + .85) * u], fill=c) if r.random() < .5 else None
    # la composición va a la derecha y hacia abajo: es lo que dejan ver el encuadre y el árbol de la vereda
    ox, oy, u = 51 * u, 24.4 * u * (1 - .72), u * .72
    P = lambda pts: [(ox + x * u, oy + y * u) for x, y in pts]
    E = lambda x, y, a, b, c: d.ellipse([ox + (x - a) * u, oy + (y - b) * u, ox + (x + a) * u, oy + (y + b) * u], fill=c)
    W1, W2, W3 = (236, 240, 230), (196, 208, 196), (140, 160, 148)
    # conejo sentado, de perfil a la derecha
    E(5.6, 20.6, 1.9, 1.8, W1); E(10.2, 18.6, 5.6, 5.6, W2); E(9.8, 18.0, 5.2, 5.1, W1); E(15, 17.2, 3.6, 5.2, W1)
    E(9.2, 20.8, 4.2, 3.2, W2); E(9.0, 20.3, 3.9, 2.9, W1); d.arc([ox + 5.2 * u, oy + 16.6 * u, ox + 13.4 * u, oy + 24.4 * u], 200, 330, fill=W3, width=int(.3 * u))
    E(11.6, 23.6, 3.4, .95, W1); E(17.2, 23.6, 2.3, .85, W1); d.polygon(P([(15, 18), (18, 18), (17.8, 23.6), (15.6, 23.6)]), fill=W1); d.line(P([(15.4, 18.6), (15.8, 23.2)]), fill=W3, width=int(.28 * u))
    d.polygon(_smooth(P([(15.4, 9.6), (11.6, 5.2), (10.4, 1.4), (12.6, 1.6), (15.6, 5), (17.2, 8.8)])), fill=W2)
    d.polygon(_smooth(P([(16.6, 9), (14.8, 4.4), (15.0, .8), (17.0, 1.6), (18.6, 5.4), (18.8, 9)])), fill=W1)
    d.polygon(_smooth(P([(17.2, 8), (15.9, 4.6), (16, 2.4), (17.1, 3.6), (17.9, 6), (18, 8)])), fill=(196, 150, 146))
    E(18.2, 11.4, 3.5, 3.1, W1); E(20.8, 12.4, 1.7, 1.6, W1); E(17.4, 13.4, 2.6, 1.8, W2); E(18, 12.6, 2.8, 2, W1)
    E(19, 10.7, .55, .62, (150, 34, 40)); E(18.85, 10.5, .17, .17, (255, 240, 236)); E(22.2, 11.9, .4, .32, (196, 120, 118))
    for q in (-.5, .1, .7):
        d.line(P([(21.4, 12.9 + q * .3), (24.6, 12.7 + q * 1.5)]), fill=W2, width=max(1, int(.12 * u)))
    out = im.resize((w, h), Image.BOX); d = ImageDraw.Draw(out)
    uf = h / 26.0
    def tx(s_, x, y, k, c):
        for px_, py_ in sign_px(s_)[0]:
            for o_, cc in ((2, (6, 14, 12)), (0, c)):
                d.rectangle([x + px_ * k + o_, y + py_ * k + o_, x + px_ * k + k - 1 + o_, y + py_ * k + k - 1 + o_], fill=cc)
    X = int(26 * uf)
    tx("FOLLOW", X, int(7.6 * uf), 4, (150, 196, 164)); tx("THE WHITE", X, int(13.2 * uf), 4, (240, 244, 234)); tx("RABBIT", X, int(18.8 * uf), 4, (240, 244, 234))
    return np.asarray(out, float)


def carve(text, xc, v):
    """Inscripción tallada en el friso: hueco en sombra con el borde de abajo iluminado."""
    pts, w_ = sign_px(text); x0, y0 = int(xc * BS - w_), int((AVE_TOP - v) * BS) - 14
    for off, k in ((1, 1.16), (0, .5)):
        for a, b in pts:
            near[y0 + b * 2 + off:y0 + b * 2 + 2 + off, x0 + a * 2 + off:x0 + a * 2 + 2 + off, :3] *= k


carve("LIBERA MENTEM", blds[0][0] + blds[0][1] / 2, 52.5)
carve("TEMET NOSCE", blds[5][0] + blds[5][1] / 2, 52.5)


_rb = blds[7]                                            # el cartel del conejo, dentro del marco de billboard()
_ra = rabbit_art(int(round((_rb[1] - 9) * BS)), 26 * BS)
near[sl(AVE_TOP - G_FLOOR - 4.6 - 26, AVE_TOP - G_FLOOR - 4.6), int(round((_rb[0] + 4.5) * BS)):int(round((_rb[0] + 4.5) * BS)) + _ra.shape[1], :3] = _ra

def vehicle_end(width, body, rear=False, res=S, sign=False):
    """Auto visto de frente (faros) o de atrás (luces rojas), con capó o baúl en escorzo. sign: cartel de taxi. Alto/ancho reales."""
    K = max(4, int(round(96 / max(1, width * res))) + 3)
    Wp, Hp = int(width * res) * K, int(width * .82 * res) * K
    top = int(Hp * .13) // K * K if sign else 0            # aire para el cartel
    im = Image.new("RGBA", (Wp, Hp + top), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    P = lambda pts: [(x * Wp, y * Hp + top) for x, y in pts]
    poly = lambda pts, c: d.polygon(P(pts), fill=c)
    box = lambda x0, y0, x1, y1, c: d.rectangle(P([(x0, y0)])[0] + P([(x1, y1)])[0], fill=c)
    ln = lambda pts, c, w=.012: d.line(P(pts), fill=c, width=max(1, int(w * Wp)), joint="curve")
    sm = lambda pts: _smooth(pts, 5)
    c = lambda k, a=0: tuple(int(max(0, min(255, v * k + a))) for v in body[:3])
    box(.08, .84, .92, .95, (8, 9, 10))
    for x in (.05, .78):                                             # cubiertas
        box(x, .76, x + .17, .995, (16, 17, 18)); box(x + .03, .78, x + .06, .99, (34, 36, 37))
    poly(sm([(.2, .03), (.5, .0), (.8, .03), (.9, .3), (.96, .44), (.04, .44), (.1, .3)]), c(.8)); poly([(.23, .035), (.5, .012), (.77, .035), (.76, .06), (.24, .06)], c(1.4, 50))
    g0, g1 = (.23, .09), (.12, .385)
    for i in range(8):                                               # luneta o parabrisas, en bandas de cielo a penumbra
        a_, b_ = i / 8, (i + 1) / 8; X = lambda t: g0[0] + (g1[0] - g0[0]) * t; Y = lambda t: g0[1] + (g1[1] - g0[1]) * t; q = 1 - a_
        poly([(X(a_), Y(a_)), (1 - X(a_), Y(a_)), (1 - X(b_), Y(b_)), (X(b_), Y(b_))], (int(22 + 92 * q ** 1.7), int(28 + 106 * q ** 1.7), int(31 + 108 * q ** 1.7)))
    for x in (.3, .57):                                              # butacas y ocupante
        poly([(x, .385), (x + .02, .25), (x + .11, .25), (x + .13, .385)], (14, 17, 19))
    hx = .635 if not rear else .36
    d.ellipse(P([(hx - .045, .17)])[0] + P([(hx + .045, .29)])[0], fill=(15, 18, 20))
    ln([(.3, .1), (.22, .37)], (150, 170, 170), .02); ln([(.36, .1), (.3, .37)], (112, 130, 131), .01)
    poly(sm([(.03, .43), (.14, .395), (.86, .395), (.97, .43), (1.0, .56), (.99, .8), (.95, .88), (.05, .88), (.01, .8), (.0, .56)]), c(.92))
    poly([(.13, .4), (.87, .4), (.93, .47), (.07, .47)], c(1.35, 34)); poly([(.07, .47), (.93, .47), (.95, .5), (.05, .5)], c(1.1, 8)); ln([(.32, .405), (.27, .48)], c(.7), .008); ln([(.68, .405), (.73, .48)], c(.7), .008)
    for x in (-.0, .93):
        box(x, .33, x + .07, .4, c(.6)); ln([(x, .335), (x + .07, .335)], c(1.4, 40), .01)
    if not rear:
        for a_, b_ in ((.045, .27), (.73, .955)):
            box(a_, .515, b_, .63, (20, 22, 23)); box(a_ + .012, .53, b_ - .012, .615, (214, 218, 206)); box(a_ + .03, .54, b_ - .05, .57, (252, 252, 240))
        box(.04, .53, .07, .615, (190, 116, 44)); box(.93, .53, .96, .615, (190, 116, 44))
        box(.29, .515, .71, .635, (16, 18, 19)); ln([(.29, .515), (.71, .515)], (170, 176, 174), .012)
        for x in np.arange(.325, .7, .05):
            ln([(x, .53), (x, .63)], (92, 98, 98), .008)
    else:
        for a_, b_ in ((.035, .27), (.73, .965)):
            box(a_, .51, b_, .635, (34, 12, 14)); box(a_ + .012, .522, b_ - .012, .575, (196, 34, 38)); box(a_ + .03, .53, b_ - .06, .545, (250, 130, 116)); box(a_ + .012, .585, b_ - .012, .605, (204, 198, 186)); box(a_ + .012, .612, b_ - .012, .628, (156, 26, 30))
        box(.29, .52, .71, .64, c(.78)); ln([(.29, .52), (.71, .52)], c(1.3, 30), .012); d.ellipse(P([(.475, .535)])[0] + P([(.525, .59)])[0], fill=(176, 182, 178))
    box(.02, .69, .98, .82, (34, 37, 38)); ln([(.02, .7), (.98, .7)], (138, 145, 143), .016); ln([(.03, .765), (.97, .765)], (14, 15, 16), .02)
    box(.37, .68, .63, .775, (208, 206, 188)); ln([(.42, .727), (.58, .727)], (50, 60, 84), .028)
    if rear:
        box(.16, .86, .24, .9, (92, 96, 96))
    if sign:
        box(.34, -.02, .66, .025, (34, 34, 32)); poly([(.36, .0), (.38, -.115), (.62, -.115), (.64, .0)], (52, 50, 44)); poly([(.375, -.01), (.392, -.1), (.608, -.1), (.625, -.01)], (232, 220, 172))
    return _finish(im, Wp // K, (Hp + top) // K)


# ============================================================ locales a la calle
# Cada local es un volumen: pilastras, zócalo, vidriera hundida con interior en perspectiva, entrada
# retirada, toldo con caída y cartel. Se dibujan supersampleados y se pegan sobre la planta baja.
SK = 2                                                   # supermuestreo sobre BS
SHOP_H = 32.0                                            # alto de la planta baja (unidades)


class Shop:
    """Lienzo de un local: x desde su borde izquierdo, v = altura sobre la vereda."""

    def __init__(self, w, seed):
        self.w, self.k, self.r = w, BS * SK, random.Random(seed)
        self.im = Image.new("RGBA", (int(round(w * BS)) * SK, int(SHOP_H * BS) * SK), (0, 0, 0, 255))
        self.texts = []

    def pt(self, x, v):
        return (x * self.k, (SHOP_H - v) * self.k)

    def draw(self, fn, clip=None):
        """fn(d) sobre una capa con alfa; clip: (x0, v0, x1, v1)."""
        lay = Image.new("RGBA", self.im.size, (0, 0, 0, 0)); fn(ImageDraw.Draw(lay))
        if clip:
            x0, v0, x1, v1 = clip
            m = Image.new("L", self.im.size, 0)
            ImageDraw.Draw(m).rectangle(self.pt(x0, v1) + self.pt(x1, v0), fill=255)
            lay.putalpha(Image.fromarray(np.minimum(np.asarray(lay.getchannel("A")), np.asarray(m))))
        self.im.alpha_composite(lay)

    def box(self, x0, v0, x1, v1, c):
        self.draw(lambda d: d.rectangle(self.pt(x0, v1) + self.pt(x1, v0), fill=c))

    def poly(self, pts, c, clip=None):
        self.draw(lambda d: d.polygon([self.pt(*p) for p in pts], fill=c), clip)

    def line(self, pts, c, w=.3):
        self.draw(lambda d: d.line([self.pt(*p) for p in pts], fill=c, width=max(1, int(w * self.k))))

    def oval(self, x, v, rx, rv, c):
        self.draw(lambda d: d.ellipse(self.pt(x - rx, v + rv) + self.pt(x + rx, v - rv), fill=c))

    def grad(self, x0, v0, x1, v1, c0, c1, horiz=False):
        """Degradé de c0 (arriba o izquierda) a c1; con alfa opcional."""
        (a, b), (c, e) = self.pt(x0, v1), self.pt(x1, v0)
        a, b, c, e = (int(round(q)) for q in (a, b, c, e))
        n = max(1, (c - a) if horiz else (e - b))
        c0, c1 = (tuple(q) + (255,) * (4 - len(q)) for q in (c0, c1))
        t = np.linspace(0, 1, n)[:, None]
        g = (np.array(c0) * (1 - t) + np.array(c1) * t)
        g = np.broadcast_to(g[None] if horiz else g[:, None], (max(1, e - b), max(1, c - a), 4)).astype(np.uint8)
        self.im.alpha_composite(Image.fromarray(g.copy(), "RGBA"), (max(0, a), max(0, b)))

    def glow(self, x, v, r, c, a=120):
        """Halo de luz radial."""
        n = int(r * self.k)
        yy_, xx_ = np.mgrid[-n:n, -n:n] / max(1, n)
        al = np.clip(1 - np.hypot(xx_, yy_), 0, 1) ** 1.8 * a
        g = np.dstack([np.full(al.shape, q) for q in c] + [al]).astype(np.uint8)
        px_, py_ = self.pt(x, v)
        lay = Image.new("RGBA", self.im.size, (0, 0, 0, 0)); lay.paste(Image.fromarray(g, "RGBA"), (int(px_) - n, int(py_) - n))
        self.im.alpha_composite(lay)

    def text(self, s, xc, v, c, scale=3, shadow=None):
        """Texto nítido, en píxeles finales. v: borde inferior."""
        self.texts.append((s, xc, v, c, scale, shadow))

    def person(self, x, v, h, c):
        self.oval(x, v + h * .9, h * .085, h * .1, c)
        self.poly([(x - h * .05, v + h * .82), (x - h * .17, v + h * .74), (x - h * .15, v), (x + h * .15, v), (x + h * .17, v + h * .74), (x + h * .05, v + h * .82)], c)

    def render(self):
        out = self.im.resize((self.im.width // SK, self.im.height // SK), Image.BOX).convert("RGB"); d = ImageDraw.Draw(out)
        for s, xc, v, c, k1, sh in self.texts:            # k1 = 1: letra chica de 3x5; 2: cartel de 5x7
            k = k1 * BS // S
            pts, tw_, th_ = (list(mini_px(s, 0, 0)), len(s) * 4 - 1, 5) if k1 == 1 else (*sign_px(s), 7)
            x0 = int(round(xc * BS - tw_ * k / 2)); y0 = int(round((SHOP_H - v) * BS)) - th_ * k
            for off, col in ((BS // S, sh), (0, c)):
                if col:
                    for x, y in pts:
                        d.rectangle([x0 + x * k + off, y0 + y * k + off, x0 + x * k + k - 1 + off, y0 + y * k + k - 1 + off], fill=col)
        return np.asarray(out, float)


def sh_(c, k):
    return tuple(int(min(255, max(0, v * k))) for v in c[:3])


def room(s, x0, x1, wall, floor, v0=3.2, v1=20.0, light=(255, 226, 170), lamps=3):
    """Interior en perspectiva detrás del vidrio. Devuelve los límites de la pared del fondo."""
    dx = min(5.5, (x1 - x0) * .16)
    a, b, f, t = x0 + dx, x1 - dx, v0 + 3.6, v1 - 2.6
    s.box(x0, v0, x1, v1, sh_(wall, .5))
    s.poly([(x0, v1), (x1, v1), (b, t), (a, t)], sh_(wall, .42))                    # cielorraso
    s.poly([(x0, v0), (x1, v0), (b, f), (a, f)], sh_(floor, .8))                   # piso
    for q in np.linspace(0, 1, 7):
        s.line([(x0 + (x1 - x0) * q, v0), (a + (b - a) * q, f)], sh_(floor, .58), .14)
    s.poly([(x0, v0), (a, f), (a, t), (x0, v1)], sh_(wall, .62)); s.poly([(x1, v0), (b, f), (b, t), (x1, v1)], sh_(wall, .48))
    s.grad(a, f, b, t, sh_(wall, 1.08), sh_(wall, .74))
    for i in range(lamps):
        x = a + (b - a) * (i + .5) / lamps
        s.glow(x, t - 1.4, 6.5, light, 150)
        s.line([(x, v1), (x, t - .6)], (30, 28, 26), .16)
        s.poly([(x - .9, t - 1.5), (x + .9, t - 1.5), (x + .4, t - .6), (x - .4, t - .6)], (48, 44, 40)); s.oval(x, t - 1.6, .7, .3, light)
    return a, b, f, t


def glass(s, x0, x1, v0=3.2, v1=20.0, frame=(40, 46, 44), mull=()):
    """Vidrio: reflejos de la calle en diagonal, sombra del dintel y marco con canto iluminado."""
    clip = (x0, v0, x1, v1)
    for q, w_, a_ in ((.12, 3.2, 26), (.2, .9, 40), (.62, 4.6, 20), (.76, 1.0, 34)):
        x = x0 + (x1 - x0) * q
        s.poly([(x, v0), (x + w_, v0), (x + w_ + 8, v1), (x + 8, v1)], (214, 232, 228, a_), clip)
    s.grad(x0, v0, x1, v0 + 5, (150, 170, 164, 0), (150, 170, 164, 52))            # la vereda reflejada abajo
    s.grad(x0, v1 - 4.2, x1, v1, (8, 12, 14, 190), (8, 12, 14, 0))                 # sombra que arroja el frente
    s.grad(x0, v0, x0 + 1.6, v1, (8, 12, 14, 130), (8, 12, 14, 0), horiz=True)
    for x in (x0, x1) + tuple(mull):
        s.box(x - .38, v0, x + .38, v1, frame); s.box(x - .38, v0, x - .16, v1, sh_(frame, 1.9))
    s.box(x0 - .38, v0 - .5, x1 + .38, v0 + .2, sh_(frame, 1.5)); s.box(x0 - .38, v1 - .3, x1 + .38, v1 + .4, frame)


def door(s, x0, x1, frame, inside, v1=19.0, sign=None):
    """Entrada retirada: jambas en ángulo, umbral y hoja vidriada con manija."""
    s.box(x0, 0, x1, 20.4, (14, 17, 18))
    s.poly([(x0, 0), (x0 + 1.7, 1.3), (x0 + 1.7, v1), (x0, 20.4)], sh_(frame, 1.25)); s.poly([(x1, 0), (x1 - 1.7, 1.3), (x1 - 1.7, v1), (x1, 20.4)], sh_(frame, .6))
    s.poly([(x0, 0), (x1, 0), (x1 - 1.7, 1.3), (x0 + 1.7, 1.3)], (104, 106, 100))
    a, b = x0 + 1.7, x1 - 1.7
    s.box(a, 1.3, b, v1, frame); s.grad(a + .8, 4.4, b - .8, v1 - .9, sh_(inside, .9), sh_(inside, .5))
    s.poly([(a + 1.2, 4.4), (a + 2.2, 4.4), (b - .9, v1 - .9), (b - 1.9, v1 - .9)], (220, 232, 226, 46))
    s.box(a + .8, 1.9, b - .8, 3.8, sh_(frame, 1.35)); s.box(b - 1.3, 8.6, b - .9, 11.4, (206, 178, 104))
    s.grad(x0, 15, x1, 20.4, (6, 9, 10, 170), (6, 9, 10, 0))
    if sign:
        s.box((a + b) / 2 - 2.2, 11.6, (a + b) / 2 + 2.2, 13.8, (226, 222, 206)); s.text(sign, (a + b) / 2, 11.9, (134, 38, 36), 1)


def front(s, frame, sign_bg, trim):
    """Pilastras, zócalo, dintel, faja del cartel y cornisa volada."""
    w = s.w
    s.box(0, 23.6, w, 31, sign_bg); s.grad(0, 23.6, w, 31, (255, 255, 255, 22), (0, 0, 0, 60))
    s.box(.8, 24.2, w - .8, 24.5, sh_(trim, .9)); s.box(.8, 30.2, w - .8, 30.5, sh_(trim, 1.1))
    s.box(0, 31, w, 32, sh_(trim, 1.2)); s.box(0, 30.7, w, 31, (18, 20, 20))
    s.box(0, 20.4, w, 23.6, sh_(frame, .8))
    s.grad(0, 21.6, w, 23.6, (0, 0, 0, 150), (0, 0, 0, 0))
    for x in (0, w - 2.4):
        s.box(x, 0, x + 2.4, 23.8, frame); s.box(x, 0, x + .45, 23.8, sh_(frame, 1.7)); s.box(x + 1.9, 0, x + 2.4, 23.8, sh_(frame, .5))
        s.box(x + .9, 4, x + 1.5, 20, sh_(frame, .72))
        s.box(x - .2, 0, x + 2.6, 2.6, sh_(frame, 1.2)); s.box(x - .2, 22.6, x + 2.6, 23.8, sh_(trim, 1.05))


def riser(s, x0, x1, c):
    """Zócalo de paneles bajo la vidriera."""
    s.box(x0, 0, x1, 3, c); s.box(x0, 2.6, x1, 3, sh_(c, 1.5)); s.box(x0, 0, x1, .5, sh_(c, .5))
    n = max(1, int((x1 - x0) / 6))
    for i in range(n):
        a = x0 + (x1 - x0) * i / n + .7; b = x0 + (x1 - x0) * (i + 1) / n - .7
        s.box(a, .8, b, 2.2, sh_(c, .7)); s.box(a, .8, b, 1.0, sh_(c, 1.35))


def awning(s, x0, x1, c1, c2, v_top=23.4, v_low=18.6):
    """Toldo de lona: caída inclinada con franjas, faldón ondulado y sombra sobre la vidriera."""
    s.grad(x0, v_low - 4.6, x1, v_low - .6, (4, 7, 8, 185), (4, 7, 8, 0))
    n = max(4, int((x1 - x0) / 3.2)); dx = (x1 - x0) / n
    inset = 1.3
    for i in range(n):
        c = c1 if i % 2 else c2
        f = lambda q: x0 + inset + (x1 - x0 - 2 * inset) * q / n
        for k_ in range(6):                                                      # la lona se oscurece hacia afuera
            q0, q1 = k_ / 6, (k_ + 1) / 6
            L_ = lambda q, j: f(j) * (1 - q) + (x0 + dx * j) * q
            va, vb = v_top - (v_top - v_low) * q0, v_top - (v_top - v_low) * q1
            s.poly([(L_(q0, i), va), (L_(q0, i + 1), va), (L_(q1, i + 1), vb), (L_(q1, i), vb)], sh_(c, 1.2 - .38 * q0))
        a = x0 + dx * i
        s.box(a, v_low - .9, a + dx, v_low, sh_(c, .72)); s.oval(a + dx / 2, v_low - .9, dx / 2, .75, sh_(c, .72))
    s.line([(x0, v_low), (x1, v_low)], sh_(c2, 1.35), .22)


def shop_noodles(w):
    """El bar de fideos: barra, cocinero, vapor y farolitos."""
    s = Shop(w, 1); fr = (52, 34, 30)
    s.box(0, 0, w, 32, fr)
    d0 = w - 14
    a, b, f, t = room(s, 2.4, d0, (206, 142, 84), (120, 78, 52), lamps=0, light=(255, 206, 130))
    for i, x in enumerate(np.linspace(6, d0 - 4, 5)):                               # farolitos rojos
        s.glow(x, 16.6, 5, (255, 150, 84), 150); s.oval(x, 16.4, 1.35, 1.55, (206, 58, 40)); s.oval(x - .3, 16.6, .6, 1.2, (246, 134, 84))
        s.box(x - .6, 17.8, x + .6, 18.2, (40, 26, 20)); s.box(x - .6, 14.7, x + .6, 15.1, (40, 26, 20))
    for i in range(7):                                                              # menú en tablillas
        x = a + 2 + i * (b - a - 4) / 6.5
        s.box(x, 11.4, x + 2.2, 14, (236, 214, 164))
        for q in (12, 12.7, 13.4):
            s.line([(x + .4, q), (x + 1.7, q)], (110, 60, 44), .2)
    s.person((a + b) / 2, 5.6, 9.4, (236, 228, 212)); s.oval((a + b) / 2, 14.1, .85, .95, (190, 138, 104)); s.box((a + b) / 2 - 1.0, 14.6, (a + b) / 2 + 1.0, 15.7, (244, 240, 230))
    s.box(3, 6.4, d0 - .6, 7.6, (150, 92, 54)); s.box(3, 7.3, d0 - .6, 7.6, (226, 160, 100)); s.box(3, 3.2, d0 - .6, 6.4, (84, 48, 34))   # barra
    for x in np.linspace(7, d0 - 5, 4):
        s.poly([(x - 1.4, 8.7), (x + 1.4, 8.7), (x + .8, 7.6), (x - .8, 7.6)], (226, 226, 214)); s.box(x - 1.4, 8.4, x + 1.4, 8.7, (176, 60, 48))
        for q in (-.5, .3):                                                         # vapor
            s.draw(lambda d, x=x, q=q: d.line([s.pt(x + q + .35 * np.sin(z * 1.6 + x), 9 + z) for z in np.linspace(0, 3.4, 12)], fill=(255, 240, 220, 90), width=int(.35 * s.k)))
    for x in np.linspace(8.5, d0 - 7, 3):                                           # clientes de espaldas en banquetas
        s.person(x, 4.6, 8.2, (34, 32, 36)); s.box(x - 1.3, 4.3, x + 1.3, 4.9, (120, 40, 34)); s.box(x - .2, 3.2, x + .2, 4.3, (150, 150, 146))
    glass(s, 2.4, d0, frame=fr, mull=(2.4 + (d0 - 2.4) / 2,)); riser(s, 2.4, d0, (92, 40, 34))
    door(s, d0, w - 2.4, fr, (236, 170, 100), sign="OPEN")
    front(s, fr, (112, 26, 28), (196, 148, 84)); awning(s, 1.6, d0 + .6, (134, 38, 36), (214, 198, 168))
    s.text("NOODLES", w / 2, 24.9, (250, 222, 160), 2, (52, 10, 12))
    return s, (255, 176, 104)


def shop_hotel(w):
    """El viejo hotel Heart O' The City, con la 303 en la puerta."""
    s = Shop(w, 2); st = (176, 172, 160)
    s.box(0, 0, w, 32, st)
    for v in np.arange(3, 24, 3.4):
        s.box(0, v, w, v + .35, sh_(st, .72)); s.box(0, v + .35, w, v + .6, sh_(st, 1.16))
    a, b = 7, 26
    s.box(a - 2, 0, b + 2, 23.6, sh_(st, 1.12)); s.box(a - 2, 0, a - 1.5, 23.6, sh_(st, 1.35)); s.box(b + 1.4, 0, b + 2, 23.6, sh_(st, .6))
    room(s, a, b, (196, 164, 108), (96, 60, 50), v0=0, v1=22, lamps=1)
    s.box(12, 5, 21, 7.4, (104, 62, 40)); s.box(12, 7.1, 21, 7.5, (190, 130, 80)); s.person(16.5, 7, 7, (46, 42, 44))     # conserje
    for i in range(12):
        s.box(12.4 + (i % 6) * 1.45, 14.4 + (i // 6) * 1.5, 13.4 + (i % 6) * 1.45, 15.4 + (i // 6) * 1.5, (92, 58, 40))    # casilleros
    s.poly([(a, 0), (b, 0), (22, 3.6), (11, 3.6)], (128, 36, 38))
    for x0, x1 in ((a, 11.4), (21.6, b)):                                           # hojas de bronce
        s.box(x0, .6, x1, 18, (92, 66, 40)); s.grad(x0 + .8, 4, x1 - .8, 16.8, (206, 178, 122), (112, 84, 56)); s.box(x0 + .8, 1.4, x1 - .8, 3.2, (128, 94, 56))
    s.text("303", 16.5, 19.2, (240, 206, 120), 1)
    s.grad(a, 14, b, 22, (6, 8, 10, 170), (6, 8, 10, 0))
    # marquesina volada con lamparitas
    s.grad(2, 17.4, w - 2, 21.4, (4, 6, 8, 170), (4, 6, 8, 0))
    s.poly([(4, 25), (w - 4, 25), (w - 1.4, 21.4), (1.4, 21.4)], (40, 44, 46)); s.box(1.4, 21.2, w - 1.4, 24.6, (36, 62, 54)); s.box(1.4, 24.2, w - 1.4, 24.6, (120, 146, 130))
    for x in np.arange(2.6, w - 2, 1.9):
        s.glow(x, 21, 1.6, (255, 220, 150), 150); s.oval(x, 21, .34, .34, (255, 238, 196))
    s.box(0, 25, w, 32, sh_(st, .9)); s.box(5, 25.6, w - 5, 31.2, (28, 32, 34))
    s.text("HOTEL", w / 2, 26, (236, 96, 84), 2, (70, 18, 20))
    return s, (255, 206, 140)


def shop_books(w):
    """Librería Simulacra: mesas de novedades, estanterías hasta el techo y un lector."""
    s = Shop(w, 3); fr = (34, 58, 50)
    s.box(0, 0, w, 32, fr)
    dx = w / 2 - 5
    cols = [(150, 52, 44), (58, 92, 112), (196, 160, 92), (72, 108, 80), (206, 198, 176), (104, 66, 88), (46, 52, 60)]
    for x0, x1, k_ in ((2.4, dx, 0), (dx + 10, w - 2.4, 1)):
        a, b, f, t = room(s, x0, x1, (190, 154, 104), (112, 80, 56), lamps=2)
        for row in range(4):                                                        # estantes
            v = f + .4 + row * 2.6
            s.box(a, v - .3, b, v, (84, 54, 36)); x = a + .3
            while x < b - .8:
                bw = s.r.uniform(.4, .95); s.box(x, v, x + bw, v + s.r.uniform(1.4, 2.1), sh_(s.r.choice(cols), s.r.uniform(.7, 1.05))); x += bw + .08
        if k_:
            s.person(b - 4, 4.6, 9.4, (40, 40, 46)); s.poly([(b - 7, 9.2), (b - 5.4, 9.8), (b - 5.4, 11.4), (b - 7, 10.8)], (232, 226, 206))
        for i in range(int((x1 - x0) / 3.6)):                                       # tapas de frente en la vidriera
            x = x0 + 1.4 + i * 3.5; c = cols[(i * 3 + k_) % 7]
            s.poly([(x, 3.6), (x + 2.6, 3.6), (x + 2.4, 7.4), (x + .2, 7.4)], c); s.box(x + .5, 5.7, x + 2.1, 6.5, sh_(c, 1.7)); s.line([(x + .1, 3.7), (x + .3, 7.3)], sh_(c, 1.5), .16)
        glass(s, x0, x1, frame=fr, mull=((x0 + x1) / 2,)); riser(s, x0, x1, (42, 72, 62))
    door(s, dx, dx + 10, fr, (220, 184, 124), sign="OPEN")
    front(s, fr, (26, 44, 40), (180, 150, 92))
    s.text("SIMULACRA BOOKS", w / 2 + 1, 24.9, (232, 208, 146), 2, (8, 16, 14))
    return s, (255, 214, 150)


def shop_tv(w):
    """Reparación de televisores: una pared de tubos con código verde y estática."""
    s = Shop(w, 4); fr = (48, 52, 58)
    s.box(0, 0, w, 32, fr)
    x0, x1 = 13.4, w - 2.4
    room(s, x0, x1, (74, 84, 88), (60, 62, 62), lamps=0)
    s.tvs = []
    for r_, (v, hh_, n) in enumerate(((3.6, 5.4, 5), (9.4, 4.8, 6), (14.6, 4.3, 7))):
        dx = (x1 - x0 - 1.2) / n
        for i in range(n):
            a = x0 + .8 + i * dx; b = a + dx - .5
            s.box(a, v, b, v + hh_, (62, 52, 44) if (i + r_) % 3 else (40, 42, 46)); s.box(a, v + hh_ - .35, b, v + hh_, (112, 98, 84) if (i + r_) % 3 else (88, 92, 98))
            sx1 = b - 1.5
            green = (i * 2 + r_) % 5 != 1
            s.box(a + .45, v + .7, sx1, v + hh_ - .7, (8, 26, 18) if green else (110, 126, 132))
            if green:
                for q in np.arange(a + .8, sx1 - .3, .75):
                    top = s.r.uniform(1.4, hh_ - 1.2)
                    for z in np.arange(.9, top, .62):
                        s.box(q, v + z, q + .4, v + z + .36, (60, 214, 116) if z > top - .7 else (24, 122, 66))
            else:
                for _ in range(46):
                    q, z = s.r.uniform(a + .5, sx1 - .3), s.r.uniform(.8, hh_ - 1.1); g_ = s.r.randint(60, 230)
                    s.box(q, v + z, q + .3, v + z + .25, (g_, g_, g_))
            s.poly([(a + .7, v + hh_ - .9), (a + 1.9, v + hh_ - .9), (a + 1.0, v + hh_ * .5), (a + .7, v + hh_ * .5)], (230, 244, 240, 46))
            s.oval(b - .75, v + hh_ - 1.3, .32, .32, (190, 186, 170)); s.oval(b - .75, v + hh_ - 2.3, .32, .32, (150, 146, 134))
            s.tvs.append((a + .45, v + .7, sx1 - a - .45, hh_ - 1.4))
        s.box(x0, v - .35, x1, v, (92, 96, 98))
    s.glow((x0 + x1) / 2, 10, 17, (70, 220, 130), 44)
    glass(s, x0, x1, frame=fr); riser(s, x0, x1, (66, 72, 78))
    door(s, 2.4, 13, fr, (96, 150, 124), sign="OPEN")
    front(s, fr, (30, 34, 40), (150, 158, 160))
    s.text("TV REPAIR", w / 2, 24.9, (176, 232, 196), 2, (6, 20, 16))
    return s, (110, 226, 150)


def shop_bakery(w):
    """La panadería del Oráculo: galletitas, tortas y luz de horno."""
    s = Shop(w, 5); fr = (76, 58, 42)
    s.box(0, 0, w, 32, fr)
    d0 = w * .62
    for x0, x1, k_ in ((2.4, d0, 0), (d0 + 10.5, w - 2.4, 1)):
        a, b, f, t = room(s, x0, x1, (228, 186, 122), (136, 98, 66), lamps=3 if not k_ else 1)
        if not k_:
            s.box(a + 2, 9, a + 12, 15.4, (110, 62, 44)); s.glow(a + 7, 12, 6, (255, 150, 70), 170); s.box(a + 3, 10.2, a + 11, 13.6, (250, 156, 72))      # horno
            for q in range(5):
                s.oval(a + 4 + q * 1.5, 10.9, .6, .4, (150, 84, 40))
            s.person(b - 6, 5.4, 9.6, (84, 58, 62)); s.oval(b - 6, 14.2, .9, 1.0, (112, 72, 52)); s.poly([(b - 7.4, 6), (b - 4.6, 6), (b - 5, 11.6), (b - 7, 11.6)], (232, 222, 200))   # la dueña
            s.box(a + 14, 11, b - 9, 11.3, (120, 78, 50)); s.box(a + 14, 13.6, b - 9, 13.9, (120, 78, 50))
            for q in np.arange(a + 14.6, b - 9.6, 1.6):
                s.oval(q + .5, 11.8, .7, .55, (196, 128, 66)); s.oval(q + .5, 14.4, .7, .5, (176, 108, 54))
        n = int((x1 - x0) / 5)
        s.box(x0, 5.9, x1, 6.2, (226, 230, 222)); s.box(x0, 3.2, x1, 3.6, (226, 230, 222))
        for i in range(n):                                                          # exhibidor de dos pisos
            x = x0 + (x1 - x0) * (i + .5) / n
            if i % 3 == 0:                                                          # torta en pie de vidrio
                s.box(x - 1.7, 7, x + 1.7, 9, (242, 226, 206)); s.box(x - 1.7, 8.5, x + 1.7, 9, (176, 62, 58)); s.box(x - 2, 6.7, x + 2, 7, (214, 224, 220)); s.box(x - .2, 6.2, x + .2, 6.7, (214, 224, 220)); s.oval(x, 9.3, .4, .4, (196, 44, 48))
            elif i % 3 == 1:                                                        # frasco de galletitas
                s.box(x - 1.4, 6.2, x + 1.4, 9.2, (204, 220, 214, 120)); s.box(x - 1.1, 9.2, x + 1.1, 9.8, (150, 60, 50))
                for q in range(9):
                    s.oval(x - .9 + (q % 3) * .9, 6.8 + (q // 3) * .8, .5, .38, (178, 112, 58))
            else:                                                                   # panes
                for q in (-1.2, 0, 1.2):
                    s.oval(x + q, 7, .9, .75, (202, 138, 72)); s.line([(x + q - .4, 7.3), (x + q + .4, 7.1)], (240, 194, 128), .18)
            for q in (-1.6, -.5, .6, 1.7):
                s.oval(x + q, 4.2, .52, .5, s.r.choice([(186, 118, 62), (214, 160, 98), (120, 70, 44)])); s.oval(x + q - .1, 4.35, .16, .14, (74, 42, 28))
        glass(s, x0, x1, frame=fr, mull=((x0 + x1) / 2,) if not k_ else ()); riser(s, x0, x1, (102, 76, 52))
    door(s, d0, d0 + 10.5, fr, (244, 200, 134), sign="OPEN")
    front(s, fr, (58, 44, 34), (206, 170, 110)); awning(s, 1.6, d0 + .4, (72, 96, 78), (220, 212, 188)); awning(s, d0 + 10, w - 1.6, (72, 96, 78), (220, 212, 188))
    s.text("ORACLE BAKERY", w / 2, 24.9, (246, 222, 170), 2, (24, 16, 12))
    return s, (255, 204, 134)


def shop_exit(w):
    """Local cerrado con persiana grafiteada y, al lado, la cabina: la salida."""
    s = Shop(w, 6); br = (112, 82, 70)
    s.box(0, 0, w, 32, br)
    for j, v in enumerate(np.arange(0, 32, 1.3)):
        for i in range(-1, int(w / 3) + 1):
            x = i * 3 + (j % 2) * 1.5; s.box(x + .12, v + .12, x + 2.88, v + 1.18, sh_(br, s.r.uniform(.8, 1.16)))
    x0, x1 = 17, w - 3
    s.box(x0 - 1.4, 0, x1 + 1.4, 24, (56, 60, 60)); s.box(x0 - 1.4, 0, x0 - .9, 24, (116, 122, 120))
    s.box(x0, 0, x1, 20, (110, 118, 116))
    for v in np.arange(0, 20, .95):                                                 # persiana de chapa
        s.box(x0, v, x1, v + .3, (70, 76, 76)); s.box(x0, v + .62, x1, v + .86, (150, 158, 154))
    s.box(x0, 20, x1, 22.6, (74, 80, 80)); s.box(x0, 22.1, x1, 22.6, (128, 136, 132)); s.box(x0, 0, x1, .9, (48, 52, 52))
    s.grad(x0, 15.4, x1, 20, (4, 6, 8, 170), (4, 6, 8, 0)); s.grad(x0, 0, x0 + 2.4, 20, (4, 6, 8, 130), (4, 6, 8, 0), horiz=True)
    s.text("WAKE UP", (x0 + x1) / 2, 11, (150, 226, 170), 2, (22, 46, 34)); s.text("NEO", 25.4, 4.6, (150, 226, 170), 2, (22, 46, 34))
    for x, v, L_ in ((x0 + 4, 10.4, 2.4), (x0 + 15, 10.6, 3.4), (x1 - 6, 4.2, 2.2)):
        s.line([(x, v), (x, v - L_)], (120, 190, 142), .22)                         # chorreados
    s.box(x0 - 1.4, 24, x1 + 1.4, 31, (62, 62, 58)); s.grad(x0 - 1.4, 24, x1 + 1.4, 31, (255, 255, 255, 20), (0, 0, 0, 70))
    s.text("FOR LEASE", (x0 + x1) / 2, 25.2, (150, 146, 132), 2)
    # resplandor de la cabina telefónica (que va en su propia capa)
    s.glow(8.4, 12, 13, (120, 230, 160), 120)
    return s, (130, 230, 160)


def shop_tailor(w):
    """Sastrería: maniquíes con tapados negros largos y anteojos."""
    s = Shop(w, 7); fr = (36, 34, 36)
    s.box(0, 0, w, 32, fr)
    d0 = w * .4
    for x0, x1, n in ((2.4, d0, 2), (d0 + 10, w - 2.4, 3)):
        a, b, f, t = room(s, x0, x1, (168, 158, 140), (104, 92, 80), lamps=n)
        s.poly([(a, f + 9), (a + (b - a) * .3, f + 9), (a + (b - a) * .22, f), (a, f)], (112, 42, 48, 200))     # cortinado
        for i in range(n):
            x = x0 + (x1 - x0) * (i + .5) / n; c = [(22, 23, 27), (30, 34, 32), (54, 24, 30)][(i + n) % 3]
            s.oval(x, 3.7, 2.4, .5, (70, 62, 54)); s.box(x - .2, 3.6, x + .2, 5.4, (150, 146, 136))
            s.poly([(x - 1.1, 14.4), (x - 2.1, 13.5), (x - 1.7, 10), (x - 2.9, 4.4), (x + 2.9, 4.4), (x + 1.7, 10), (x + 2.1, 13.5), (x + 1.1, 14.4)], c)
            for q in (-1.5, -.5, .8, 1.8):
                s.line([(x + q * .5, 9.6), (x + q, 4.7)], sh_(c, 2.3), .2)
            s.poly([(x - .7, 14.4), (x + .7, 14.4), (x, 11)], (206, 206, 196)); s.line([(x - .8, 14.4), (x, 10.8), (x, 5)], sh_(c, 2.8), .22); s.line([(x + .8, 14.4), (x, 10.8)], sh_(c, 2), .2)
            s.oval(x, 15.9, .85, 1.1, (206, 196, 178)); s.box(x - .85, 15.8, x + .85, 16.3, (14, 14, 16)); s.box(x - .3, 14.3, x + .3, 15, (190, 180, 162))
        glass(s, x0, x1, frame=fr); riser(s, x0, x1, (52, 48, 50))
    door(s, d0, d0 + 10, fr, (206, 184, 144), sign="OPEN")
    front(s, fr, (24, 24, 28), (170, 150, 108))
    s.text("TAILOR", 16.4, 24.9, (226, 206, 158), 2, (6, 6, 8)); s.text("SUITS", w - 11.6, 24.9, (226, 206, 158), 2, (6, 6, 8))
    return s, (255, 224, 176)


SHOPS = {1: shop_noodles, 2: shop_hotel, 4: shop_books, 6: shop_tv, 7: shop_bakery, 8: shop_exit, 9: shop_tailor}
shop_lights = []                                         # (x0, x1, color): luz que cada local tira a la vereda
tv_spots = []                                            # pantallas (x, y, ancho, alto) en el tile, para animarlas
for i_, make in SHOPS.items():
    bx_, bw_ = blds[i_][0], blds[i_][1]
    off_ = 0
    if i_ == 2:                                          # lo que no tapa la bocacalle
        bw_ = 33
    elif i_ == 4:
        bx_, bw_ = 260, blds[4][0] + blds[4][1] - 260
    elif i_ == 9:
        bw_ = TW - bx_
    sp, lc = make(bw_)
    art = sp.render()
    near[sl(AVE_TOP - SHOP_H, AVE_TOP), sl(bx_, bx_ + bw_), :3] = art
    shop_lights.append((bx_ + 1.5, bx_ + bw_ - 1.5, lc))
    tv_spots += [(bx_ + a, AVE_TOP - v - h, w_, h) for a, v, w_, h in getattr(sp, "tvs", [])]

# avenida entre la vereda de enfrente y la nuestra, con bocacalle en la esquina
GX, GW, VY = 168, 92, 60                                              # hueco de la bocacalle
GC = GX + GW / 2
near[sl(0, AVE_TOP), sl(GX, GX + GW), 3] = 0
cv = Image.new("RGBA", (TW * BS, (AVE_TOP + 4) * BS), (0, 0, 0, 0)); cd = SDraw(cv)
cd.rect([0, AVE_TOP, TW, AVE_TOP + 3], fill=(150, 158, 140, 255))      # vereda de enfrente
cd.hline(0, TW, AVE_TOP + 3, fill=(190, 196, 180, 255))                # cordón
cd.d.rectangle([0, (AVE_TOP + 3) * BS, TW * BS, (AVE_TOP + 3) * BS + 1], fill=(222, 226, 212, 255))  # canto iluminado del cordón
cva = np.asarray(cv, dtype=float)
m = cva[..., 3] > 0
near[m, :3] = cva[m, :3]; near[m, 3] = 255
_vx = centers(0, TW)[None, :]                                          # luz de las vidrieras sobre la vereda de enfrente
for x0_, x1_, lc_ in shop_lights:
    vy_ = centers(AVE_TOP, AVE_TOP + 4)[:, None]
    a_ = np.clip(np.minimum(_vx - x0_, x1_ - _vx) / 5, 0, 1) * np.clip(1 - (vy_ - AVE_TOP) / 5.5, 0, 1) * .5
    reg_ = near[sl(AVE_TOP, AVE_TOP + 4), :, :3]
    reg_ *= .82 + .18 * (1 - (a_ > 0))[..., None]
    reg_ += a_[..., None] * (np.array(lc_, float) - reg_)


F, Z0 = 100.0, 100.0                                  # perspectiva de la calle transversal
VPX, VPY = GC, 46.0                                   # punto de fuga
WC = (GW / 2) * Z0 / F                                # semiancho hasta las fachadas
HC = (AVE_TOP - VPY) * Z0 / F                         # altura de la cámara: el piso en z0 cae en la base de las fachadas
WR = WC * .72                                         # semiancho de la calzada


XW_N, XW_P, XW_W = 9, 7.0, 3.6                       # sendas: 9 rayas enteras, cada 7, de 3.6 de ancho


def zebra(Xs):
    """True donde cae una raya de senda: rayas enteras y centradas en la calzada (sin recortes)."""
    s0 = -((XW_N - 1) * XW_P + XW_W) / 2
    k = np.floor((Xs - s0) / XW_P)
    return (k >= 0) & (k < XW_N) & (((Xs - s0) - k * XW_P) < XW_W)


def street_corridor():
    """Calle transversal en perspectiva de un punto, con edificios como volúmenes.

    Raycast por píxel contra cajas: cada edificio tiene fachada a la calle, cara de frente
    (hacia la cámara) y techo. Retiros y alturas distintos dan caras escalonadas; algunos
    tienen un piso superior retirado. Lo que no choca con nada deja ver el skyline del fondo.
    """
    rnd = random.Random(42)
    corner = {-1: next(b for b in blds if b[0] <= GX - 1 < b[0] + b[1]),
              1: next(b for b in blds if b[0] <= GX + GW < b[0] + b[1])}
    boxes = []                                            # (lado, x0, z0, z1, alto, color, id, toldo)
    for side in (-1, 1):
        z, bid = Z0, 0
        while z < 3600:
            ln = rnd.uniform(70, 200)
            if z == Z0:                                   # el mismo edificio de la avenida dobla la esquina
                _, _, top, col, aw, kind = corner[side]
                corner_bid = ("f", next(i_ for i_, b_ in enumerate(blds) if b_ is corner[side]))
                setback, hb, ln = 0, AVE_TOP - top, rnd.uniform(110, 170)
            else:
                setback = rnd.choice([0, 0, 2, 5, 9])
                hb = rnd.choice([rnd.uniform(110, 180), rnd.uniform(160, 260), rnd.uniform(220, 420)])   # escala de NY
                col = np.array(rnd.choice(FRONT_PAL), float) * rnd.uniform(.94, 1.03)
                kind = "lobby" if rnd.random() < .45 else "shop"
                aw = np.array(rnd.choice(AWN), float) if kind == "shop" and rnd.random() < .6 else None
            boxes.append((side, WC + setback, z, z + ln, hb, col, corner_bid if z == Z0 else (side, bid), aw, kind))
            if hb > HC + 20 and rnd.random() < .45:     # piso superior retirado
                boxes.append((side, WC + setback + 7, z + 10, z + ln - 10, hb + rnd.uniform(10, 26), col * .94, (side, bid, 1), None, kind))
            bid += 1
            z += ln + (rnd.uniform(30, 70) if rnd.random() < .12 else 0)   # a veces, otra bocacalle

    SS = 2                                                # supermuestreo 2x2 por píxel dibujado: diagonales sin escalones
    rows, cols = AVE_TOP + 4, GW
    R_, C_ = rows * BS, cols * BS
    py, px = np.meshgrid((np.arange(R_ * SS) + .5) / (BS * SS), GX + (np.arange(C_ * SS) + .5) / (BS * SS), indexing="ij")
    dx, dy = px - VPX, py - VPY
    adx = np.abs(dx)
    sgn = np.where(dx < 0, -1, 1)
    best = np.full(px.shape, np.inf)
    rgb = np.zeros(px.shape + (3,))
    hit = np.zeros(px.shape, bool)

    def put(mask, z, paint):
        """Pinta lo que queda delante de lo ya dibujado; paint recibe sólo esos píxeles."""
        m = mask & (z < best)
        if m.any():
            best[m] = z[m]; rgb[m] = paint(m); hit[m] = True

    with np.errstate(divide="ignore", invalid="ignore"):
        zg = np.where(dy > 1e-6, F * HC / dy, np.inf)
        X = adx * zg / F

        def ground(m):                                    # calzada gastada, cordón y vereda de losas
            z, x, sx = zg[m], X[m], (sgn * X)[m]; near_z = np.exp(-(z - Z0) / 500); n = vnoise(sx, z, 6, 40, 20) * .6 + vnoise(sx, z, 1.2, 6, 21) * .4
            g = np.array([66, 71, 69.]) * (.92 + .18 * (n - .5) + .07 * np.exp(-((x - WR * .3) / 3) ** 2) + .07 * np.exp(-((x - WR * .72) / 3) ** 2) - .09 * np.exp(-((x - WR * .5) / 2.4) ** 2))[..., None]
            wear = np.clip((n - .22) * 3, .35, 1)
            for on, col in ((np.abs(x) < .32 * 2, (196, 182, 120)), ((z >= 86) & (z < Z0 - .5) & zebra(sx), (208, 210, 196)), ((z >= 105.5) & (z < 108.5) & (x < WR - .3), (212, 214, 202))):
                a = on * wear * (((z % 50) < 24) & (z > Z0 + 8) if col[2] == 120 else 1); g = g * (1 - a[..., None]) + np.array(col, float) * a[..., None]
            g = g * np.where((x <= WR) & (x > WR - 1.6), .72, 1)[..., None]
            sw = np.array([152, 154, 144.]) * (.93 + .14 * n + .05 * (lat(np.floor(z / 9), np.floor(x / 6)) - .5))[..., None]; jt = ((z % 9) < .5) | ((np.abs(x - WR - 7) < .16)); sw = np.where(jt[..., None], sw * (1 - .34 * near_z)[..., None], sw)
            sw = sw * np.interp(x, [WC - 3, WC], [1, .7])[..., None]
            g = np.where((x > WR)[..., None], np.array([188, 188, 178.]) * np.interp(x, [WR, WR + .3, WR + 1.2], [.66, 1.06, .96])[..., None], g)
            return np.where((x > WR + 1.3)[..., None], sw, g)
        put(np.isfinite(zg), zg, ground)

        for side, x0, z0, z1, hb, col, bid, aw, kind in boxes:
            on = sgn == side
            light = 1.0 if side < 0 else .7                   # una vereda al sol, la otra a la sombra
            zf = F * x0 / adx                                 # fachada a la calle (plano X = x0)
            hf = HC - dy * zf / F                             # altura sobre el piso
            put(on & (zf >= z0) & (zf < z1) & (hf >= 0) & (hf <= hb), zf,
                lambda m: facade(zf[m] - z0, hf[m], hb, col, aw, np.exp(-(zf[m] - Z0) / 900), bid, kind, corner_edge=(z0 == Z0)) * light * np.interp(hf[m], [0, 26], [.8, 1])[..., None])
            xf = adx * z0 / F                                 # cara de frente (plano z = z0, mira a la cámara)
            hz = HC - dy * z0 / F
            put(on & (xf >= x0) & (xf <= x0 + 80) & (hz >= 0) & (hz <= hb), np.full(px.shape, z0, float),
                lambda m: facade(xf[m] - x0, hz[m], hb, col, aw, np.exp(-(z0 - Z0) / 900), bid, kind, corner_edge=True) * (.88 if side < 0 else .8))
            if hb < HC:                                       # techo (sólo en edificios más bajos que la cámara)
                zr = np.where(dy > 1e-6, F * (HC - hb) / dy, np.inf); xr = adx * zr / F
                put(on & (zr >= z0) & (zr < z1) & (xr >= x0) & (xr <= x0 + 80), zr, lambda m: np.broadcast_to(col * 1.1, (int(m.sum()), 3)))

    t = 1 - np.exp(-np.clip(best - Z0, 0, None) / 1100)
    haze = np.array([196, 210, 186], float)
    fine = np.clip(rgb * (1 - t[..., None]) + haze * t[..., None], 0, 255)
    k_ = BS // S * SS
    sky_bg = np.repeat(np.repeat(far_rgb[:rows * S, GX * S:(GX + GW) * S], k_, 0), k_, 1)   # lo que se ve detrás: el cielo
    fine = np.where(hit[..., None], fine, sky_bg)
    out = np.zeros((R_, C_, 4))
    out[..., :3] = fine.reshape(R_, SS, C_, SS, 3).mean((1, 3))
    out[..., 3] = (hit.reshape(R_, SS, C_, SS).mean((1, 3)) > 0) * 255
    return out, 0


corr, cy0 = street_corridor()
# fila de autos esperando el semáforo (carril de mano contraria, vistos de frente con los faros prendidos)
QW = 15                                                  # ancho de un auto a la distancia z0
for zq, colq in sorted([(112, VEH_COLS[2]), (150, VEH_COLS[1]), (198, VEH_COLS[0]), (262, VEH_COLS[5])], reverse=True):
    car = vehicle_end(max(4, QW * Z0 / zq), colq, res=BS)
    ca = np.asarray(car, dtype=float).copy()
    qx = int(round((VPX + F * (-WR * .5) / zq - GX) * BS - car.width / 2))
    qy = int(round((VPY + F * HC / zq - cy0) * BS - car.height))
    t_h = 1 - np.exp(-(zq - Z0) / 1100)
    ca[..., :3] = ca[..., :3] * (1 - t_h) + np.array([196, 210, 186]) * t_h
    ys_q, xs_q = np.nonzero(ca[..., 3] > 0)
    ty_, tx_ = ys_q + qy, xs_q + qx
    ok_ = (ty_ >= 0) & (ty_ < corr.shape[0]) & (tx_ >= 0) & (tx_ < corr.shape[1])
    corr[ty_[ok_], tx_[ok_], :3] = ca[ys_q[ok_], xs_q[ok_], :3]; corr[ty_[ok_], tx_[ok_], 3] = 255
cm = corr[..., 3] > 0
reg = near[cy0 * BS:cy0 * BS + corr.shape[0], GX * BS:GX * BS + corr.shape[1]]
reg[cm, :3] = corr[cm, :3]; reg[cm, 3] = 255

# suelo: la calzada y nuestra vereda van en rasters propios, a HR x
def ground_noise(shape, cx_, cy_, seed):
    """Ruido suave 0..1 que empalma en los bordes del tramo. cx_, cy_: tamaño de la mancha en píxeles."""
    h, w = shape; n = max(2, round(w / cx_))
    g = np.random.default_rng(seed).random((max(2, h // cy_ + 2), n)).astype(np.float32); g = np.hstack([g[:, -2:], g, g[:, :2]])
    big = np.asarray(Image.fromarray(g, "F").resize((round(w * (n + 4) / n), h), Image.BICUBIC))
    x0 = round(w * 2 / n); return np.clip(big[:, x0:x0 + w], 0, 1)


class Ground:
    """Franja de suelo supermuestreada: x en unidades del tramo, y entre y0 e y1; ry filas finales por unidad."""

    def __init__(self, y0, y1, ry, ss):
        self.y0, self.sx, self.sy, self.ss, self.ry = y0, HR * 2, ry * ss, ss, ry
        self.shape = (int(round((y1 - y0) * self.sy)), TW * self.sx)
        self.y = y0 + (np.arange(self.shape[0])[:, None] + .5) / self.sy
        self.x = (np.arange(self.shape[1])[None, :] + .5) / self.sx

    def noise(self, cx_, cy_, seed):
        return ground_noise(self.shape, cx_ * self.sx, max(1, round(cy_ * self.sy)), seed)

    def start(self, rgb):
        self.im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB"); self.d = ImageDraw.Draw(self.im)

    def P(self, pts):
        return [(x * self.sx, (y - self.y0) * self.sy) for x, y in pts]

    def poly(self, pts, c):
        self.d.polygon(self.P(pts), fill=c)

    def ell(self, x, y, rx, ry, c):
        self.d.ellipse(self.P([(x - rx, y - ry)])[0] + self.P([(x + rx, y + ry)])[0], fill=c)

    def line(self, pts, c, w):
        """Trazo con ancho en unidades reales a lo ancho y a lo alto (la escala no es la misma)."""
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            self.poly([(xa - w / 2, ya), (xa, ya - w * .35), (xb, yb - w * .35), (xb + w / 2, yb), (xb, yb + w * .35), (xa, ya + w * .35)], c)

    def tint(self, x, y, rx, ry, k):
        """Mancha blanda que multiplica (k < 1 oscurece)."""
        a, b = self.P([(x - rx, y - ry)])[0], self.P([(x + rx, y + ry)])[0]
        c0, r0, c1, r1 = max(0, int(a[0])), max(0, int(a[1])), min(self.shape[1], int(b[0])), min(self.shape[0], int(b[1]))
        if c1 <= c0 or r1 <= r0:
            return
        q = np.asarray(self.im).astype(float).copy(); reg = q[r0:r1, c0:c1]
        m = np.clip(1.25 * (1 - ((self.x[:, c0:c1] - x) / rx) ** 2 - ((self.y[r0:r1] - y) / ry) ** 2), 0, 1)
        reg *= (1 - m * (1 - k))[..., None]
        self.im = Image.fromarray(q.astype(np.uint8), "RGB"); self.d = ImageDraw.Draw(self.im)

    def cover(self, x, y, rx, ry, seed=0):
        """Tapa de hierro fundido: marco, anillos, dameros en relieve y agujeros de izaje."""
        self.ell(x, y, rx * 1.16, ry * 1.16, (74, 76, 72)); self.ell(x, y + .08, rx * 1.06, ry * 1.06, (30, 32, 31)); self.ell(x, y, rx, ry, (92, 94, 90)); self.ell(x, y + .1, rx * .94, ry * .92, (66, 68, 66))
        for k, n in ((.8, 26), (.6, 19), (.4, 12)):
            for i in range(n):
                a = 2 * np.pi * (i + (k == .6) * .5) / n; q = .62 * np.pi / n
                pt = lambda r, b: (x + rx * r * np.cos(b), y + ry * r * np.sin(b))
                c = (124, 126, 120) if np.sin(a) < .2 else (104, 106, 101)
                self.poly([pt(k - .07, a - q), pt(k + .07, a - q), pt(k + .07, a + q), pt(k - .07, a + q)], c)
        self.ell(x, y, rx * .24, ry * .24, (112, 114, 108)); self.ell(x, y + .05, rx * .14, ry * .14, (58, 60, 58))
        for s in (-1, 1):
            self.ell(x + s * rx * .9, y, rx * .05, ry * .08, (14, 15, 15))

    def done(self, colors, strength):
        im = self.im.resize((TW * HR, self.shape[0] // self.ss), Image.BOX)
        return Image.fromarray(posterize(np.asarray(im, float), colors, strength).astype(np.uint8), "RGB")


def tile_image(im, y, h, id_):
    """Raster del ancho del tramo, embebido una sola vez y repetido a la izquierda."""
    return (f'<image id="{id_}" x="0" y="{fnum(y)}" width="{TW}" height="{fnum(h)}" preserveAspectRatio="none" href="{png_uri(im)}"/>'
            f'<use href="#{id_}" x="-{TW}"/>')


def cross_x(g):
    """|X| real sobre la calle transversal para cada punto de la franja (la perspectiva de la calle del fondo)."""
    return np.abs((g.x - GC) / ((g.y - VPY) / HC))


def paint_avenue():
    """Calzada: asfalto gastado por las huellas, parches, juntas de brea, bocas de registro, sendas y líneas despintadas.
    Las sendas para cruzar la avenida (WR < |X| < WC) son rayas a lo largo de ella, apiladas en profundidad."""
    g = Ground(AVE_TOP + 4, GROUND, HR, 2); r = random.Random(4401); y0 = AVE_TOP + 4
    n1, n2, n3 = g.noise(26, 5, 1), g.noise(5, 1.4, 2), g.noise(.45, .3, 3)
    lane = sum(np.exp(-((g.y - q) / .8) ** 2) for q in (y0 + 4.4, y0 + 8.4, y0 + 10.6, y0 + 14.4)) * .5
    oil = np.exp(-((g.y - y0 - 12.4) / .8) ** 2) + np.exp(-((g.y - y0 - 6.2) / .7) ** 2)
    k = .9 + .16 * (n1 - .5) + .12 * (n2 - .5) + .14 * (n3 - .5) + .1 * lane - .1 * oil * (.4 + n2)
    k = k * np.interp(g.y, [y0, y0 + .5, y0 + 1.6, GROUND - 2.6, GROUND - 1, GROUND], [.55, .8, 1, 1, .8, .55]) ** (np.abs((g.x - GC) / ((g.y - VPY) / HC)) > WR)    # (la cuneta se corta en el cruce)
    rgb = np.array([66, 71, 69.]) * k[..., None] + ((n3 > .86) * 11)[..., None]
    aX = cross_x(g); z = F * HC / (g.y - VPY); f = (g.y - VPY) / HC
    worn = np.clip((n2 * .55 + n3 * .45 - .3) * 3.6, 0, 1)                             # la pintura salta por manchas
    div = (np.abs(g.y - y0 - 7.4) < .42) & (g.x % 16 < 8.5) & (aX > WC + 2)
    cross = (aX > WR + 1) & (aX < WC - 1) & (z % 6 < 2.6) & (g.y > y0 + 1.9) & (g.y < GROUND - 1)
    stop = (aX > WC + 5) & (aX <= WC + 5 + np.maximum(2.2, 2.6 / f)) & (g.y > y0 + 1) & (g.y < GROUND - 1)
    for m, c in ((div, (204, 190, 124)), (cross, (206, 208, 194)), (stop, (212, 214, 202))):
        a = (m * (.58 + .38 * worn))[..., None]; rgb = rgb * (1 - a) + np.array(c, float) * a
    g.start(rgb)
    for x, y, w, h, c in ((48, y0 + 9.2, 19, 4.4, .8), (306, y0 + 2.6, 26, 3.4, 1.16), (398, y0 + 9.8, 15, 4.8, .78), (548, y0 + 3.2, 30, 3.2, .82)):    # parches de bacheo
        g.poly([(x, y), (x + w, y), (x + w + h * .5, y + h), (x - h * .5, y + h)], tuple(int(v * c * .92) for v in (66, 71, 69)))
        edge = [(x, y), (x + w, y), (x + w + h * .5, y + h), (x - h * .5, y + h), (x, y)]; g.line(edge, (32, 35, 35), .34); g.line([(a, b + .14) for a, b in edge[:2]], (92, 97, 94), .16)
        for _ in range(int(w * h * 1.2)):
            a, b = r.uniform(x + .5, x + w - .5), r.uniform(y + .3, y + h - .3); g.ell(a, b, .16, .08, r.choice([(82, 87, 84), (46, 50, 49)]))
    for x, y, n in ((20, y0 + 5, 11), (110, y0 + 13, 13), (352, y0 + 12, 15), (440, y0 + 4.6, 12), (505, y0 + 13.4, 14), (606, y0 + 9, 10)):               # grietas selladas con brea
        pts = [(x, y)]
        for _ in range(n):
            pts.append((pts[-1][0] + r.uniform(1, 3.4), min(GROUND - 2, max(y0 + 1.6, pts[-1][1] + r.uniform(-.9, .9)))))
        g.line(pts, (30, 33, 33), .42)
    g.cover(322, y0 + 13, 5.2, 1.9); g.cover(590, y0 + 4.4, 4.2, 1.3)
    for x in (64, 574):                                                                # sumidero contra el cordón
        g.poly([(x, GROUND - 2.3), (x + 9, GROUND - 2.3), (x + 9.8, GROUND - .3), (x - .8, GROUND - .3)], (84, 86, 82)); g.poly([(x + .4, GROUND - 2), (x + 8.6, GROUND - 2), (x + 9.2, GROUND - .5), (x - .2, GROUND - .5)], (12, 14, 14))
        for q in np.arange(.9, 9, 1.05):
            g.line([(x + q, GROUND - 2), (x + q * 1.07 - .3, GROUND - .5)], (96, 99, 95), .3)
    for x, y, rx, ry in ((36, y0 + 12.6, 5, 1), (384, y0 + 6.4, 7, .8), (470, y0 + 12.4, 6, 1.1), (620, y0 + 12.2, 5, .9)):
        g.tint(x, y, rx, ry, .66)                                                      # pérdidas de aceite
    for _ in range(150):                                                               # hojas y mugre en la cuneta
        x, y = r.uniform(1, TW - 1), GROUND - abs(r.gauss(0, .7)) - .15
        if abs(x - GC) > 62:
            g.ell(x, y, r.uniform(.2, .5), .13, r.choice([(94, 78, 48), (72, 60, 42), (110, 92, 58), (40, 42, 40), (120, 118, 108)]))
    return g.done(88, 5)


BAND_ROWS, BAND_H = 3, 16                                # filas por unidad; hasta donde llega el cuadro (y 110 con el zoom)


def paint_sidewalk():
    """Nuestra vereda, en coordenadas de suelo: losas de hormigón fratasado, cordón de granito, grietas, chicles, tapas,
    hojas al pie de los árboles y la senda que cruza la calle transversal."""
    g = Ground(GROUND, GROUND + BAND_H, BAND_ROWS, 3); r = random.Random(1212); y0 = GROUND + 3
    SLAB = 32; OFF = 9                                   # TW es múltiplo: el tramo empalma sin una losa cortada
    n1, n2, n3 = g.noise(34, 6, 11), g.noise(6, 2, 12), g.noise(.5, .4, 13)
    j = np.floor((g.x - OFF) / SLAB).astype(int) % (TW // SLAB); u = (g.x - OFF) % SLAB
    tone = np.random.default_rng(7).uniform(-11, 9, TW // SLAB)[j]; warm = np.random.default_rng(8).uniform(-3, 4, TW // SLAB)[j]
    d = np.minimum(u, SLAB - u)                          # distancia a la junta: borde liso, después el peinado del fratás
    k = 1 + .13 * (n1 - .5) + .09 * (n2 - .5) + np.where(d < 1.5, .035, .07 * (n3 - .5) + .012 * np.sin(g.x * 9))
    rgb = (np.array([180, 180, 171.]) + tone[..., None] + warm[..., None] * np.array([1, .2, -1])) * k[..., None]
    rgb = rgb * (1 - .3 * np.clip((n1 * .5 + n2 * .5 - .6) * 5, 0, 1))[..., None]                       # manchas viejas
    rgb = np.where((d < .5)[..., None], np.array([88, 91, 85.]) * (.85 + .3 * n3)[..., None], rgb); rgb = np.where(((u >= .5) & (u < .85))[..., None], rgb * 1.1, rgb)
    # cordón: cara en sombra, arista gastada, canto de granito con sus juntas
    gr = np.interp(g.y, [GROUND, GROUND + .5, GROUND + 1.2, GROUND + 1.25, GROUND + 1.7, GROUND + 1.8, GROUND + 2.75, GROUND + 2.8, y0], [34, 58, 104, 214, 220, 176, 168, 96, 104])
    cb = gr[..., None] * np.array([1, 1, .955]) * (.93 + .1 * n2 + .16 * (n3 - .5))[..., None]
    jc = np.abs((g.x + 20) % 40 - 20) < .28; cb = np.where((jc & (g.y > GROUND + .4))[..., None], cb * .55, cb)
    rgb = np.where(g.y[..., None] < y0, cb, rgb)
    # calle transversal, con su cordón y la senda
    aX = np.abs(g.x - GC) / ((GROUND - VPY) / HC); Xr = (g.x - GC) / ((GROUND - VPY) / HC); aX = np.broadcast_to(aX, g.shape); Xr = np.broadcast_to(Xr, g.shape)
    road = aX <= WR; asph = np.array([66, 71, 69.]) * (.92 + .16 * (n1 - .5) + .14 * (n2 - .5) + .16 * (n3 - .5))[..., None]
    rgb = np.where(road[..., None], asph, rgb)
    a = ((zebra(Xr) & (g.y >= GROUND + 1.6)) * (.72 + .26 * np.clip((n2 * .65 + n3 * .35 - .26) * 4, 0, 1)))[..., None]; rgb = rgb * (1 - a) + np.array([212, 214, 201.]) * a
    e = np.interp(aX, [WR, WR + .35, WR + .5, WR + 1.1, WR + 2.4, WR + 2.6], [60, 96, 212, 196, 172, 96])
    rgb = np.where(((aX > WR) & (aX <= WR + 2.6))[..., None], e[..., None] * np.array([1, 1, .955]) * (.92 + .16 * n3)[..., None], rgb)
    g.start(rgb); free = lambda x: abs(x - GC) > 68
    for x0 in (52, 98, 317, 396, 505, 566, 632):          # grietas ramificadas
        x, y, pts = x0, y0 + r.uniform(0, 2), []
        while y < GROUND + BAND_H:
            pts.append((x, y)); x += r.uniform(-1.5, 1.7); y += r.uniform(.5, 1.3)
        g.line([(a + .22, b) for a, b in pts], (204, 204, 194), .2); g.line(pts, (92, 94, 88), .26)
        if len(pts) > 5:
            a, b = pts[4]; g.line([(a, b), (a + 1.8, b + .5), (a + 3, b + 1.5), (a + 5, b + 1.9)], (106, 108, 101), .2)
    for x, y, rx, ry, q in ((80, 105, 9, 1.7, .82), (345, 104, 7, 1.5, .8), (428, 107, 10, 2, .84), (540, 102.6, 8, 1.4, .84), (597, 106, 6, 1.3, .8), (120, 100, 9, 1.1, .78)):
        g.tint(x, y, rx, ry, q)
    for _ in range(170):                                 # chicles pisados
        x, y = r.uniform(1, TW - 1), r.uniform(y0 + .5, GROUND + BAND_H - .5)
        if free(x):
            rx = r.uniform(.2, .5); g.ell(x, y, rx, rx * .42, r.choice([(112, 112, 105), (98, 98, 93), (128, 127, 119), (206, 204, 194)]))
    g.cover(124, 104, 6.2, 2.3)
    for x, y in ((300, 101.6), (566, 101.4), (30, 107)):   # llaves de paso
        g.ell(x, y, 1.7, .66, (70, 72, 69)); g.ell(x, y - .04, 1.35, .5, (118, 120, 114)); g.line([(x - .7, y), (x + .7, y)], (48, 50, 48), .3)
    x, y, w, h = 380, 102.6, 25, 6.2                     # puerta de sótano de chapa estriada, dos hojas
    g.poly([(x - .7, y - .3), (x + w + .7, y - .3), (x + w + .7, y + h + .35), (x - .7, y + h + .35)], (70, 73, 72)); g.poly([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], (112, 116, 115))
    for i in range(int(h / .62)):
        for q in np.arange(.5 + (i % 2) * .55, w - .3, 1.1):
            a, b = x + q, y + .4 + i * .62; s = .26 if i % 2 else -.26; g.line([(a - .24, b + s * .5), (a + .24, b - s * .5)], (156, 161, 158), .2)
    g.line([(x, y + .1), (x + w, y + .1)], (178, 182, 178), .3); g.line([(x + w / 2, y), (x + w / 2, y + h)], (32, 35, 35), .4); g.line([(x + w / 2 + .45, y), (x + w / 2 + .45, y + h)], (160, 165, 162), .2)
    for q in (w / 2 - 3.4, w / 2 + 2):
        g.ell(x + q + .7, y + h * .55, 1, .5, (40, 43, 43)); g.line([(x + q, y + h * .5), (x + q + 1.4, y + h * .5)], (178, 182, 178), .3)
    for q in (.8, w - 1.6):
        for b in (1.4, 4.4):
            g.poly([(x + q, y + b), (x + q + .9, y + b), (x + q + .9, y + b + .8), (x + q, y + b + .8)], (58, 62, 62))
    for tx in OUR_TREES:                                 # sombra del follaje y hojas caídas de plátano
        g.tint(tx, GROUND + 5, 17, 3.4, .72)
        for _ in range(34):
            x, y = tx + r.gauss(0, 13), min(GROUND + BAND_H - 1, y0 + .6 + abs(r.gauss(0, 4))); s = r.uniform(.42, .8); a = r.uniform(0, 6.3)
            c = r.choice([(136, 108, 58), (112, 84, 46), (150, 126, 74), (92, 88, 52), (84, 62, 40)]); L = lambda q, m=1: (x + s * m * np.cos(a + q), y + s * m * .45 * np.sin(a + q))
            g.ell(x + .15, y + .16, s * .8, s * .3, (104, 104, 97)); g.poly([L(0), L(.7, .45), L(1.3, .85), L(2.1, .4), L(3.1, .9), L(4.1, .42), L(4.9, .85), L(5.6, .45)], c)
    for _ in range(26):                                  # colillas
        x, y = r.uniform(1, TW - 1), r.uniform(y0 + .5, GROUND + BAND_H - 1)
        if free(x):
            g.line([(x, y), (x + r.uniform(.5, .8), y + r.uniform(-.15, .15))], (222, 218, 204), .22); g.ell(x, y, .16, .1, (150, 104, 60))
    return g.done(150, 4)


# hidrante junto al cordón (después de las sendas: queda por delante)
HX, HB = GX - 30, GROUND + 3                             # pegado al cordón
# (va en su propia capa, ordenada por profundidad; ver más abajo)


for _ in range(3):                                                      # (consumo aleatorio de las farolas anteriores: no mueve el resto)
    random.choice([random.randrange(10, GX - 12), random.randrange(GX + GW + 8, W - 10)])


# ---------- vegetación
TREE_PAL = [(168, 184, 104), (130, 154, 80), (98, 126, 66), (70, 98, 58), (46, 70, 52), (28, 44, 40)]


def street_tree(height, seed, parts=False, y_min=0.0):
    """Plátano de vereda, a HR x. Copa de matas hechas hoja por hoja, con luz de arriba a la izquierda; tronco con volumen
    y la corteza en placas claras y oscuras de la especie. y_min: lo que queda más arriba (unidades) sale del cuadro y se omite."""
    rt = random.Random(seed); Ht = int(height * HR); Wt = int(Ht * .72) | 1; cxt = Wt / 2
    mir = -1 if rt.random() < .5 else 1
    jit = lambda v, a=.02: v + rt.uniform(-a, a)
    back = [(0, .27, .25, .19), (-.13, .44, .2, .14), (.13, .45, .2, .14)]                # (cx, cy, rx, ry) en fracciones de la altura
    front = []
    for cy0, half, n_ in ((.1, .07, 2), (.19, .15, 3), (.3, .21, 4), (.41, .25, 5), (.52, .25, 5), (.61, .2, 4)):
        for j_ in range(n_):
            fx = (-half + 2 * half * j_ / (n_ - 1)) + rt.uniform(-.025, .025)
            front.append((fx, cy0 + rt.uniform(-.025, .025), rt.uniform(.065, .1), rt.uniform(.05, .072)))
    CY, CR = .7, .82                                                                      # tronco libre largo
    place = lambda lst: [(cxt + mir * jit(x) * CR * Ht, jit(y) * CY * Ht, jit(rx, .015) * CR * Ht, jit(ry, .012) * CY * Ht) for x, y, rx, ry in lst]
    back, front = place(back), place(front)
    ramp = [tuple(int(v) for v in np.array([np.interp(q, range(6), [c[i] for c in TREE_PAL[::-1]]) for i in range(3)])) for q in np.linspace(0, 5, 10)]
    lit = []

    def leaf(d, x, y, s, a, c):
        ca, sa = np.cos(a), np.sin(a)
        d.polygon([(x + s * (u * ca - v * sa), y + s * (u * sa + v * ca)) for u, v in ((-1, 0), (-.2, -.52), (.35, -.4), (1, 0), (.3, .46), (-.3, .42))], fill=c)

    def foliage(clumps, darker=0.0, dens=1.0):
        im = Image.new("RGBA", (Wt, Ht), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        for cx_, cy_, rx_, ry_ in clumps:
            crown = (cy_ / Ht - .24) * .9 + (cx_ - cxt) / Wt * .5                         # volumen de la copa entera
            if cy_ + ry_ * 1.3 < y_min * HR:
                continue
            ring = [(cx_ + rx_ * q * np.cos(a), cy_ + ry_ * q * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 44) for q in [rt.uniform(.86, 1.04)]]
            d.polygon(ring, fill=ramp[1 if not darker else 0])
            ls = []
            for _ in range(int(rx_ * ry_ * np.pi / (HR * HR * .3) * dens)):
                a, q = rt.uniform(0, 2 * np.pi), rt.random() ** .5 * 1.1
                dx, dy = q * np.cos(a), q * np.sin(a)
                sh = dy * .55 - dx * .2 + crown + rt.gauss(0, .2) + darker + max(0, q - .85) * (1.2 if dy > 0 else -.3)
                ls.append((sh, cx_ + dx * rx_, cy_ + dy * ry_))
            for sh, x, y in sorted(ls, reverse=True):                                     # de la sombra a la luz
                i = int(np.clip(np.interp(sh, [-.75, 1.0], [9.4, 0]), 0, 9)); s = HR * rt.uniform(.5, .82); a = rt.uniform(-.5, 1.1) + (np.pi if rt.random() < .5 else 0)
                leaf(d, x, y, s, a, ramp[i])
                if 5 <= i <= 7 and not darker:
                    lit.append((x, y, s, a))
        out = np.asarray(im).copy(); out[:int(max(0, y_min) * HR)] = 0
        im = Image.fromarray(out, "RGBA"); im.info = dict(res=HR)
        return im

    # tronco: eje curvo, base que se abre en raíces, ramas que se meten en la copa
    K = 3; ti = Image.new("L", (Wt * K, Ht * K), 0); td = ImageDraw.Draw(ti)
    bx = cxt + mir * rt.uniform(-.02, .02) * Ht
    py = np.array([1.0, .82, .64, .44]) * Ht; px = np.array([bx, bx + mir * .022 * Ht, bx - mir * .012 * Ht, cxt + mir * .015 * Ht]); co = np.polyfit(py / Ht, px, 3)
    ys = np.linspace(.44, 1, 90) * Ht; xc = np.polyval(co, ys / Ht); w = np.interp(ys / Ht, [.44, .64, .82, .93, .975, 1], [.04, .046, .054, .062, .078, .106]) * Ht / 2
    wob = np.random.default_rng(seed + 5).normal(0, .0012 * Ht, (2, 90)); td.polygon([((x - a + q) * K, y * K) for x, y, a, q in zip(xc, ys, w, wob[0])] + [((x + a + q) * K, y * K) for x, y, a, q in list(zip(xc, ys, w, wob[1]))[::-1]], fill=255)
    for ex, ey, w0 in ((-.14, .42, .034), (.14, .43, .03), (.02, .3, .034), (-.07, .22, .024), (.08, .23, .022)):
        a, b = (px[3] * K, (py[3] + .02 * Ht) * K), ((cxt + mir * ex * .82 * Ht) * K, ey * Ht * K); mid = ((a[0] * .45 + b[0] * .55 + ex * 40 * K * mir), a[1] * .5 + b[1] * .5)
        limb(td, a, mid, w0 * Ht * K, w0 * .75 * Ht * K, 255); limb(td, mid, b, w0 * .75 * Ht * K, w0 * .4 * Ht * K, 255)
    m = np.asarray(ti.resize((Wt, Ht), Image.BOX)) > 127
    u = np.zeros((Ht, Wt)); span = np.zeros((Ht, Wt))
    for y in range(Ht):                                                                   # posición dentro de cada tramo macizo: cilindro
        e = np.flatnonzero(np.diff(np.r_[0, m[y].astype(int), 0]))
        for a, b in zip(e[::2], e[1::2]):
            u[y, a:b] = (np.arange(b - a) + .5) / (b - a); span[y, a:b] = b - a
    yy, xx = np.mgrid[0:Ht, 0:Wt]; q = lambda cx, cy, s: ground_noise((Ht, Wt), cx * HR, max(1, round(cy * HR)), seed * 10 + s)
    f1, f2, fine = q(1.5, 3.2, 1), q(.9, 1.7, 2), q(.3, .5, 3); fld = f1 * .62 + f2 * .38
    tone = np.array([(74, 70, 58), (104, 98, 82), (134, 126, 104), (164, 158, 130)], float)[np.digitize(fld, [.36, .5, .66])]
    plate = np.zeros((Ht, Wt), bool); dig = np.digitize(fld, [.36, .5, .66]); plate[1:] |= dig[1:] != dig[:-1]; plate[:, 1:] |= dig[:, 1:] != dig[:, :-1]
    light = np.interp(u, [0, .06, .2, .36, .62, .86, .95, 1], [.62, 1.0, 1.34, 1.16, .82, .5, .46, .58]) * (.9 + .2 * fine)
    light = light * np.interp(yy / Ht, [.4, .47, .56, .9, 1], [.42, .55, 1, .98, .7])      # sombra de la copa arriba, humedad abajo
    rgb = tone * light[..., None]; rgb[plate] *= .7
    for s in (.24, .47, .7):                                                              # pliegues entre raíces
        r_ = np.abs(u - s - .05 * np.sin(yy / Ht * 60 + s * 9)) * span < np.interp(yy / Ht, [.9, 1], [0, HR * .34]); rgb[r_ & m] *= .55
    kx, ky = np.polyval(co, .72) + mir * .006 * Ht, .72 * Ht; kr = np.hypot((xx - kx) / (.011 * Ht), (yy - ky) / (.016 * Ht))      # nudo de una rama podada
    rgb[(kr < 1.35) & m] *= 1.18; rgb[(kr < 1) & m] *= .62; rgb[(kr < .55) & m] *= .6
    al = m & (yy >= y_min * HR); out = np.zeros((Ht, Wt, 4), np.uint8); out[..., :3] = posterize(np.clip(np.where(m[..., None], rgb, rgb[m].mean(0)), 0, 255), 40, 4); out[..., 3] = al * 255
    trunk = Image.fromarray(out, "RGBA"); trunk.info = dict(res=HR)
    bk, fr = foliage(back, .5, .7), foliage(front)
    if parts:                                                                             # hojas que se dan vuelta, por separado
        fl = []
        for _ in range(2):
            im = Image.new("RGBA", (Wt, Ht), (0, 0, 0, 0)); d = ImageDraw.Draw(im); vis = [t for t in lit if t[1] > (y_min + 1) * HR]
            for x, y, s, a in rt.sample(vis, min(len(vis), 130)):
                leaf(d, x, y, s, a + .6, ramp[9])
            q_ = np.asarray(im).copy(); q_[np.asarray(fr)[..., 3] == 0] = 0; im = Image.fromarray(q_, "RGBA"); im.info = dict(res=HR); fl.append(im)
        return trunk, (bk, fr), fl[0], fl[1], (px[3], py[3])
    a = np.asarray(bk).copy()
    for lay in (trunk, fr):
        l_ = np.asarray(lay); k_ = l_[..., 3] > 0; a[k_] = l_[k_]
    im = Image.fromarray(a, "RGBA"); im.info = dict(res=HR)
    return im


def planter(width, seed):
    """Copón de piedra con un boj recortado, a los lados de las entradas monumentales. Dibujado a BS x."""
    K = 3; k = BS * K; h = width * 1.45; im = Image.new("RGBA", (int(width * k), int(h * k)), (0, 0, 0, 0)); d = ImageDraw.Draw(im); r = random.Random(seed)
    P = lambda pts: [(x * width * k, y * h * k) for x, y in pts]
    for _ in range(420):                                 # de la sombra a la luz
        t = _ / 420; a, q = r.uniform(0, 6.3), r.random() ** .5; x, y = .5 + .4 * q * np.cos(a) - .05 * t, .3 + .27 * q * np.sin(a) - .05 * t
        c = np.array([38, 56, 42]) * (1 - t) + np.array([112, 138, 78]) * t * (1.1 - .8 * y); s = .035; d.ellipse(P([(x - s, y - s * .6)])[0] + P([(x + s, y + s * .6)])[0], fill=tuple(int(max(0, v)) for v in c))
    for i in range(24):                                  # volumen por franjas verticales
        u0, u1 = i / 24, (i + 1) / 24; g = np.interp(u0, [0, .12, .3, .6, .9, 1], [.78, 1.08, 1.12, .92, .6, .54]); c = lambda q: tuple(int(v * g * q) for v in (206, 201, 187)) + (255,)
        for y0, y1, w0, w1, q in ((.5, .555, .96, .96, 1.08), (.555, .585, .84, .84, .74), (.585, .84, .82, .5, .98), (.84, .88, .44, .44, .8), (.88, .93, .62, .62, 1.05), (.93, 1, .74, .74, .94)):
            d.polygon(P([(.5 + (u0 - .5) * w0, y0), (.5 + (u1 - .5) * w0, y0), (.5 + (u1 - .5) * w1, y1), (.5 + (u0 - .5) * w1, y1)]), fill=c(q))
    return _finish(im, im.width // K, im.height // K)


def window_cat():
    """Gato negro sentado de frente en un alféizar."""
    K = 4; k = BS * K; im = Image.new("RGBA", (int(4.6 * k), int(5.4 * k)), (0, 0, 0, 0)); d = ImageDraw.Draw(im); blk, hi = (17, 18, 20), (58, 56, 54)
    P = lambda pts: [(x * k, y * k) for x, y in pts]; E = lambda x, y, a, b, c: d.ellipse(P([(x - a, y - b)])[0] + P([(x + a, y + b)])[0], fill=c)
    d.polygon(_smooth(P([(1.5, 2), (2.7, 2), (3.4, 3.8), (3.3, 5.35), (.9, 5.35), (.8, 3.8)]), 6), fill=blk); E(2.1, 1.45, 1.02, .88, blk); d.polygon(P([(1.15, 1.2), (1.2, .05), (1.95, .72)]), fill=blk); d.polygon(P([(3.05, 1.2), (3, .05), (2.25, .72)]), fill=blk)
    d.line(P(_smooth([(3.1, 5.1), (4.1, 5), (4.2, 4.2), (4.1, 5.1)], 5)), fill=blk, width=int(.42 * k)); d.line(P([(1.1, 1.1), (1.05, 1.8), (.98, 3.8)]), fill=hi, width=int(.13 * k)); d.line(P([(2.1, 3.7), (2.1, 5.3)]), fill=(40, 40, 42), width=int(.1 * k))
    for x in (1.7, 2.5):
        E(x, 1.45, .2, .15, (176, 206, 112))
    return _finish(im, im.width // K, im.height // K)


def bake(im, x0, base_y):
    """Pega un sprite (a BS x) en el tile: x0 y base_y lógicos; la última fila cae en la fila lógica base_y."""
    a_ = np.asarray(im, dtype=float)
    ys_, xs_ = np.nonzero(a_[..., 3] > 0)
    ty, tx = ys_ + int(round(base_y * BS + BS - im.height)), (xs_ + int(round(x0 * BS))) % (TW * BS)
    ok = (ty >= 0) & (ty < near.shape[0])
    near[ty[ok], tx[ok], :3] = a_[ys_[ok], xs_[ok], :3]
    near[ty[ok], tx[ok], 3] = 255


FAR_TREE_H = 66                                              # ~5 m a la distancia de la vereda de enfrente
for bi_ in (0, 5):                                           # macetones a los lados de las entradas monumentales
    bx_, bw_ = blds[bi_][0], blds[bi_][1]
    for side_ in (-1, 1):
        pl = planter(7, 70 + bi_ * 2 + side_)
        bake(pl, bx_ + bw_ / 2 + side_ * 23 - lw(pl) / 2, AVE_TOP + 1)
for bay_ in (0, 1):                                          # déjà vu: el mismo gato en dos ventanas iguales
    bake(window_cat(), blds[4][0] + (blds[4][1] % 40) / 2 + bay_ * BAY + 6.6, AVE_TOP - G_FLOOR - 7)
OUR_TREES = (24, 458, 612)                                  # (los canteros van en la capa del árbol)

near[sl(0, 14), :, 3] = 0                                  # (queda fuera del cuadro)
near_rgb = posterize(np.clip(near[..., :3], 0, 255), 236, 4)
tile = tile_image(Image.fromarray(np.dstack([near_rgb, near[..., 3]]).astype(np.uint8), "RGBA"), 0, AVE_TOP + 4, "tileA")
# fase del tile: al congelar, la senda queda justo debajo de Claude y Lucas (x ≈ 93..185)
TILE0 = 93 - GX - NEAR_SPEED * F0
body.append(f'<g style="{track(TILE0, NEAR_SPEED, TW, 0, 0)}">{tile}{tile_image(paint_avenue(), AVE_TOP + 4, GROUND - AVE_TOP - 4, "roadA")}</g>')

# Pantalla LED de Coca-Cola (como las de Times Square): piezas "fotográficas" vistas a través de la trama de LEDs
COKE_RED = (214, 14, 28)
LPX, LSS = 3, 5                                          # LEDs por píxel lógico y supermuestreo del dibujo


def _pen(d, pts, k, wmin, wmax, col, ang=-1.05):
    """Trazo caligráfico: el ancho depende de la dirección, como con una plumilla."""
    pts = np.array(pts, float); q = [pts[0]]
    for a_, b_ in zip(pts[:-1], pts[1:]):
        n = max(1, int(np.hypot(*(b_ - a_)) / .35 * 1)); q += [a_ + (b_ - a_) * (i + 1) / n for i in range(n)]
    q = np.array(q); dq = np.gradient(q, axis=0); th = np.arctan2(dq[:, 1], dq[:, 0])
    w = wmin + (wmax - wmin) * np.abs(np.sin(th - ang)) ** 2.2
    w = np.convolve(np.pad(w, 4, mode="edge"), np.ones(9) / 9, "valid")
    for (x, y), r in zip(q, w / 2):
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)


def coke_wordmark(size, x0, base, xh, col, tail=True):
    """Logotipo en cursiva spenceriana dibujado a pluma. xh: alto de la minúscula. Devuelve (capa RGBA, ancho)."""
    lay = Image.new("RGBA", size, (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    sl_ = .36
    pen = {"x": 0.0}
    T_ = lambda pts: [(x0 + (pen["x"] + x + y * sl_) * xh, base - y * xh) for x, y in pts]
    arc = lambda cx, cy, rx, ry, a0, a1, n=40: [(cx + rx * np.cos(t), cy + ry * np.sin(t)) for t in np.radians(np.linspace(a0, a1, n))]
    s_ = lambda pts, a_=.09, b_=.34: _pen(d, T_(pts), 1, a_ * xh, b_ * xh, col)

    def cap(second):
        s_(arc(.98, 1.02, .82, 1.06, 62, 318), .1, .46)
        s_(_smooth_open([(1.36, 1.96), (1.62, 1.72), (1.58, 1.36), (1.34, 1.3), (1.24, 1.5), (1.36, 1.68)]), .08, .26)   # rulo del remate
        if second:                                                   # el vuelo de la segunda C pasa por encima de "ola"
            s_(_smooth_open([(.55, 1.9), (1.0, 2.34), (1.9, 2.4), (2.9, 2.12), (3.7, 2.02), (4.4, 2.2)]), .07, .24)
        elif tail:                                                   # la cola de la primera pasa por debajo de "oca"
            s_(_smooth_open([(.62, -.02), (.3, -.34), (.7, -.62), (1.6, -.5), (2.8, -.36), (4.2, -.5), (5.4, -.42), (6.3, -.12)]), .07, .3)
        pen["x"] += 1.62

    def o():
        s_(arc(.42, .5, .35, .47, 80, 440), .1, .32); s_(_smooth_open([(.5, .96), (.66, .8), (.98, .86)]), .07, .14); pen["x"] += .98

    def c():
        s_(arc(.42, .5, .35, .47, 50, 318), .1, .32); s_([(.62, .84), (.66, .72)], .16, .22); s_(_smooth_open([(.68, .2), (.86, .34), (1.0, .6)]), .06, .12); pen["x"] += .92

    def a():
        s_(arc(.4, .48, .34, .46, 60, 420), .1, .3); s_([(.76, .96), (.74, .2)], .14, .3); s_(_smooth_open([(.74, .22), (.84, .02), (1.0, .14), (1.12, .4)]), .07, .16); pen["x"] += 1.08

    def l():
        s_(_smooth_open([(-.04, .3), (.3, .9), (.5, 1.6), (.42, 2.0), (.24, 1.86), (.18, 1.2), (.18, .3), (.28, .02), (.46, .12), (.6, .42)]), .08, .3); pen["x"] += .56
    cap(False); o(); c(); a()
    s_([(.02, .52), (.42, .52)], .22, .26); pen["x"] += .5
    cap(True); o(); l(); a()
    return lay, pen["x"] * xh


def _smooth_open(pts, n=8):
    """Catmull-Rom abierta."""
    p = [pts[0]] + list(pts) + [pts[-1]]; out = []
    for i in range(1, len(p) - 2):
        a, b, c, e = (np.array(q, float) for q in p[i - 1:i + 3])
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(tuple(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3)))
    return out + [tuple(pts[-1])]


def coke_bottle(hp):
    """Botella de vidrio contorneada de hp píxeles de alto: refracción, estrías, etiqueta, gotas y chapita."""
    wp = int(hp * .36); yy_, xx_ = np.mgrid[0:hp, 0:wp]
    v = (yy_ + .5) / hp; x = (xx_ + .5 - wp / 2) / hp
    half = np.interp(v, [0, .045, .05, .075, .08, .2, .3, .4, .47, .54, .6, .66, .74, .84, .92, .97, 1],
                     [.047, .049, .042, .042, .038, .046, .072, .112, .135, .138, .13, .117, .126, .139, .137, .124, .112])
    u = x / half; ins = np.abs(u) < 1
    liquid = v > .15
    base = np.where(liquid[..., None], np.array([44, 15, 9.]), np.array([96, 112, 98.]))
    edge = np.clip(np.abs(u) - .55, 0, 1) / .45
    c = base + (np.array([150, 62, 26.]) - base) * (edge ** 1.6 * .75)[..., None]                 # el borde deja pasar luz: ámbar
    ribs = np.where((v > .2) & (v < .46) | (v > .63) & (v < .95), np.cos(np.arcsin(np.clip(u, -1, 1)) * 11), 0)
    c = c * (1 + .3 * ribs[..., None]) + 10 * np.clip(ribs, 0, 1)[..., None]
    spec = np.exp(-((u + .52) / .11) ** 2) * .85 + np.exp(-((u - .66) / .07) ** 2) * .4
    spec = spec * np.clip((v - .06) * 12, 0, 1) * (.55 + .45 * np.sin(v * 9 + 1) ** 2)
    c = c + (np.array([255, 246, 236.]) - c) * np.clip(spec, 0, .9)[..., None]
    c = np.where((np.abs(v - .15) < .006)[..., None], np.array([190, 120, 74.]), c)                 # menisco
    cap_ = v < .052
    crimp = .62 + .38 * np.cos(u * 14)
    c = np.where(cap_[..., None], np.array([204, 30, 38.]) * (crimp * np.interp(u, [-1, -.4, 1], [.9, 1.35, .5]))[..., None], c)
    r = random.Random(12)                                                                          # gotas de condensación
    for _ in range(64):
        gx, gy, gr = r.uniform(-.13, .13), r.uniform(.17, .97), r.uniform(.004, .0105)
        dd = np.hypot(x - gx, v - gy) / gr
        m = dd < 1
        if .5 < gy < .63:                                                                          # la etiqueta queda limpia
            continue
        c[m] = c[m] * .72 + np.array([255, 206, 176.]) * .2
        c[(np.hypot(x - gx + gr * .35, v - gy + gr * .35) / gr < .45)] = (255, 250, 244)
    im = Image.fromarray(np.dstack([np.clip(c, 0, 255), ins * 255.]).astype(np.uint8), "RGBA")
    lab, lw_ = coke_wordmark(im.size, wp * .5 - hp * .15, int(hp * .592), hp * .0315, (246, 244, 238), tail=False)      # marca en el vidrio
    a_ = np.asarray(lab).copy(); a_[..., 3] = (a_[..., 3] * ins).astype(np.uint8)
    im.alpha_composite(Image.fromarray(a_, "RGBA"))
    return im


def ice(d, x, y, s, rot, r):
    """Cubo de hielo facetado."""
    pts = [(x + s * np.cos(rot + i * np.pi / 3) * (1 if i % 2 else 1.1), y + s * .92 * np.sin(rot + i * np.pi / 3)) for i in range(6)]
    tones = [(150, 178, 192), (214, 232, 238), (238, 248, 250), (182, 206, 216), (126, 152, 168), (166, 192, 204)]
    for i in range(6):
        d.polygon([(x, y), pts[i], pts[(i + 1) % 6]], fill=tones[i])
    d.line(pts + pts[:1], fill=(244, 252, 255), width=max(1, int(s * .07))); d.line([pts[0], (x, y), pts[2]], fill=(250, 255, 255), width=max(1, int(s * .05))); d.line([(x, y), pts[4]], fill=(104, 130, 148), width=max(1, int(s * .05)))


def coke_frame(k):
    """0: marca con cinta | 1: botella en hielo y marca | 2: en negativo, marca roja sobre claro entre dos botellas."""
    w_, h_ = (LED_U1 - LED_U0) * LPX * LSS, (LED_V1 - LED_V0) * LPX * LSS
    yy_, xx_ = np.mgrid[0:h_, 0:w_]
    r = random.Random(40 + k)
    fx, fy = (.5, .42) if k != 1 else (.24, .45)
    g = np.clip(1 - np.hypot((xx_ / w_ - fx) * 1.25, (yy_ / h_ - fy) * .95), 0, 1)[..., None]
    if k < 2:
        bg = np.array([104, 2, 12.]) * (1 - g) + np.array([238, 28, 38.]) * g
    else:
        bg = np.array([150, 160, 164.]) * (1 - g) + np.array([248, 248, 244.]) * g
    im = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    white = (250, 248, 242, 255)

    def ribbon(y0, amp, th, ph, cols):
        """Cinta dinámica: dos bandas que se cruzan y se afinan."""
        lay = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(lay); xs = np.linspace(-10, w_ + 10, 160)
        t = xs / w_
        c1 = y0 + amp * np.sin(2 * np.pi * (t * .82 + ph)); e1 = th * (.25 + .75 * np.sin(np.pi * np.clip(t, 0, 1)) ** 1.2)
        d.polygon(list(zip(xs, c1 - e1)) + list(zip(xs, c1 + e1))[::-1], fill=cols[0])
        c2 = c1 + e1 * 1.5 + th * .25 * np.cos(2 * np.pi * t); e2 = e1 * .26
        d.polygon(list(zip(xs, c2 - e2)) + list(zip(xs, c2 + e2))[::-1], fill=cols[1])
        im.alpha_composite(lay)

    def mark(xc, base, xh, col, shadow):
        _, wd = coke_wordmark((4, 4), 0, 0, xh, col)
        for off, c_ in ((xh * .09, shadow), (0, col)):
            im.alpha_composite(coke_wordmark(im.size, xc - wd / 2 - xh * .25 + off, base + off, xh, c_)[0])
    if k == 0:
        ribbon(h_ * .84, h_ * .09, h_ * .075, .06, (white, (255, 190, 190, 150)))
        mark(w_ * .5, h_ * .6, w_ * .083, white, (96, 0, 10, 170))
    elif k == 1:
        ribbon(h_ * .8, h_ * .1, h_ * .06, .3, ((255, 240, 236, 235), (255, 170, 170, 130)))
        d = ImageDraw.Draw(im)
        for _ in range(70):                                          # gas: burbujas finas alrededor de la botella
            x, y, q = r.gauss(.22, .13) * w_, r.uniform(.03, .9) * h_, r.uniform(.004, .014) * h_
            d.ellipse([x - q, y - q, x + q, y + q], fill=(255, 176, 168, 255)); d.ellipse([x - q * .6, y - q * .6, x, y], fill=(255, 240, 234, 255))
        b = coke_bottle(int(h_ * 1.42)).rotate(-11, expand=True, resample=Image.BICUBIC)
        im.alpha_composite(b, (int(w_ * .03), int(h_ * .02)))
        d = ImageDraw.Draw(im)
        for x, y, s_ in ((.03, 1.0, .19), (.135, 1.02, .17), (.23, .98, .2), (.33, 1.03, .17), (.41, 1.0, .13), (.085, .87, .11), (.285, .86, .1)):
            ice(d, x * w_, y * h_, s_ * h_, r.uniform(0, 1), r)
        mark(w_ * .665, h_ * .53, w_ * .057, white, (96, 0, 10, 170))
    else:
        ribbon(h_ * .86, h_ * .07, h_ * .06, .1, ((206, 16, 30, 255), (226, 120, 124, 200)))
        b = coke_bottle(int(h_ * .97))
        for x in (.085, .915):
            sh_l = Image.new("RGBA", im.size, (0, 0, 0, 0)); ImageDraw.Draw(sh_l).ellipse([w_ * x - h_ * .19, h_ * .92, w_ * x + h_ * .28, h_ * 1.0], fill=(60, 30, 34, 130)); im.alpha_composite(sh_l)
            im.alpha_composite(b, (int(w_ * x - b.width / 2), int(h_ * .015)))
        mark(w_ * .49, h_ * .6, w_ * .066, (206, 12, 26, 255), (120, 130, 136, 150))
    return im.convert("RGB").resize(((LED_U1 - LED_U0) * LPX, (LED_V1 - LED_V0) * LPX), Image.BOX)


def led(img):
    """Trama de la pantalla: cada LED ocupa 2 x 2 píxeles, con la junta un poco más oscura."""
    a = np.repeat(np.repeat(np.asarray(img, dtype=float), 2, 0), 2, 1)
    m = np.tile(np.array([[1.06, .9], [.9, .74]]), img.size[::-1])[..., None]
    out = Image.fromarray(np.clip(a * m, 0, 255).astype(np.uint8), "RGB").quantize(160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB")
    out.info = dict(grade="led")                         # la pantalla emite luz: no se apaga con el día nublado
    return out


led_b = next(b for i_, b in enumerate(blds) if i_ == 1)
lx0, ly0 = led_b[0] + LED_U0, AVE_TOP - LED_V1
led_w, led_h = LED_U1 - LED_U0, LED_V1 - LED_V0
frames_led = [led(coke_frame(k)) for k in range(3)]
LCYC = 12.0
LED_T = [(0, 4.2), (4.2, 8.4), (8.4, 12.0)]               # tramo de cada pieza; se funden una en la otra
led_imgs = []
for k, (t0, t1) in enumerate(LED_T):
    kk = nid("led")
    a0, a1, fd = t0 / LCYC * 100, t1 / LCYC * 100, 4.5
    # la que entra aparece por encima de la anterior, que se apaga recién cuando quedó tapada
    if k == 0:
        kf_ = f"0%,{a1 + fd:.1f}%{{opacity:1}}{a1 + fd + .01:.2f}%,{100 - .02:.2f}%{{opacity:0}}100%{{opacity:1}}"
    elif k == 1:
        kf_ = f"0%,{a0:.1f}%{{opacity:0}}{a0 + fd:.1f}%,{a1 + fd:.1f}%{{opacity:1}}{a1 + fd + .01:.2f}%,100%{{opacity:0}}"
    else:
        kf_ = f"0%,{a0:.1f}%{{opacity:0}}{a0 + fd:.1f}%,{100 - fd:.1f}%{{opacity:1}}100%{{opacity:0}}"
    if k == 0:                                            # vuelve a prenderse debajo de la última antes del cierre
        kf_ = kf_.replace(f"{100 - .02:.2f}%{{opacity:0}}", f"{100 - fd - .02:.2f}%{{opacity:0}}{100 - fd:.2f}%{{opacity:1}}")
    css.append(f"@keyframes {kk}{{{kf_}}}")
    defs.append(f'<image id="ledp{k}" x="{lx0}" y="{ly0}" width="{led_w}" height="{led_h}" preserveAspectRatio="none" href="{png_uri(frames_led[k])}"/>')
    led_imgs.append(f'<use href="#ledp{k}" opacity="{1 if k == 0 else 0}" style="animation:{kk} {LCYC}s infinite linear"/>')
css.append("")                                            # (mismo largo de css que antes: de él dependen los desfasajes)
css.append("@keyframes ledscan{0%{transform:translateY(0)}100%{transform:translateY(22px)}}")
scan = (f'<clipPath id="ledclip"><rect x="{lx0}" y="{ly0}" width="{led_w}" height="{led_h}"/></clipPath>')
defs.append(scan)
defs.append('<radialGradient id="ledg"><stop offset=".3" stop-color="#b8443c" stop-opacity=".3"/>'
            '<stop offset="1" stop-color="#b8443c" stop-opacity="0"/></radialGradient>')
glow = (f'<ellipse cx="{lx0 + led_w / 2}" cy="{ly0 + led_h / 2}" rx="{led_w * .8}" ry="{led_h * 1.2}" fill="url(#ledg)"/>')
# brillo que recorre la pieza y burbujas que suben mientras se ve la botella
defs.append('<linearGradient id="ledsh"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset=".5" stop-color="#fff" stop-opacity=".34"/>'
            '<stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>')
WHEEL_CSS.append("@keyframes ledshine{0%,8%{transform:translateX(-24px)}24%,100%{transform:translateX(84px)}}"
                 f"@keyframes ledbub{{0%,{LED_T[1][0] / LCYC * 100:.1f}%{{opacity:0}}{LED_T[1][0] / LCYC * 100 + 5:.1f}%,{LED_T[1][1] / LCYC * 100:.1f}%{{opacity:1}}{LED_T[1][1] / LCYC * 100 + 4:.1f}%,100%{{opacity:0}}}}"
                 "@keyframes ledrise{0%{transform:translateY(0)}100%{transform:translateY(-22px)}}")
r_bu = random.Random(86); bub = ""
for _ in range(16):
    bx_, d_ = r_bu.uniform(1.5, 24), r_bu.uniform(1.8, 3.6)
    bub += (f'<circle cx="{lx0 + bx_:.1f}" cy="{ly0 + led_h + 1}" r="{r_bu.uniform(.16, .42):.2f}" fill="#ffd9cf" opacity="{r_bu.uniform(.5, .9):.2f}" '
            f'style="animation:ledrise {d_:.2f}s -{r_bu.uniform(0, d_):.2f}s infinite linear"/>')
led_layer = (f'<g style="animation:walkvis {T}s infinite linear">{glow}{"".join(led_imgs)}'
             f'<g clip-path="url(#ledclip)"><g opacity="0" style="animation:ledbub {LCYC}s infinite linear">{bub}</g>'
             f'<path d="M{lx0} {ly0 + led_h}l6 -{led_h}h9l-6 {led_h}z" fill="url(#ledsh)" style="animation:ledshine {LCYC / 3:.0f}s infinite ease-in-out"/>'
             f'<rect x="{lx0}" y="{ly0 - 3}" width="{led_w}" height="2" fill="#fff" opacity=".06" '
             f'style="animation:ledscan 2.2s infinite linear"/></g></g>'
             f'<g opacity="0" style="animation:frzvis {T}s infinite linear"><use href="#ledp0"/></g>')
# televisores de la vidriera: el código cae y la estática parpadea
defs.append('<clipPath id="tvclip">' + "".join(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w_:.2f}" height="{h:.2f}"/>' for x, y, w_, h in tv_spots) + "</clipPath>")
WHEEL_CSS.append("@keyframes tvfall{0%{transform:translateY(-5px)}100%{transform:translateY(6px)}}"
                 "@keyframes tvflick{0%,100%{opacity:.05}20%{opacity:.3}45%{opacity:.1}60%{opacity:.36}80%{opacity:.16}}")
r_tv = random.Random(303); tv_parts = []
for k_, (x, y, w_, h) in enumerate(tv_spots):
    if k_ % 3 == 0:
        tv_parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w_:.2f}" height="{h:.2f}" fill="#a9d8bd" style="animation:tvflick {r_tv.uniform(.7, 1.6):.2f}s infinite steps(5)"/>')
    for _ in range(2):
        cx_ = x + r_tv.uniform(.3, w_ - .8); d_ = r_tv.uniform(1.6, 3.4)
        tv_parts.append(f'<path d="M{cx_:.2f} {y:.2f}v1.6" stroke="#8fe0ad" stroke-width=".4" stroke-dasharray=".4 .2" '
                        f'style="animation:tvfall {d_:.2f}s -{r_tv.uniform(0, d_):.2f}s infinite linear"/>')
led_layer += f'<g clip-path="url(#tvclip)">{"".join(tv_parts)}</g>'
led_layer = "".join(f'<g transform="translate({off} 0)">{led_layer}</g>' for off in (0, -TW))
tile_track = track(TILE0, NEAR_SPEED, TW, 0, 0)
body.append(f'<g style="{tile_track}">{led_layer}</g>')

# Vereda con perspectiva: cada fila del suelo se escala por f(y) = (y - horizonte) / (cordón - horizonte)
# alrededor del centro de la pantalla y se desplaza f(y) veces más rápido (paralaje). Así las juntas y
# la senda fugan hacia el centro y se abren hacia abajo, como si la vereda siguiera bajo el cuadro.
# El ciclo cierra igual: en cada fila el desplazamiento por vuelta es exactamente un tile escalado.
band_id = nid("band")
defs.append(f'<g id="{band_id}">{tile_image(paint_sidewalk(), GROUND, BAND_H, "bandA")}</g>')
band_rows = []
n_css = len(css)
for r_ in range(BAND_H * BAND_ROWS):                      # en tercios de unidad: las diagonales no se escalonan
    y_r = GROUND + r_ / BAND_ROWS
    f_r = (y_r + .5 / BAND_ROWS - HORIZON) / (GROUND + .5 - HORIZON)
    cid = nid("br")
    defs.append(f'<clipPath id="{cid}"><rect x="-{TW}" y="{y_r:.3f}" width="{3 * TW}" height="{1 / BAND_ROWS + .02:.3f}"/></clipPath>')
    band_rows.append(f'<g clip-path="url(#{cid})"><g transform="translate({W / 2 * (1 - f_r):.3f} 0) scale({f_r:.4f} 1)">'
                     f'<g style="{track(TILE0, NEAR_SPEED, TW, 0, 0)}"><use href="#{band_id}"/>'
                     f'<use href="#{band_id}" x="{TW}"/></g></g></g>')
while len(css) > n_css + H - GROUND:                      # las filas de más van aparte: no mueven los desfasajes ligados a len(css)
    WHEEL_CSS.append(css.pop())
body.append("".join(band_rows))

# ============================================================ figuras (dibujadas con PIL)
SKIN = [(232, 196, 166), (200, 150, 116), (160, 112, 82), (110, 76, 56), (240, 210, 186)]
HAIR = [(30, 24, 20), (70, 50, 32), (110, 84, 56), (150, 140, 130), (20, 18, 18)]
SUIT = [(58, 64, 62), (44, 50, 60), (84, 80, 72), (70, 76, 70), (36, 40, 40), (96, 98, 92)]


GAIT_N = 8                                               # cuadros por ciclo de marcha
GAIT_K = .5                                              # flexión máxima de rodilla en el balanceo (rad)


def gait_legs(phase, legL, A):
    """Ángulos de las dos piernas en la fase dada (0..1). Devuelve [(muslo, rodilla), ...] y la extensión vertical."""
    legs = []
    for i in (0, 1):
        a_ = 2 * np.pi * (phase + i / 2)
        th = A * np.sin(a_)                              # adelante = positivo
        kap = GAIT_K * max(0.0, np.cos(a_ + np.pi / 4)) ** 1.6   # flexiona al despegar y se estira al apoyar
        legs.append((th, kap))
    return legs


# ============================================================ cabezas de perfil (a S x)
def _mix(a, b, t):
    return tuple(int(round(a_ * (1 - t) + b_ * t)) for a_, b_ in zip(a[:3], b[:3]))


def _sh(c, k, add=0):
    return tuple(int(max(0, min(255, v * k + add))) for v in c[:3])


def paste_patch(im, patch, x0, y0):
    """alpha_composite que acepta posiciones negativas (recorta el parche)."""
    cx0, cy0 = max(0, -x0), max(0, -y0)
    if cx0 >= patch.width or cy0 >= patch.height:
        return
    pc = patch.crop((cx0, cy0, patch.width, patch.height))
    tx, ty = x0 + cx0, y0 + cy0
    if tx >= im.width or ty >= im.height:
        return
    pc = pc.crop((0, 0, min(pc.width, im.width - tx), min(pc.height, im.height - ty)))
    im.alpha_composite(pc, (tx, ty))



def frozen(im):
    """Versión congelada. Desde que el congelado funde todo a negro (y sólo quedan Claude y Lucas), estas
    siluetas quedan tapadas: devuelve una imagen vacía, que image() omite, para no sumar peso al SVG."""
    return Image.new("RGBA", (1, 1), (0, 0, 0, 0))


def frozen_green(im):
    """(Versión anterior) silueta de código verde."""
    a = np.asarray(im, dtype=float)
    lum = (a[..., :3] @ np.array([.3, .59, .11])) / 255
    out = np.zeros_like(a)
    out[..., 0] = 10 + lum * 40
    out[..., 1] = 70 + lum * 170
    out[..., 2] = 30 + lum * 60
    alpha = a[..., 3] > 0
    edge = alpha & ~(np.roll(alpha, 1, 1) & np.roll(alpha, -1, 1) & np.roll(alpha, 1, 0) & np.roll(alpha, -1, 0))
    out[edge, :3] = (150, 255, 170)
    scan = (np.arange(a.shape[0]) % 2 == 0)[:, None]
    out[..., :3] *= np.where(scan, 1, .7)[..., None]
    out[..., 3] = alpha * 235
    return Image.fromarray(out.astype(np.uint8), "RGBA")


css.append("@keyframes fa{0%,49.9%{opacity:1}50%,100%{opacity:0}}@keyframes fb{0%,49.9%{opacity:0}50%,100%{opacity:1}}")
WALK_VIS = window(0, T, "walkvis")  # se reemplaza abajo
css.pop()
css.append(f"@keyframes walkvis{{0%,{pct(F0) - .001:.3f}%{{opacity:1}}{pct(F0):.3f}%,100%{{opacity:0}}}}")
WALK_VIS = f"animation:walkvis {T}s infinite linear"
FRZ_VIS = window(F0, F1, "frzvis")


for i_ in range(GAIT_N):
    a0_, a1_ = i_ / GAIT_N * 100, (i_ + 1) / GAIT_N * 100
    css.append(f"@keyframes wk{i_}{{0%,100%{{opacity:0}}{a0_:.2f}%,{a1_ - .01:.2f}%{{opacity:1}}{a1_:.2f}%{{opacity:0}}}}"
               if i_ else f"@keyframes wk0{{0%,{a1_ - .01:.2f}%{{opacity:1}}{a1_:.2f}%,100%{{opacity:0}}}}")


def gait_params(h, world_speed, cadence=1.1, amax=.42):
    """Amplitud de cadera y duración del ciclo para que el pie de apoyo no patine.

    world_speed en px/s a la escala de la figura. Ciclo = dos pasos; paso = 2 * pierna * sin(A).
    """
    legL = (h - 1 - .6 * h / 24) - 12.5 * h / 24
    step = max(1e-3, abs(world_speed)) * cadence / 2
    A = float(np.clip(np.arcsin(min(.99, step / (2 * legL))), .12, amax))
    cyc = 2 * (2 * legL * np.sin(A)) / max(1e-3, abs(world_speed))
    return A, float(np.clip(cyc, .7, 2.2))


def walk_frames(fn, A):
    return [fn(i / GAIT_N, A) for i in range(GAIT_N)]


def sprite_group(frames, ox, oy, step=.5, freeze_img=None, flip=False, delay=None):
    """frames: cuadros de marcha (2 heredados o GAIT_N); freeze_img: cuadro durante el congelado."""
    fx = f' transform="translate({fnum(2 * ox + lw(frames[0]))} 0) scale(-1 1)"' if flip else ""
    if len(frames) == 2:
        a, b = frames
        walk = (f'<g style="animation:fa {step}s infinite steps(1)">{image(a, ox, oy)}</g>'
                f'<g style="animation:fb {step}s infinite steps(1)">{image(b, ox, oy)}</g>')
    else:
        dl = -random.Random(len(css)).uniform(0, step) if delay is None else delay
        walk = "".join(f'<g opacity="{1 if i == 0 else 0}" style="animation:wk{i} {step:.3f}s {dl:.3f}s infinite steps(1)">'
                       f'{image(f, ox, oy)}</g>' for i, f in enumerate(frames))
    s = f'<g style="{WALK_VIS}">{walk}</g>'
    if freeze_img is not None:
        s += f'<g opacity="0" style="{FRZ_VIS}">{image(freeze_img, ox, oy)}</g>'
    return f'<g{fx}>{s}</g>'


# (la antigua capa verde del congelado se reemplazó por el fundido a negro con lluvia de código, más abajo;
#  esta lluvia vieja se sigue generando sin dibujarse para no alterar la secuencia aleatoria de la escena)
GLYPHS = [c for c in MINI if c not in " .,'"]
rain = []
for cx_ in range(2, W, 7):
    if random.random() < .35:
        continue
    n = random.randint(6, 14)
    px_head, px_body = set(), set()
    for j in range(n):
        g = mini_px(random.choice(GLYPHS), cx_, j * 6)
        (px_head if j == n - 1 else px_body).update(g)
    dur, dl = random.uniform(2.2, 4.5), -random.uniform(0, 4)
    k = nid("cr")
    css.append(f"@keyframes {k}{{from{{transform:translateY({-n * 6}px)}}to{{transform:translateY({H}px)}}}}")
    rain.append(f'<g style="animation:{k} {dur:.2f}s {dl:.2f}s infinite linear">'
                f'<g fill="#1f8a44" opacity="{random.uniform(.35, .7):.2f}">{runs(px_body)}</g>'
                f'<g fill="#b8ffc8">{runs(px_head)}</g></g>')
rain = None

# ============================================================ tránsito sobre la avenida
# ============================================================ arquetipos de la multitud
DENIM = [(54, 70, 104), (70, 86, 118), (40, 48, 70)]
TEE = [(196, 60, 52), (214, 170, 70), (60, 120, 118), (226, 226, 218), (90, 110, 150), (130, 70, 110)]
SNEAK = [(226, 226, 220), (40, 40, 44), (190, 60, 50)]


def crowd_look(kind, rng):
    base = dict(skin=rng.choice(SKIN), hair=rng.choice(HAIR))
    if kind == "m_suit":        # hombre de traje
        return dict(base, coat=rng.choice(SUIT), shirt=rng.choice([(200, 206, 196), (220, 220, 210)]),
                    tie=rng.choice([(40, 60, 50), (90, 40, 40), (30, 30, 60)]), coat_len=13.5)
    if kind == "m_casual":      # remera, jean, zapatillas; a veces gorra y mochila
        tee = rng.choice(TEE)
        return dict(base, coat=tee, shirt=tee, pants=rng.choice(DENIM), shoe=rng.choice(SNEAK), sole=(236, 236, 230),
                    short_sleeves=True, coat_len=12.2, ballcap=rng.choice([None, (40, 60, 100), (150, 40, 40)]),
                    backpack=rng.choice([None, (60, 66, 70), (120, 90, 50)]))
    if kind == "m_jacket":      # campera, chino, barba
        return dict(base, coat=rng.choice([(90, 96, 60), (70, 48, 34), (40, 40, 44), (120, 96, 70)]),
                    shirt=rng.choice(TEE), pants=rng.choice([(150, 132, 96), (60, 62, 58), (48, 56, 76)]),
                    shoe=(70, 50, 36), coat_len=12.0, beard=rng.choice([None, base["hair"]]))
    if kind == "f_suit":        # mujer de saco y pollera tubo, rodete, tacos
        c = rng.choice(SUIT + [(110, 40, 50), (40, 50, 80)])
        return dict(base, female=True, coat=c, skirt=c, pencil=True, skirt_len=15.6, pants=(196, 160, 136),
                    shoe=(20, 20, 22), heels=True, bun=True, coat_len=10.4, shirt=(226, 226, 220),
                    hair=rng.choice(HAIR[:3] + [(190, 150, 80)]))
    if kind == "f_casual":      # suéter, jean, colita, tote
        return dict(base, female=True, coat=rng.choice(TEE + [(200, 180, 160)]), shirt=(226, 226, 220),
                    pants=rng.choice(DENIM), shoe=rng.choice(SNEAK), sole=(236, 236, 230), coat_len=10.0,
                    ponytail=True, long_hair=False, bag=rng.choice([(196, 170, 120), (60, 50, 44), (150, 60, 50)]),
                    hair=rng.choice(HAIR[:3] + [(190, 150, 80), (150, 60, 40)]))
    # f_coat: piloto beige a la rodilla, pelo largo, medias y botas
    return dict(base, female=True, coat=rng.choice([(176, 150, 110), (120, 110, 100), (60, 64, 70)]),
                shirt=(226, 220, 210), pants=(36, 32, 34), shoe=(40, 28, 24), coat_len=15.8, long_hair=True,
                belt=rng.choice([None, (120, 96, 66)]), hair=rng.choice(HAIR[:3] + [(190, 150, 80), (150, 60, 40)]))


KINDS = ["m_suit", "f_casual", "m_casual", "f_suit", "m_jacket", "f_coat"]

# ============================================================ vehículos: a HR x, con reflejos que siguen la chapa
def _hd(im, w, h, colors):
    """Reduce, limita la paleta y deja el sprite listo para image() con su propia escala."""
    a = np.asarray(_finish(im, w, h)).copy()
    m = a[..., 3] > 0
    a[..., :3] = posterize(np.where(m[..., None], a[..., :3], a[m][:, :3].mean(0)).astype(float), colors, 3)
    out = Image.fromarray(a, "RGBA"); out.info = dict(res=HR)
    return out


CAR_PAD = .24                                            # aire arriba del techo (barral, antenas), en altos de auto


def car_side(length, body, police=False, style="vic", taxi=False, driver=False, rim="spoke"):
    """Sedán de perfil, mirando a la izquierda. style: "vic" (curvo, de los 90) o "box" (cuadrado, de los 80).
    police: blanco y negro, con todo el equipo. rim: "spoke" (estacionado) o los de draw_rim, que giran."""
    K = 4; k = HR * K
    L, Hh = length * k, length * .31 * k
    pad = CAR_PAD * Hh
    size = (int(L), int(Hh + pad + 2 * k))
    im = Image.new("RGBA", size, (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    P = lambda pts: [(x * L, y * Hh + pad) for x, y in pts]
    poly = lambda pts, c: d.polygon(P(pts), fill=c)
    box = lambda x0, y0, x1, y1, c: d.rectangle(P([(x0, y0)])[0] + P([(x1, y1)])[0], fill=c)
    rbox = lambda x0, y0, x1, y1, r, c: d.rounded_rectangle(P([(x0, y0)])[0] + P([(x1, y1)])[0], radius=r * Hh, fill=c)
    ln = lambda pts, c, w=1.0: d.line(P(pts), fill=c, width=max(1, int(w * K)), joint="curve")
    ell = lambda x, y, r, c: d.ellipse([x * L - r * Hh, y * Hh + pad - r * Hh, x * L + r * Hh, y * Hh + pad + r * Hh], fill=c)
    yy_, xx_ = np.mgrid[0:size[1], 0:size[0]]
    fx, fy = (xx_ + .5) / L, (yy_ + .5 - pad) / Hh

    def paint(pts, col):
        """Rellena el polígono con un campo de color (alto, ancho, 3)."""
        nonlocal im, d
        m = Image.new("L", size, 0); ImageDraw.Draw(m).polygon(P(pts), fill=255)
        im.paste(Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), "RGB"), (0, 0), m); d = ImageDraw.Draw(im)

    crv = _smooth_open
    if style == "vic":
        hood = crv([(.0, .6), (.006, .5), (.028, .452), (.1, .412), (.2, .385), (.3, .362)], 8)
        roof = crv([(.3, .362), (.36, .235), (.418, .115), (.46, .066), (.53, .042), (.6, .042), (.665, .068), (.715, .14), (.76, .24), (.806, .33)], 8)
        trunk = crv([(.806, .33), (.86, .338), (.95, .356), (.985, .388), (.998, .46), (1, .56), (.996, .68), (.98, .775), (.95, .8)], 8)
        wins = [[(.375, .335), (.408, .215), (.442, .118), (.468, .092), (.53, .076), (.533, .335)],
                [(.553, .335), (.55, .075), (.6, .075), (.652, .098), (.676, .16), (.692, .335)], [(.705, .335), (.69, .168), (.704, .162), (.752, .318), (.75, .335)]]
        shield, back = [(.324, .354), (.366, .235), (.42, .122), (.429, .118), (.376, .235), (.338, .353)], [(.716, .15), (.722, .158), (.795, .326), (.785, .328)]
    else:
        hood = crv([(.0, .62), (.0, .48), (.01, .446), (.1, .42), (.2, .402), (.3, .384)], 8)
        roof = crv([(.3, .384), (.36, .235), (.412, .1), (.436, .066), (.52, .05), (.62, .05), (.7, .062), (.728, .092), (.77, .235), (.81, .352)], 8)
        trunk = crv([(.81, .352), (.88, .36), (.97, .372), (.994, .39), (1, .46), (1, .58), (.998, .7), (.985, .775), (.95, .8)], 8)
        wins = [[(.372, .345), (.404, .215), (.434, .108), (.45, .092), (.535, .084), (.537, .345)], [(.555, .345), (.553, .084), (.655, .086), (.68, .345)],
                [(.698, .345), (.672, .088), (.694, .09), (.708, .1), (.752, .27), (.755, .345)]]
        shield, back = [(.322, .37), (.366, .235), (.414, .112), (.424, .108), (.378, .235), (.34, .368)], [(.734, .118), (.742, .124), (.8, .35), (.79, .35)]
    shell = hood + roof + trunk + [(.05, .8), (.012, .77), (.0, .7)]
    bx_, by_ = np.array(hood + [hood[-1], trunk[0]] + trunk[:-10]).T
    o_ = np.argsort(bx_); top = np.interp(fx, bx_[o_], by_[o_])                       # hombro de la chapa, columna por columna
    v = np.clip((fy - top) / (.8 - top), 0, 1)
    # reflejos: cielo sobre el hombro, línea de horizonte (la vereda de enfrente), panza que devuelve el asfalto
    stops = [(0, 1.9), (.05, 1.65), (.12, 1.2), (.24, 1.0), (.3, 1.42), (.36, 1.15), (.5, .88), (.62, .7), (.66, .95), (.78, .72), (.9, .5), (1, .32)]
    g = np.interp(v, *zip(*stops)); lift = np.interp(v, [0, .06, .14, .28, .33, .42, 1], [70, 46, 12, 6, 30, 8, 0])
    g = g + .05 * np.sin(fx * 23) * np.exp(-((v - .3) / .07) ** 2)
    paint_ = lambda c, a=1.0: np.array(c, float) * g[..., None] + lift[..., None] * np.array([.9, 1.0, 1.02]) * a
    box(.05, .72, .95, .87, (9, 10, 11)); box(.3, .85, .7, .885, (16, 17, 18)); rbox(.86, .84, .945, .872, .012, (70, 72, 72))        # bajos y escape
    paint(shell, paint_(body))
    # techo y parantes: luz de cielo arriba, que cae hacia atrás
    rt = np.interp(fy, [.04, .07, .12, .36], [2.1, 1.35, 1.0, .82])
    paint(roof + [(.806, .372), (.3, .39)], np.array(body, float) * rt[..., None] + np.interp(fy, [.04, .075, .2], [84, 26, 6])[..., None])
    ln([(x, y + .005) for x, y in roof if .41 < x < .72], _sh(body, 1.6, 90), 1.3)
    if police:                                                                         # las cuatro puertas, blancas
        paint([(.338, .372), (.34, .7), (.352, .775), (.712, .775), (.728, .62), (.742, .5), (.742, .342)],
              np.array([206, 210, 206.]) * np.interp(v, [0, .06, .24, .3, .5, .62, .66, .8, 1], [1.12, 1.1, .97, 1.12, .95, .8, .92, .74, .5])[..., None])
    # vidrios: marco negro, cielo arriba, interior en penumbra, reflejos en diagonal
    sky = np.interp(fy, [.06, .14, .22, .36], [1.0, .62, .3, .16])
    sheen = np.exp(-(((fx * 2.6 + fy * .62) % .33 - .12) / .018) ** 2) * .35 + np.exp(-(((fx * 2.6 + fy * .62) % .33 - .165) / .007) ** 2) * .3
    gl = np.array([22, 28, 31.]) + sky[..., None] * np.array([106, 124, 126.])
    poly([(.318, .358), (.362, .235), (.42, .115), (.436, .108), (.38, .235), (.342, .356)], (12, 14, 15))
    paint(shield, gl * 1.25)           # parabrisas, casi de canto
    paint(back, gl * 1.1)                                          # luneta
    for w_ in wins:
        cx_, cy_ = np.mean(w_, 0); poly([(cx_ + (x - cx_) * 1.06, cy_ + (y - cy_) * 1.09) for x, y in w_], (11, 12, 13)); paint(w_, gl)
    dk, dk2 = (13, 16, 18), (30, 35, 37)
    for hx in (.475, .612):                                                            # butacas
        poly([(hx, .345), (hx + .008, .2), (hx + .014, .16), (hx + .036, .16), (hx + .046, .345)], dk); ln([(hx + .012, .17), (hx + .004, .33)], dk2, .8)
    ln(crv([(.398, .3), (.408, .255), (.42, .27)], 5), dk, 2)                          # volante
    if police or driver:                                                                # conductor
        poly([(.44, .345), (.446, .262), (.458, .236), (.482, .24), (.494, .345)], dk); ell(.466, .195, .044, dk); ln([(.452, .275), (.42, .285)], dk, 3.4)
        ln(crv([(.455, .165), (.47, .152), (.482, .17)], 5), (52, 60, 62), .8)
    if police:
        ln([(.527, .09), (.53, .335)], (52, 58, 60), 1.6)                              # reja divisoria
        for q in np.arange(.56, .69, .012):
            ln([(q, .1), (q, .33)], (40, 46, 48), .6)
        poly([(.404, .345), (.41, .312), (.436, .306), (.438, .345)], (20, 24, 26)); poly([(.412, .333), (.415, .315), (.433, .311), (.434, .33)], (96, 160, 150))      # computadora de a bordo
        poly([(.449, .18), (.452, .146), (.482, .142), (.484, .178)], dk); poly([(.452, .176), (.438, .186), (.452, .188)], dk)   # compañero al volante
    for w_ in wins:
        m = Image.new("L", size, 0); ImageDraw.Draw(m).polygon(P(w_), fill=255)
        a_ = (np.asarray(m) > 0) * sheen * np.interp(fy, [.08, .34], [1, .5]) * 255
        im.paste(Image.new("RGB", size, (168, 188, 188)), (0, 0), Image.fromarray(a_.astype(np.uint8))); d = ImageDraw.Draw(im)
    trim = (18, 20, 21)
    ln([(.33, .362), (.76, .342)], trim, 2.2); ln([(.335, .353), (.755, .333)], (132, 140, 140), .8)                   # burlete y moldura
    # juntas, manijas, bagueta y tapas
    seam = _sh(body, .3) if not police else (74, 80, 82)
    for pts in ([(.336, .372), (.337, .66), (.352, .775)], [(.542, .352), (.543, .775)], [(.746, .345), (.745, .5), (.73, .62)]):
        ln(crv(pts, 6), _sh(body, .25), 1.5)
    ln([(.546, .36), (.547, .77)], _sh(body, 1.5, 30) if not police else (228, 232, 228), .8); ln([(.352, .776), (.712, .776)], (12, 13, 14), 1.4)
    for hx in (.488, .672):
        rbox(hx, .402, hx + .036, .43, .008, (24, 26, 27)); ln([(hx + .002, .404), (hx + .034, .403)], (170, 176, 174), .8)
    for x0, x1 in ((.0, .122), (.262, .7), (.846, 1.0)):
        ln([(x0, .612), (x1, .612)], trim, 3.4); ln([(x0, .6), (x1, .6)], _sh(body, 1.4, 60), .8)
    ln(crv([(.032, .46), (.12, .425), (.31, .378)], 6), _sh(body, .3), 1.1); ln([(.83, .35), (.835, .372), (.985, .398)], _sh(body, .3), 1.1); ln([(.868, .43), (.9, .43), (.9, .5), (.868, .5), (.868, .43)], _sh(body, .4), .8)
    poly([(.334, .372), (.336, .3), (.347, .286), (.366, .292), (.37, .35), (.352, .37)], _sh(body, .7, 4)); ln([(.337, .3), (.347, .288), (.365, .294)], _sh(body, 1.6, 60), 1)            # espejo
    # frente: óptica envolvente, giro ámbar, paragolpes. Cola: faro partido y patente
    poly([(.004, .52), (.012, .47), (.05, .462), (.082, .468), (.082, .54), (.006, .555)], (20, 22, 23)); poly([(.007, .518), (.014, .48), (.05, .472), (.057, .474), (.057, .538), (.009, .546)], (206, 212, 204))
    poly([(.012, .5), (.02, .485), (.05, .479), (.05, .495)], (248, 250, 240)); poly([(.06, .475), (.079, .478), (.079, .533), (.06, .536)], (190, 116, 44)); ln([(.034, .48), (.034, .54)], (140, 148, 146), .8)
    poly([(.956, .42), (.992, .43), (.998, .47), (.999, .55), (.956, .552)], (34, 12, 14)); poly([(.959, .43), (.99, .438), (.995, .482), (.959, .48)], (176, 32, 36)); poly([(.962, .436), (.986, .442), (.988, .452), (.962, .448)], (238, 110, 100))
    poly([(.959, .49), (.996, .492), (.996, .515), (.959, .514)], (204, 198, 186)); poly([(.959, .522), (.997, .524), (.996, .546), (.959, .545)], (150, 26, 30))
    bump = _sh(body, 1.0) if not police else (30, 32, 34)
    poly(crv([(-.0, .63), (.004, .72), (.02, .765), (.09, .775), (.112, .7), (.112, .63)], 5), bump); poly(crv([(1.0, .63), (.997, .72), (.982, .765), (.89, .775), (.872, .7), (.868, .63)], 5), bump)
    for a_, b_ in ((.002, .11), (.872, .998)):
        ln([(a_, .637), (b_, .637)], _sh(bump, 1.4, 60), 1.1); ln([(a_ + .004, .69), (b_ - .002, .69)], (12, 13, 14), 2.6)
    # ruedas
    for wx in (.196, .776):
        wy, r = .79, .2
        d.pieslice([wx * L - r * 1.27 * Hh, wy * Hh + pad - r * 1.27 * Hh, wx * L + r * 1.27 * Hh, wy * Hh + pad + r * 1.27 * Hh], 182, 358, fill=_sh(body, 1.3, 26))
        d.pieslice([wx * L - r * 1.2 * Hh, wy * Hh + pad - r * 1.2 * Hh, wx * L + r * 1.2 * Hh, wy * Hh + pad + r * 1.2 * Hh], 178, 362, fill=(7, 8, 9))
        ell(wx, wy, r, (22, 23, 24)); ell(wx, wy, r * .95, (38, 40, 41)); ell(wx, wy, r * .84, (27, 28, 29)); ell(wx, wy, r * .7, (12, 13, 14))
        d.arc([wx * L - r * .9 * Hh, wy * Hh + pad - r * .9 * Hh, wx * L + r * .9 * Hh, wy * Hh + pad + r * .9 * Hh], 200, 300, fill=(66, 70, 71), width=K)
        if police:                                                                     # llanta de chapa negra con taza cromada
            ell(wx, wy, r * .66, (62, 66, 68)); ell(wx, wy, r * .6, (36, 38, 40))
            for i_ in range(10):
                t = i_ * np.pi / 5; ell(wx + np.cos(t) * r * .47 * Hh / L, wy + np.sin(t) * r * .47, r * .075, (9, 10, 11))
            ell(wx, wy, r * .33, (108, 114, 115)); ell(wx, wy, r * .28, (164, 170, 168)); ell(wx - .003, wy - .018, r * .17, (226, 230, 224)); ell(wx + .003, wy + .016, r * .13, (116, 122, 124))
        elif rim == "spoke":                                                           # llanta de aleación
            ell(wx, wy, r * .67, (150, 155, 154)); ell(wx, wy, r * .6, (30, 32, 34))
            for i_ in range(10):
                t = i_ * np.pi / 5; limb(d, P([(wx, wy)])[0], P([(wx + np.cos(t) * r * .6 * Hh / L, wy + np.sin(t) * r * .6)])[0], r * .16 * Hh, r * .11 * Hh, (158, 163, 161) if np.sin(t) < .3 else (112, 118, 118))
            ell(wx, wy, r * .17, (92, 97, 98)); ell(wx, wy, r * .1, (180, 184, 180))
        else:
            draw_rim(d, wx * L, wy * Hh + pad, r * .7 * Hh, 0, rim)
    if police:
        # defensa delantera de caño y goma
        for x in (-.0, .014):
            ln([(x + .004, .5), (x + .002, .79)], (18, 20, 21), 3.4); ln([(x + .002, .505), (x, .785)], (96, 102, 103), .9)
        ln([(.0, .56), (.03, .56)], (22, 24, 25), 2.6); ln([(.0, .73), (.03, .73)], (22, 24, 25), 2.6)
        # reflector cromado en el parante y antenas
        ln([(.352, .3), (.362, .27)], (90, 96, 97), 1.6); ell(.352, .262, .042, (46, 50, 52)); ell(.35, .26, .034, (150, 157, 156)); ell(.346, .252, .016, (236, 240, 234))
        ln([(.88, .345), (.9, -.16)], (30, 33, 34), .9); ln([(.7, .1), (.712, -.12)], (30, 33, 34), .8); box(.876, .33, .886, .35, (24, 26, 27))
        # barral: soporte, base de aluminio y módulos con lente facetada
        for x in (.484, .606):
            poly([(x, .055), (x + .004, .0), (x + .018, .0), (x + .022, .052)], (24, 26, 28))
        rbox(.458, -.022, .642, .016, .012, (36, 39, 42)); ln([(.462, -.016), (.638, -.016)], (138, 146, 148), 1)
        poly([(.462, -.022), (.468, -.1), (.478, -.118), (.622, -.118), (.632, -.1), (.638, -.022)], (22, 24, 28))
        for x0, x1, c in ((.47, .518, (118, 26, 34)), (.522, .54, (170, 176, 172)), (.544, .556, (34, 36, 40)), (.56, .578, (170, 176, 172)), (.582, .63, (30, 50, 118))):
            poly([(x0, -.03), (x0 + .002, -.1), (x1 - .002, -.1), (x1, -.03)], c); poly([(x0 + .002, -.1), (x1 - .002, -.1), (x1 - .002, -.082), (x0 + .002, -.082)], _sh(c, 1.6, 30))
            for q in np.arange(x0 + .007, x1 - .003, .007):
                ln([(q, -.096), (q, -.034)], _sh(c, .6), .7)
        ln([(.478, -.116), (.622, -.116)], (150, 158, 160), .8)
    if taxi:                                                                           # cartel en el techo y damero en la cintura
        rbox(.498, -.012, .592, .05, .01, (34, 34, 32)); poly([(.504, .02), (.51, -.1), (.516, -.112), (.574, -.112), (.58, -.1), (.586, .02)], (52, 50, 44))
        poly([(.509, .01), (.514, -.098), (.576, -.098), (.581, .01)], (232, 220, 172)); ln([(.516, -.092), (.574, -.092)], (252, 246, 214), 1.2)
        for i_ in range(38):
            x = .336 + i_ * .0108; box(x, .455 if i_ % 2 else .48, x + .0108, .48 if i_ % 2 else .505, (26, 27, 28))
    out = _hd(im, int(L / K), size[1] // K, 110 if police else 80 if rim == "spoke" else 128)
    out.info.update(wheels=[(q * length, .79 * Hh / k + pad / k) for q in (.196, .776)], rr=.14 * Hh / k, rim=rim)
    return out


def patrol_car(length):
    """Patrullero mirando a la derecha, con los rótulos puestos después de espejar (para que se lean)."""
    im = car_side(length, (30, 33, 37), police=True).transpose(Image.FLIP_LEFT_RIGHT); d = ImageDraw.Draw(im)
    Hh, L, pad = length * .31 * HR, length * HR, CAR_PAD * length * .31 * HR

    def put(px_, x, y, k, col):
        for a_, b_ in px_:
            d.rectangle([x + a_ * k, y + b_ * k, x + a_ * k + k - 1, y + b_ * k + k - 1], fill=col)
    pts, w_ = sign_px("POLICE")
    x, y = int(L * .458 - w_ * 1.5), int(pad + Hh * .447)
    put(pts, x, y, 3, (30, 40, 66))
    put(list(mini_px("101", 0, 0)), int(L * .72), int(pad + Hh * .475), 2, (176, 180, 174))             # número de móvil
    put(list(mini_px("911", 0, 0)), int(L * .127), int(pad + Hh * .52), 2, (176, 180, 174))
    # escudo dorado en la puerta delantera, bajo la bagueta
    cx, cy = L * .612, pad + Hh * .688
    d.polygon([(cx - 7, cy - 7), (cx, cy - 9), (cx + 7, cy - 7), (cx + 6, cy + 2), (cx, cy + 8), (cx - 6, cy + 2)], fill=(150, 122, 62)); d.polygon([(cx - 4, cy - 5), (cx, cy - 6), (cx + 4, cy - 5), (cx + 3, cy + 1), (cx, cy + 4), (cx - 3, cy + 1)], fill=(34, 46, 76))
    im.info = dict(res=HR)
    return im


def _grime(shape, cell, seed):
    """Ruido suave 0..1 para mugre, óxido y arrugas."""
    r = np.random.default_rng(seed)
    n = np.zeros(shape)
    for c, w in ((cell, .6), (cell / 2.6, .3), (cell / 6, .1)):
        g = r.random((int(shape[0] / c) + 2, int(shape[1] / c) + 2))
        n += w * np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize(shape[::-1], Image.BICUBIC), float) / 255
    return n


def flipped(im):
    """Espejo horizontal que conserva los datos del vehículo."""
    out = im.transpose(Image.FLIP_LEFT_RIGHT); out.info = dict(im.info)
    if "wheels" in out.info:
        out.info["wheels"] = [(im.width / HR - x, y) for x, y in im.info["wheels"]]
    return out


def letter(im, text, x, y, k, col, small=False):
    """Rótulo sobre la chapa (después de espejar): x, y del centro y de arriba, en fracciones del sprite."""
    px_, w_ = (list(mini_px(text, 0, 0)), len(text) * 4 - 1) if small else sign_px(text)
    x0, y0 = int(im.width * x - w_ * k / 2), int(im.height * y); d = ImageDraw.Draw(im)
    for a_, b_ in px_:
        d.rectangle([x0 + a_ * k, y0 + b_ * k, x0 + a_ * k + k - 1, y0 + b_ * k + k - 1], fill=col)


class Sheet:
    """Lienzo supermuestreado de un vehículo: x e y en fracciones del largo y del alto."""

    def __init__(self, length, ratio, pad):
        self.K, self.k = 4, HR * 4
        self.L, self.H = length * self.k, length * ratio * self.k
        self.pad = pad * self.H
        self.size = (int(self.L), int(self.H + self.pad + 2 * self.k))
        self.im = Image.new("RGBA", self.size, (0, 0, 0, 0)); self.d = ImageDraw.Draw(self.im)
        yy_, xx_ = np.mgrid[0:self.size[1], 0:self.size[0]]
        self.x, self.y = (xx_ + .5) / self.L, (yy_ + .5 - self.pad) / self.H

    def P(self, pts):
        return [(x * self.L, y * self.H + self.pad) for x, y in pts]

    def poly(self, pts, c):
        self.d.polygon(self.P(pts), fill=c)

    def box(self, x0, y0, x1, y1, c, r=0):
        q = self.P([(x0, y0)])[0] + self.P([(x1, y1)])[0]
        self.d.rounded_rectangle(q, radius=r * self.H, fill=c) if r else self.d.rectangle(q, fill=c)

    def ln(self, pts, c, w=1.0):
        self.d.line(self.P(pts), fill=c, width=max(1, int(w * self.K)), joint="curve")

    def ell(self, x, y, r, c, ry=None):
        (a, b), ry = self.P([(x, y)])[0], ry or r
        self.d.ellipse([a - r * self.H, b - ry * self.H, a + r * self.H, b + ry * self.H], fill=c)

    def paint(self, pts, col, alpha=None):
        """Campo de color (alto, ancho, 3) recortado al polígono; alpha: transparencia por píxel, 0..1."""
        m = Image.new("L", self.size, 0); ImageDraw.Draw(m).polygon(self.P(pts), fill=255)
        if alpha is not None:
            m = Image.fromarray((np.asarray(m) * np.clip(alpha, 0, 1)).astype(np.uint8))
        self.im.paste(Image.fromarray(np.clip(np.broadcast_to(col, self.size[::-1] + (3,)), 0, 255).astype(np.uint8), "RGB"), (0, 0), m)
        self.d = ImageDraw.Draw(self.im)

    def wheel(self, x, y, r, rim, arch=None):
        a, b = self.P([(x, y)])[0]; q = r * self.H
        disc = lambda k, c: self.d.ellipse([a - q * k, b - q * k, a + q * k, b + q * k], fill=c)
        if arch:
            self.d.pieslice([a - q * 1.27, b - q * 1.27, a + q * 1.27, b + q * 1.27], 182, 358, fill=arch)
        self.d.pieslice([a - q * 1.19, b - q * 1.19, a + q * 1.19, b + q * 1.19], 178, 362, fill=(7, 8, 9))
        disc(1, (22, 23, 24)); disc(.95, (38, 40, 41)); disc(.85, (27, 28, 29)); disc(.72, (12, 13, 14))
        self.d.arc([a - q * .9, b - q * .9, a + q * .9, b + q * .9], 200, 300, fill=(66, 70, 71), width=self.K)
        draw_rim(self.d, a, b, q * .7, 0, rim)

    def done(self, wheels, r, rim, colors):
        out = _hd(self.im, self.size[0] // self.K, self.size[1] // self.K, colors)
        out.info.update(wheels=[(x * self.L / self.k, (y * self.H + self.pad) / self.k) for x, y in wheels], rr=r * .7 * self.H / self.k, rim=rim)
        return out


def _glass(s, pts, y0, y1, seed=0, k=1.0):
    """Vidrio de vehículo: cielo arriba, interior en penumbra y destellos en diagonal."""
    cx_, cy_ = np.mean(pts, 0)
    s.poly([(cx_ + (x - cx_) * 1.04, cy_ + (y - cy_) * 1.07) for x, y in pts], (11, 12, 13))
    sky = np.interp(s.y, [y0, y0 + (y1 - y0) * .3, y0 + (y1 - y0) * .6, y1], [1.0, .62, .3, .16])[..., None]
    s.paint(pts, (np.array([22, 28, 31.]) + sky * np.array([106, 124, 126.])) * k)


def _sheen(s, pts, y0, y1, rep=.19):
    q = (s.x * s.L / s.H * .42 + s.y * .4) % (rep * 2)
    a = np.exp(-((q - .1) / .02) ** 2) * .34 + np.exp(-((q - .155) / .008) ** 2) * .3
    s.paint(pts, np.array([168, 188, 188.]), a * np.interp(s.y, [y0, y1], [1, .45]))


def van_side(length, body, cargo=False):
    """Camioneta grande de los 90 (tipo furgón americano), mirando a la izquierda. cargo: sin ventanas atrás."""
    s = Sheet(length, .42, .03); crv = _smooth_open
    shell = crv([(.0, .72), (.0, .56), (.01, .475), (.045, .432), (.1, .4), (.165, .35)], 8) + crv([(.165, .35), (.205, .235), (.25, .105), (.285, .05), (.34, .028), (.6, .02), (.9, .022), (.965, .035), (.988, .07), (.996, .2),
            (1, .5), (1, .72), (.99, .8), (.96, .83)], 8) + [(.04, .83), (.01, .8)]
    s.box(.05, .76, .95, .885, (9, 10, 11)); s.box(.3, .87, .72, .895, (18, 19, 20))
    v = np.clip((s.y - .03) / .8, 0, 1)
    g = np.interp(v, [0, .025, .06, .38, .42, .46, .52, .56, .66, .72, .75, .86, 1], [1.9, 1.4, 1.08, .98, 1.42, 1.18, .98, 1.26, .9, .72, .92, .62, .34])
    lift = np.interp(v, [0, .03, .08, .4, .43, .5, .56, .62, 1], [74, 40, 8, 4, 26, 6, 18, 2, 0])
    hood = np.clip((.17 - s.x) / .17, 0, 1); hl = np.exp(-((s.y - np.interp(s.x, [0, .045, .165], [.52, .455, .37])) / .025) ** 2) * hood
    s.paint(shell, np.array(body, float) * (g + hl * .5)[..., None] + (lift + hl * 40)[..., None] * np.array([.9, 1.0, 1.02]))
    s.ln([(x, y + .008) for x, y in shell if y < .045 or (x < .3 and y < .4)], _sh(body, 1.5, 80), 1.3)
    s.poly([(.17, .352), (.207, .24), (.254, .108), (.268, .1), (.222, .24), (.192, .352)], (12, 14, 15)); _glass(s, [(.175, .347), (.211, .24), (.256, .115), (.262, .113), (.217, .24), (.188, .346)], .1, .35, k=1.2)
    wins = [[(.212, .342), (.244, .22), (.282, .102), (.3, .09), (.375, .088), (.375, .342)]]
    if not cargo:
        wins += [[(.402, .09), (.548, .09), (.548, .338), (.402, .338)], [(.572, .09), (.735, .09), (.735, .338), (.572, .338)], [(.76, .09), (.94, .09), (.952, .11), (.956, .338), (.76, .338)]]
    dk = (13, 16, 18)
    for i_, w_ in enumerate(wins):
        _glass(s, w_, .085, .342, k=1.0 if i_ == 0 else .72)
    s.poly([(.325, .342), (.332, .2), (.345, .165), (.368, .165), (.375, .342)], dk)
    s.poly([(.282, .342), (.287, .26), (.3, .222), (.328, .225), (.34, .342)], dk); s.ell(.307, .183, .036, dk); s.ln([(.293, .27), (.252, .28)], dk, 3.2); s.ln(crv([(.243, .315), (.25, .262), (.262, .278)], 5), dk, 2)
    if not cargo:
        for q in (.47, .63, .83):
            s.poly([(q, .338), (q + .004, .21), (q + .036, .21), (q + .042, .338)], dk)
    for w_ in wins:
        _sheen(s, w_, .085, .342)
    dark, lite = _sh(body, .28), _sh(body, 1.45, 34)
    for pts in ([(.198, .362), (.2, .6), (.236, .69), (.24, .8)], [(.387, .06), (.388, .8)], [(.56, .06), (.56, .8)], [(.748, .06), (.748, .62)]):
        s.ln(pts, dark, 1.4); s.ln([(x + .0035, y) for x, y in pts], lite, .7)
    if cargo:                                                        # guía de la puerta corrediza y paneles estampados
        s.ln([(.562, .375), (.965, .375)], dark, 1.6); s.ln([(.562, .386), (.965, .386)], lite, .7)
        for x0, x1 in ((.405, .545), (.578, .735), (.765, .965)):
            s.ln([(x0, .1), (x1, .1), (x1, .335), (x0, .335), (x0, .1)], _sh(body, .72), .9); s.ln([(x0, .345), (x1, .345)], lite, .7)
    for hx in (.35, .398):
        s.box(hx, .432, hx + .027, .454, (24, 26, 27), .006); s.ln([(hx + .002, .433), (hx + .025, .433)], (170, 176, 174), .8)
    for x0, x1 in ((.0, .098), (.24, .752), (.9, 1.0)):
        s.ln([(x0, .638), (x1, .638)], (18, 20, 21), 3); s.ln([(x0, .628), (x1, .628)], _sh(body, 1.4, 50), .8)
    s.poly([(.178, .34), (.18, .215), (.186, .2), (.206, .205), (.208, .335), (.194, .35)], (20, 22, 23)); s.ln([(.181, .22), (.187, .205), (.205, .209)], (110, 118, 118), 1)
    # frente, cola y paragolpes de chapa
    s.poly([(.002, .52), (.012, .475), (.05, .468), (.05, .555), (.002, .56)], (20, 22, 23)); s.poly([(.005, .515), (.014, .484), (.036, .478), (.036, .545), (.005, .55)], (212, 216, 206)); s.poly([(.039, .477), (.049, .476), (.049, .545), (.039, .546)], (190, 116, 44))
    s.poly([(.972, .4), (.996, .4), (.999, .58), (.973, .58)], (34, 12, 14)); s.poly([(.976, .408), (.994, .408), (.996, .485), (.976, .485)], (176, 32, 36)); s.poly([(.976, .492), (.996, .492), (.996, .522), (.976, .522)], (204, 198, 186)); s.poly([(.976, .53), (.997, .53), (.997, .572), (.976, .572)], (150, 26, 30))
    for x0, x1 in ((-.0, .075), (.925, 1.0)):
        s.box(x0, .7, x1, .79, (66, 71, 72), .01); s.ln([(x0 + .003, .708), (x1 - .003, .708)], (176, 183, 180), 1.4); s.ln([(x0 + .004, .755), (x1 - .004, .755)], (16, 17, 18), 2)
    ws = [(.17, .83), (.825, .83)]
    for x, y in ws:
        s.wheel(x, y, .162, "steel", _sh(body, 1.2, 22))
    return s.done(ws, .162, "steel", 128)


def bus_side(length):
    """Colectivo urbano de los 90, mirando a la izquierda: chapa blanca, panel acanalado, pasajeros y cartel de LEDs."""
    s = Sheet(length, .27, .05); crv = _smooth_open; r = random.Random(303)
    shell = crv([(.004, .84), (.0, .6), (.004, .3), (.012, .1), (.022, .045), (.05, .022), (.3, .015), (.8, .015), (.965, .022), (.988, .05), (.996, .14), (1, .5), (.998, .84)], 8)
    s.box(.03, .8, .97, .9, (9, 10, 11))
    gr = np.interp(s.y, [.015, .03, .06, .11, .14, .5, .56, .6, .7, .76, .88], [1.18, 1.1, .98, .9, .84, .86, 1.04, 1.0, .88, .74, .5])
    ends = 1 - .3 * np.exp(-((s.x - 1.0) / .02) ** 2) + .1 * np.exp(-((s.x - .006) / .006) ** 2)
    s.paint(shell, np.array([206, 211, 206.]) * (gr * ends)[..., None])
    # equipo de aire en el techo, luces de gálibo
    s.box(.62, -.032, .9, .022, (146, 152, 150), .012); s.ln([(.624, -.026), (.896, -.026)], (206, 211, 206), 1.2)
    for q in np.arange(.64, .885, .011):
        s.ln([(q, -.012), (q, .016)], (92, 98, 98), 1)
    for q in (.02, .3, .55, .98):
        s.box(q, .052, q + .007, .068, (196, 122, 50) if q < .9 else (160, 36, 36), .004)
    s.ln([(.03, .085), (.985, .085)], (128, 134, 132), .9)
    # interior iluminado y pasajeros: siluetas con hombros, parados y sentados, caños
    band = [(.128, .135), (.972, .135), (.972, .5), (.128, .5)]
    s.poly([(.122, .122), (.978, .122), (.978, .513), (.122, .513)], (14, 16, 17))
    s.paint(band, np.array([24, 31, 34.]) + np.interp(s.y, [.135, .17, .2, .3, .5], [70, 96, 40, 20, 8])[..., None] * np.array([.8, .94, .88]))
    for q in np.arange(.15, .96, .075):
        s.box(q, .158, q + .045, .17, (158, 176, 166))                                                         # tubos fluorescentes
    skins = [(74, 58, 48), (58, 45, 38), (42, 34, 30), (84, 66, 54)]; coats = [(22, 26, 29), (32, 32, 34), (38, 32, 30), (26, 34, 36), (44, 42, 38)]
    q = .14
    while q < .95:
        if .495 < q < .575 or r.random() < .2:
            q += .03; continue
        up = r.random() < .3; y = (.215 if up else .3) + r.uniform(-.012, .012); c, sk = r.choice(coats), r.choice(skins)
        s.poly(crv([(q - .009, .5), (q - .007, y + .125), (q - .001, y + .088), (q + .007, y + .078), (q + .015, y + .088), (q + .021, y + .125), (q + .022, .5)], 5), c)
        s.ell(q + .007, y + .035, .036, sk, .044); s.poly(crv([(q - .001, y + .03), (q + .001, y - .008), (q + .009, y - .014), (q + .0165, y + .008), (q + .016, y + .06), (q + .011, y + .03)], 5), (15, 16, 18))
        if up:
            s.ln([(q + .016, y + .11), (q + .024, y - .02), (q + .022, .19)], c, 2.4)
        q += r.uniform(.026, .044)
    for q in np.arange(.17, .96, .09):
        s.ln([(q, .15), (q, .5)], (104, 112, 106), .8)
    s.ln([(.13, .19), (.97, .19)], (88, 96, 92), .8)
    _sheen(s, band, .135, .5, .33)
    s.paint(band, np.array([150, 172, 174.]), np.interp(s.y, [.135, .2, .3], [.32, .1, 0]))
    for q in np.arange(.128, .975, .0844):                           # parantes y ventiletes
        s.box(q - .003, .128, q + .003, .508, (18, 20, 21)); s.ln([(q + .0036, .14), (q + .0036, .5)], (92, 100, 100), .7)
        s.ln([(q + .004, .235), (q + .081, .235)], (22, 25, 26), 1.4); s.ln([(q + .004, .243), (q + .081, .243)], (98, 108, 108), .7)
    # parabrisas de perfil, cartel de destino, espejo
    s.poly([(.0035, .56), (.007, .3), (.015, .125), (.05, .125), (.05, .56)], (12, 14, 15)); _glass(s, [(.006, .55), (.0095, .3), (.017, .14), (.0465, .14), (.0465, .55)], .14, .55, k=1.05)
    s.poly([(.024, .55), (.027, .36), (.033, .33), (.043, .335), (.046, .55)], (13, 16, 18)); s.ell(.036, .285, .04, (13, 16, 18), .048)
    s.box(.05, .035, .135, .108, (12, 13, 13), .006)
    s.poly([(-.0, .2), (.005, .19), (.0075, .2), (.0075, .33), (.002, .34)], (18, 20, 21)); s.ln([(.006, .2), (.018, .16)], (30, 33, 34), 1.4)
    # puertas plegadizas
    for x0, x1 in ((.056, .118), (.503, .567)):
        s.box(x0 - .003, .118, x1 + .003, .85, (26, 29, 30)); m_ = (x0 + x1) / 2
        for a_, b_ in ((x0, m_ - .001), (m_ + .001, x1)):
            s.box(a_, .13, b_, .835, (122, 128, 127)); _glass(s, [(a_ + .0045, .16), (b_ - .0045, .16), (b_ - .0045, .78), (a_ + .0045, .78)], .16, .78, k=.8)
            _sheen(s, [(a_ + .0045, .16), (b_ - .0045, .16), (b_ - .0045, .78), (a_ + .0045, .78)], .16, .78)
            s.ln([(b_ - .008, .42), (b_ - .008, .62)], (196, 170, 78), 1.6)
        s.ln([(m_, .13), (m_, .835)], (12, 13, 14), 1.6)
    # franja azul, panel acanalado y tapas de servicio; cortados en las puertas
    for x0, x1 in ((.0, .052), (.122, .499), (.571, 1.0)):
        s.paint([(x0, .535), (x1, .535), (x1, .59), (x0, .59)], np.array([36, 58, 98.]) * np.interp(s.y, [.535, .545, .59], [1.5, 1.05, .8])[..., None])
        s.ln([(x0, .605), (x1, .605)], (110, 124, 142), 1)
        for y in np.arange(.725, .82, .016):
            s.ln([(x0, y), (x1, y)], (168, 174, 170), .8); s.ln([(x0, y + .008), (x1, y + .008)], (84, 90, 90), .8)
    for q in (.21, .3, .385, .47, .62, .69, .88):
        s.ln([(q, .615), (q, .84)], (112, 118, 117), .9); s.ln([(q + .002, .615), (q + .002, .84)], (206, 211, 206), .6)
    s.box(.905, .635, .985, .715, (54, 60, 61))                                                                    # rejilla del motor
    for y in np.arange(.645, .715, .013):
        s.ln([(.907, y), (.983, y)], (22, 25, 26), 1); s.ln([(.907, y + .006), (.983, y + .006)], (104, 111, 111), .6)
    s.box(.29, .628, .478, .712, (20, 24, 25)); s.ln([(.29, .628), (.478, .628), (.478, .712), (.29, .712), (.29, .628)], (150, 157, 154), 1)    # aviso en el lateral
    s.box(0, .82, .06, .885, (44, 48, 49), .008); s.box(.945, .82, 1, .885, (44, 48, 49), .008); s.ln([(.0, .828), (.058, .828)], (128, 134, 133), 1)
    s.poly([(.0, .69), (.016, .685), (.018, .745), (.002, .75)], (20, 22, 23)); s.poly([(.001, .695), (.013, .691), (.014, .738), (.003, .742)], (218, 222, 210)); s.box(.0165, .695, .021, .738, (190, 116, 44))
    s.box(.992, .56, 1, .6, (176, 32, 36)); s.box(.992, .61, 1, .64, (190, 116, 44)); s.box(.992, .65, 1, .69, (150, 26, 30))
    mud = np.clip((s.y - .74) / .14, 0, 1) * (.35 + .4 * _grime(s.size[::-1], 60, 5))
    s.paint([(0, .72), (1, .72), (1, .9), (0, .9)], np.array([42, 43, 40.]), mud * (np.asarray(s.im)[..., 3] > 0) * .6)
    ws = [(.165, .868), (.752, .868)]
    for x, y in ws:
        s.wheel(x, y, .124, "bus")
    out = s.done(ws, .124, "bus", 128)
    letter(out, "303 ZION", .0925, (.045 * s.H + s.pad) / s.size[1], 2, (232, 158, 66), small=True)
    letter(out, "WHAT IS REAL", .384, (.6535 * s.H + s.pad) / s.size[1], 1, (150, 204, 168))
    return out


def taxi_side(length, col):
    """Taxi neoyorquino mirando a la derecha."""
    im = flipped(car_side(length, col, taxi=True, driver=True, rim="steel"))
    f = lambda y: (CAR_PAD + y) * length * .31 * HR / im.height
    letter(im, "TAXI", .455, f(-.088), 1, (30, 30, 28), small=True); letter(im, "NYC TAXI", .557, f(.53), 2, (30, 31, 32), small=True); letter(im, "4T86", .23, f(.51), 1, (30, 31, 32), small=True)
    return im


def ground_shadow(length, x=0.0, y=0.0):
    """Sombra blanda bajo un vehículo apoyado en y."""
    return f'<ellipse cx="{x + length / 2:.1f}" cy="{y - 1:.1f}" rx="{length * .485:.1f}" ry="1.7" fill="#04070a" opacity=".62"/>'


def road_vehicle(kind, length, col, dirn):
    """Vehículo del tránsito, ya orientado (dirn > 0: hacia la derecha) y rotulado."""
    if kind == "bus":
        im = bus_side(length)
    elif kind in ("van", "cargo"):
        im = van_side(length, col, cargo=kind == "cargo")
    else:
        im = car_side(length, col, style=kind, driver=True, rim="alloy" if kind == "vic" else "steel")
    if dirn > 0:
        im = flipped(im)
    if kind == "cargo":
        H_ = length * .42 * HR; y = lambda q: (.03 + q) * H_ / im.height
        letter(im, "OSIRIS", .345, y(.145), 2, (46, 62, 58)); letter(im, "COURIER", .345, y(.255), 1, (96, 60, 48))
    return im


# ============================================================ mobiliario urbano: a HR x, con volumen y desgaste
class Prop:
    """Lienzo supermuestreado de un objeto de la calle. Unidades lógicas; y crece hacia abajo desde el borde superior."""

    def __init__(self, w, h, seed=0):
        self.k = HR * 4; self.w, self.h = w, h
        self.im = Image.new("RGBA", (int(w * self.k), int(h * self.k)), (0, 0, 0, 0)); self.d = ImageDraw.Draw(self.im)
        yy_, xx_ = np.mgrid[0:self.im.height, 0:self.im.width]
        self.x, self.y = (xx_ + .5) / self.k, (yy_ + .5) / self.k
        self.seed = seed

    def P(self, pts):
        return [(x * self.k, y * self.k) for x, y in pts]

    def poly(self, pts, c):
        self.d.polygon(self.P(pts), fill=c)

    def box(self, x0, y0, x1, y1, c, r=0):
        q = self.P([(x0, y0)])[0] + self.P([(x1, y1)])[0]
        self.d.rounded_rectangle(q, radius=r * self.k, fill=c) if r else self.d.rectangle(q, fill=c)

    def ln(self, pts, c, w=.2):
        self.d.line(self.P(pts), fill=c, width=max(1, int(w * self.k)), joint="curve")

    def ell(self, x, y, r, c, ry=None):
        ry = ry or r; self.d.ellipse(self.P([(x - r, y - ry)])[0] + self.P([(x + r, y + ry)])[0], fill=c)

    def paint(self, pts, col):
        m = Image.new("L", self.im.size, 0); ImageDraw.Draw(m).polygon(self.P(pts), fill=255)
        rgb = np.broadcast_to(np.clip(col, 0, 255), self.x.shape + (3,)).astype(np.uint8)
        self.im.paste(Image.fromarray(rgb, "RGB"), (0, 0), m); self.d = ImageDraw.Draw(self.im)

    def cyl(self, x0, y0, x1, y1, c, x0b=None, x1b=None):
        """Cilindro vertical (o tronco de cono): luz a la izquierda, núcleo oscuro y rebote en el canto derecho."""
        a, b = x0 if x0b is None else x0b, x1 if x1b is None else x1b
        t_ = np.clip((self.y - y0) / max(1e-6, y1 - y0), 0, 1); l_, r_ = x0 + (a - x0) * t_, x1 + (b - x1) * t_
        u = np.clip((self.x - l_) / np.maximum(r_ - l_, 1e-6), 0, 1)
        g = np.interp(u, [0, .1, .24, .36, .6, .86, .95, 1], [.8, 1.25, 1.75, 1.25, .86, .5, .62, .5])
        self.paint([(x0, y0), (x1, y0), (b, y1), (a, y1)], np.array(c, float) * g[..., None] + np.interp(u, [.12, .24, .36], [0, 26, 0])[..., None])

    def wear(self, amount=.5, dirt=(44, 40, 34), low=0.0):
        """Mugre y óxido en manchas; low: cuánto se acumula hacia abajo."""
        n = _grime(self.x.shape, 26, self.seed + 900); n2 = _grime(self.x.shape, 9, self.seed + 901)
        a = np.clip((n * .6 + n2 * .4 - .56) * 5, 0, 1) * amount + np.clip(self.y / self.h - .6, 0, 1) * low
        q = np.asarray(self.im).astype(float).copy(); a = np.clip(a, 0, .85)[..., None]
        q[..., :3] = q[..., :3] * (1 - a) + np.array(dirt, float) * a
        self.im = Image.fromarray(q.astype(np.uint8), "RGBA"); self.d = ImageDraw.Draw(self.im)

    def text(self, s, x, y, c, k=1, small=True):
        """Rótulo en píxeles finales, centrado en x."""
        px_, w_ = (list(mini_px(s, 0, 0)), len(s) * 4 - 1) if small else sign_px(s)
        q = 4 * k; x0, y0 = int(x * HR - w_ * k / 2) * 4, int(y * HR) * 4
        for a, b in px_:
            self.d.rectangle([x0 + a * q, y0 + b * q, x0 + a * q + q - 1, y0 + b * q + q - 1], fill=c)

    def done(self, colors=72):
        return _hd(self.im, int(self.w * HR), int(self.h * HR), colors)


FAR_BASE = AVE_TOP + 2.6                                 # pie de lo que está en la vereda de enfrente
far_props = []                                           # (sprite, x, y) en el tile


def both_tiles(svg):
    return "".join(f'<g transform="translate({off} 0)">{svg}</g>' for off in (0, -TW))


for tx_, seed_ in ((330, 50), (402, 51), (581, 52)):       # plátanos entre local y local, para no tapar los carteles
    t_im = street_tree(FAR_TREE_H, seed_, y_min=5)
    far_props.append((t_im, tx_ - lw(t_im) / 2, FAR_BASE + .2 - lh(t_im)))


def bishop_lamp(arm):
    """Farola neoyorquina de hierro fundido (bishop's crook). arm: -1 si el brazo cae a la izquierda, 1 a la derecha."""
    p = Prop(17, 51, 3); iron, hi = (36, 44, 42), (104, 118, 112); cx = 3.4
    p.cyl(cx - .62, 12, cx + .62, 37, iron, cx - .78, cx + .78)
    for y in (13.4, 24.6, 36.2):                                     # anillos
        p.cyl(cx - 1.15, y, cx + 1.15, y + .8, iron); p.ln([(cx - 1.1, y + .05), (cx + .7, y + .05)], hi, .16)
    p.cyl(cx - .95, 37, cx + .95, 41.6, iron, cx - 1.5, cx + 1.5); p.cyl(cx - 1.75, 41.4, cx + 1.75, 42.4, iron)
    p.cyl(cx - 1.55, 42.4, cx + 1.55, 48.2, iron, cx - 1.9, cx + 1.9)
    for q in (-.9, -.1, .75):                                        # acanaladuras del pedestal
        p.ln([(cx + q, 43), (cx + q * 1.2, 47.8)], (18, 22, 22), .16)
    p.cyl(cx - 2.4, 48.2, cx + 2.4, 49.3, iron); p.cyl(cx - 3, 49.3, cx + 3, 50.7, iron); p.ln([(cx - 2.9, 49.35), (cx + 2, 49.35)], hi, .16)
    t = np.linspace(0, 1, 40)                                        # el cayado
    crook = [(cx, 13)] + [(cx + 4.6 - 4.6 * np.cos(np.pi * a), 6.6 - 5.4 * np.sin(np.pi * a) ** .9) for a in t] + [(cx + 9.2, 8)]
    p.ln([(cx, 12.6), (cx, 6.4)], iron, 1.0); p.ln(crook[1:], iron, .95); p.ln([(x - .15, y - .22) for x, y in crook[3:34]], hi, .2)
    volute = lambda x, y, r, s, n=1.6: [(x + s * r * (1 - a * .8) * np.cos(a * n * 2 * np.pi), y + r * (1 - a * .8) * np.sin(a * n * 2 * np.pi)) for a in np.linspace(0, 1, 34)]
    p.ln(volute(cx + 2.5, 6.9, 1.9, -1), iron, .34); p.ln(volute(cx + 5.4, 4.6, 1.5, 1), iron, .3); p.ln([(cx + .3, 10.6), (cx + 1.6, 8.6)], iron, .34)
    p.ell(cx, 5.7, .62, iron); p.ln([(cx - .1, 5.2), (cx - .1, 3.9)], iron, .3)
    gx = cx + 9.2                                                    # farol: campana de chapa y globo
    p.cyl(gx - .7, 7.6, gx + .7, 8.8, iron); p.paint([(gx - .8, 8.7), (gx + .8, 8.7), (gx + 2.7, 10.7), (gx - 2.7, 10.7)], np.array([44, 54, 51.]) * np.interp(p.x, [gx - 2.6, gx - 1, gx + 2.6], [1.5, 1.7, .6])[..., None])
    p.ln([(gx - 2.8, 10.75), (gx + 2.8, 10.75)], (20, 25, 24), .32)
    p.poly(_smooth([(gx - 2.2, 10.9), (gx + 2.2, 10.9), (gx + 1.8, 13.4), (gx, 14.6), (gx - 1.8, 13.4)], 6), (198, 202, 184)); p.poly(_smooth([(gx - 1.7, 11.1), (gx - .4, 11.1), (gx - .5, 13.2), (gx - 1.3, 12.9)], 5), (240, 242, 226))
    p.ln([(gx + .7, 11), (gx + .6, 14.2)], (150, 156, 144), .16); p.ell(gx, 14.8, .32, iron)
    p.box(cx - 1, 28.6, cx + .9, 31.6, (176, 172, 156)); p.ln([(cx - .7, 29.3), (cx + .6, 29.3)], (70, 68, 64), .18); p.ln([(cx - .7, 30), (cx + .4, 30)], (110, 106, 98), .14)   # volante pegado
    p.wear(.25, (70, 58, 46), .2)
    im = p.done(56)
    return (im, cx) if arm > 0 else (flipped(im), 17 - cx)


# las mismas farolas en las veredas de la calle transversal, en perspectiva y con bruma
cross_l = Image.new("RGBA", (GW * HR, (AVE_TOP + 4) * HR), (0, 0, 0, 0)); lamps_ = {sd: bishop_lamp(-sd) for sd in (-1, 1)}
for zl in np.arange(118, 1500, 95)[::-1]:
    t_h = 1 - np.exp(-(zl - Z0) / 1100)
    for sd, (im_, c_) in lamps_.items():
        k_ = .92 * Z0 / zl; q_ = np.asarray(im_.resize((max(2, round(im_.width * k_)), max(4, round(im_.height * k_))), Image.BOX)).astype(float).copy()
        q_[..., :3] = q_[..., :3] * (1 - t_h) + np.array([196, 210, 186]) * t_h; q_[..., 3] = (q_[..., 3] > 84) * 255
        cross_l.alpha_composite(Image.fromarray(q_.astype(np.uint8), "RGBA"), (max(0, round((VPX + F * sd * (WR + 4) / zl - GX - c_ * k_) * HR)), round((VPY + F * HC / zl) * HR) - q_.shape[0]))
cross_l.info = dict(res=HR); far_props.insert(0, (cross_l, GX, 0))
for lx_, arm_ in ((72, -1), (134, 1), (457, -1), (531.5, 1)):             # entre local y local: no tapan los carteles
    im_, c_ = bishop_lamp(arm_); far_props.append((im_, lx_ - c_, FAR_BASE - lh(im_)))


def traffic_signal():
    """Semáforo de la esquina: columna verde oliva, tres luces con visera, peatonal en rojo y los nombres de las calles."""
    p = Prop(20, 51, 5); g, hi = (46, 54, 44), (128, 138, 116); cx = 14.6
    p.cyl(cx - .8, 3.4, cx + .8, 46, g, cx - .95, cx + .95)
    p.cyl(cx - 1.4, 45, cx + 1.4, 48.6, g, cx - 1.9, cx + 1.9); p.cyl(cx - 2.5, 48.6, cx + 2.5, 50.6, g); p.ln([(cx - 2.4, 48.65), (cx + 1.6, 48.65)], hi, .16)
    for q in (-1.9, 1.7):
        p.box(cx + q, 48.1, cx + q + .5, 48.7, (92, 96, 92))
    p.box(cx - .55, 40.6, cx + .55, 43.4, (34, 40, 33), .2); p.ell(cx + .25, 42, .14, (150, 154, 146))                 # tapa de registro
    p.box(cx - 3.1, 7.5, cx + 3.1, 23.2, (14, 17, 15), .5)                                                            # pantalla de contraste
    p.box(cx - 2.5, 8, cx + 2.5, 22.7, g, .6); p.ln([(cx - 2.35, 8.6), (cx - 2.35, 22.2)], hi, .22)
    for i, (on, off) in enumerate((((240, 62, 52), 1), ((74, 58, 28), 0), ((26, 60, 46), 0))):
        y = 10.6 + i * 4.8
        p.ell(cx, y, 1.95, (12, 14, 13)); p.ell(cx, y + .1, 1.62, on)
        if off:
            p.ell(cx, y + .15, 1.1, (255, 104, 84)); p.ell(cx - .35, y - .1, .5, (255, 208, 190))
        else:
            p.ln([(cx - 1, y + .9), (cx + .9, y + .95)], tuple(int(v * 1.7) for v in on), .24)
        a = np.linspace(np.pi * 1.0, np.pi * 2.0, 20)                                                                 # visera
        p.poly([(cx + 2.15 * np.cos(q), y + 2.2 * np.sin(q)) for q in a] + [(cx + 1.75 * np.cos(q), y - .2 + 1.35 * np.sin(q)) for q in a[::-1]], (22, 26, 22))
        p.ln([(cx + 2.05 * np.cos(q), y + 2.1 * np.sin(q)) for q in a[2:13]], (96, 106, 90), .18)
        if i:
            p.ln([(cx - 2.4, y - 2.4), (cx + 2.4, y - 2.4)], (24, 29, 24), .22)
    # peatonal
    p.box(cx - 3, 29.6, cx + 3, 35.4, (28, 32, 28), .4); p.box(cx - 2.6, 30, cx + 2.6, 35, (10, 11, 11)); p.ln([(cx - 2.9, 29.75), (cx + 2.8, 29.75)], hi, .2)
    p.text("DONT", cx, 30.6, (246, 104, 62), 2); p.text("WALK", cx, 32.8, (246, 104, 62), 2)
    # chapas con los nombres: la esquina de la cabina
    for x0, x1, y, s in ((cx - 5.4, cx + 5.4, 3.2, "LAKE ST"), (.6, cx - .6, 25, "WELLS ST")):
        p.box(x0, y, x1, y + 3.1, (206, 210, 198), .3); p.box(x0 + .22, y + .22, x1 - .22, y + 2.88, (30, 76, 58), .2)
        p.text(s, (x0 + x1) / 2, y + .75, (226, 230, 216), 2)
    p.box(cx - .9, 25.3, cx + .9, 25.8, (90, 96, 88)); p.box(cx - .9, 27.2, cx + .9, 27.7, (90, 96, 88))
    p.box(cx - .85, 37, cx + .7, 38.9, (188, 184, 166)); p.ln([(cx - .6, 37.6), (cx + .4, 37.6)], (120, 44, 40), .22)     # sticker
    p.wear(.2, (66, 56, 44), .2)
    return p.done(96), cx


im_, c_ = traffic_signal(); far_props.append((im_, GX + GW + 3 - c_, FAR_BASE - lh(im_)))


def phone_booth():
    """Cabina neoyorquina de aluminio y vidrio, con la puerta plegadiza entornada. Devuelve (cabina, tubo)."""
    W_, H_ = 14, 27.4; p = Prop(W_, H_, 8); al, hi, dk = (92, 104, 100), (190, 202, 192), (34, 42, 41)
    p.box(.3, 1, W_ - .3, H_ - .1, dk)
    yy_ = np.interp(p.y, [5, 8, 15, 25], [1.0, .74, .5, .34])[..., None]                                              # interior iluminado desde el techo
    p.paint([(1, 5), (W_ - 1, 5), (W_ - 1, 25.6), (1, 25.6)], np.array([196, 236, 206.]) * yy_)
    p.paint([(1, 5), (3.6, 6.2), (3.6, 23.6), (1, 25.6)], np.array([168, 210, 184.]) * yy_ * .82); p.paint([(W_ - 1, 5), (W_ - 3.4, 6.2), (W_ - 3.4, 23.6), (W_ - 1, 25.6)], np.array([150, 192, 170.]) * yy_ * .7)
    p.poly([(1, 25.6), (3.6, 23.6), (W_ - 3.4, 23.6), (W_ - 1, 25.6)], (40, 50, 46)); p.box(3.8, 5.2, W_ - 3.6, 5.8, (246, 255, 240))
    # teléfono público: caja negra, frente cromado, teclado, ranura y visor
    p.box(5.2, 9, 10.3, 18, (54, 74, 64), .2); p.box(5.5, 9.3, 10.1, 17.6, (18, 21, 22), .4); p.box(5.7, 9.5, 9.9, 10.9, (44, 62, 92)); p.ln([(6, 10.2), (9.4, 10.2)], (196, 206, 204), .3)
    p.paint([(5.7, 11.2), (9.9, 11.2), (9.9, 17.3), (5.7, 17.3)], np.array([158, 166, 162.]) * np.interp(p.x + p.y * .2, [7.9, 9.5, 10.6, 11.6, 13], [1.1, 1.3, .95, 1.2, .7])[..., None])
    for i in range(12):
        x, y = 7.7 + i % 3 * .62, 12.6 + i // 3 * .62; p.box(x, y, x + .4, y + .4, (30, 34, 35))
    p.box(7.6, 11.6, 8.5, 12, (120, 214, 150)); p.box(9, 11.6, 9.5, 12, (24, 28, 28)); p.box(7.8, 15.9, 9.3, 16.8, (40, 45, 45))
    p.box(5.9, 11.5, 6.9, 11.9, (110, 118, 116)); p.box(5.9, 15.6, 6.9, 16, (110, 118, 116))                             # horquilla
    p.ln(_smooth_open([(6.4, 16.1), (6, 18.6), (7, 20.2), (8.4, 19.4), (8.8, 17.4)], 8), (142, 150, 146), .28)          # cable blindado
    p.box(4.6, 18.2, 10.8, 18.8, (74, 86, 82)); p.box(4.9, 18.8, 9.4, 20, (150, 138, 84)); p.box(4.9, 19.7, 9.4, 20, (92, 84, 54)); p.ln([(4.6, 18.25), (10.8, 18.25)], hi, .16)   # estante y guía
    # estructura: columnas, travesaños, puerta en acordeón
    for x0, x1 in ((.3, 1.3), (W_ - 1.3, W_ - .3)):
        p.cyl(x0, 4.6, x1, H_ - .6, al)
    for x in (4.9, 10.35):
        p.box(x, 5, x + .42, 25.6, (60, 70, 68)); p.ln([(x + .06, 5), (x + .06, 25.6)], hi, .14)
    for y, h in ((14.6, .55), (20.9, .6)):
        p.box(1.2, y, 5, y + h, al); p.ln([(1.2, y + .08), (5, y + .08)], hi, .16); p.box(10.55, y, W_ - 1.2, y + h, al); p.ln([(10.55, y + .08), (W_ - 1.2, y + .08)], hi, .16)
    for x0, x1 in ((1.25, 4.9), (10.77, W_ - 1.25)):                                                                    # paneles bajos de chapa
        p.paint([(x0, 21.5), (x1, 21.5), (x1, 25.6), (x0, 25.6)], np.array([82, 94, 90.]) * np.interp(p.y, [21.5, 22, 25.6], [1.3, 1, .6])[..., None])
        p.ln([(x0 + .4, 22.2), (x1 - .4, 22.2), (x1 - .4, 25), (x0 + .4, 25), (x0 + .4, 22.2)], (48, 57, 55), .14)
    for pts in ([(1.4, 13.6), (4.6, 6.4), (4.6, 8.6), (1.4, 14.5)], [(10.9, 12), (12.6, 8), (12.6, 8.9), (10.9, 12.9)], [(10.9, 19.6), (12.6, 15.8), (12.6, 17), (10.9, 20.6)]):
        p.poly(pts, (216, 240, 224))                                                                                  # reflejos en los vidrios
    # cartel y techo
    p.box(0, .9, W_, 5.1, (28, 36, 35), .3); p.paint([(.4, 1.4), (W_ - .4, 1.4), (W_ - .4, 4.6), (.4, 4.6)], np.array([42, 92, 74.]) * np.interp(p.y, [1.4, 3, 4.6], [1.25, 1.0, .7])[..., None])
    p.text("PHONE", W_ / 2, 1.85, (226, 250, 230), 2, small=False)
    p.cyl(-.0, .1, W_, 1.0, al); p.ln([(.2, .16), (W_ - .3, .16)], hi, .2); p.box(0, H_ - .8, W_, H_, (50, 56, 54)); p.ln([(0, H_ - .75), (W_, H_ - .75)], (120, 128, 122), .16)
    p.box(11, 16.4, 12.4, 18.4, (184, 170, 118)); p.ln([(11.2, 17), (12.1, 17)], (110, 50, 44), .2); p.ln([(2, 23.8), (2.6, 22.9), (3, 24.2), (3.7, 22.8)], (156, 188, 168), .2)   # sticker y firma
    p.wear(.14, (50, 46, 36), .3)
    h = Prop(3, 8, 9)                                                                                                 # el tubo, aparte: vibra cuando suena
    h.poly(_smooth([(.7, .5), (2.1, .5), (2.2, 1.7), (1.75, 2.1), (1.75, 5.2), (2.2, 5.6), (2.1, 6.8), (.7, 6.8), (.75, 4), (.9, 3.4)], 5), (12, 14, 15)); h.ln([(1.0, .9), (1.0, 6.2)], (122, 134, 130), .24)
    return p.done(128), h.done(12)


booth, handset = phone_booth()
BX, BY = 535.4, FAR_BASE - lh(booth)
far_props.append((booth, BX, BY))
# ring: dos timbrazos cortos y silencio; el tubo tiembla y la luz de adentro sube
WHEEL_CSS.append("@keyframes ring{0%,22%,30%,52%,100%{transform:translate(0,0)}2%,6%,10%,14%,18%,32%,36%,40%,44%,48%{transform:translate(-.4px,-.35px) rotate(-6deg)}"
                 "4%,8%,12%,16%,20%,34%,38%,42%,46%,50%{transform:translate(.4px,-.5px) rotate(6deg)}}"
                 "@keyframes ringlit{0%,24%,30%,54%,100%{opacity:.25}4%,18%,34%,48%{opacity:1}}")
defs.append('<radialGradient id="boothG"><stop offset="0" stop-color="#a8f0c0" stop-opacity=".5"/><stop offset="1" stop-color="#a8f0c0" stop-opacity="0"/></radialGradient>')
RING = (f'<g transform="translate({BX + 4.95:.2f} {BY + 10.3:.2f})"><g style="transform-origin:1.4px 3.6px;animation:ring 3.6s infinite linear">{image(handset, 0, 0)}</g></g>'
        f'<ellipse cx="{BX + 7:.1f}" cy="{BY + 13:.1f}" rx="13" ry="15" fill="url(#boothG)" style="animation:ringlit 3.6s infinite linear"/>')


# (misma animación que la capa de los carteles: van pegadas a la vereda de enfrente)
far_svg = "".join(f'<ellipse cx="{x + lw(im) / 2:.1f}" cy="{FAR_BASE - .1:.1f}" rx="{min(8, lw(im) * .42):.1f}" ry=".8" fill="#05080a" opacity=".35"/>' if lw(im) < 15 else "" for im, x, y in far_props)
far_svg += "".join(image(im, x, y) for im, x, y in far_props) + RING + f'<ellipse cx="{GX + GW + 3}" cy="{FAR_BASE - 40.4:.1f}" rx="7" ry="6" fill="url(#sirR)" opacity=".5"/>'
body.append(f'<g style="{tile_track}"><g style="{WALK_VIS}">{both_tiles(far_svg)}</g></g>')

# ------------------------------------------------ un auto dobla en la esquina y se pierde por la calle
def eff(t):
    return t if t < F0 else (F0 if t < F1 else t - (F1 - F0))


def tile_g(t):                                         # desplazamiento (sin módulo) del tile en el tiempo t
    return TILE0 + NEAR_SPEED * eff(t)


TURN_COL = (196, 150, 40)                              # un taxi amarillo, para que se distinga
T_IN, T_TURN, T_GONE = 15.0 + SHIFT, 17.0 + SHIFT, 19.8 + SHIFT                 # con la esquina a la vista
LANE_Y = NEAR_LANE                                     # carril cercano (va hacia la derecha)
X_LANE = WR * .5                                       # carril de ida de la calle transversal
z_a = F * HC / (LANE_Y - VPY)
x_turn = VPX + F * X_LANE / z_a                        # en coordenadas del tile
scr_turn = (tile_g(T_TURN) + x_turn) % TW
x_start = -40 + x_turn - scr_turn + NEAR_SPEED * (T_TURN - T_IN)
side = taxi_side(76, TURN_COL)
rear = vehicle_end(24, TURN_COL, rear=True, res=HR, sign=True); rear.info = dict(res=HR)
ka, kb = nid("turnA"), nid("turnB")
css.append(f"@keyframes {ka}{{0%,{pct(T_IN):.3f}%{{transform:translate({x_start:.1f}px,{LANE_Y}px);opacity:0}}"
           f"{pct(T_IN) + .001:.3f}%{{opacity:1;transform:translate({x_start:.1f}px,{LANE_Y}px)}}"
           f"{pct(T_TURN - .5):.3f}%{{opacity:1;transform:translate({x_turn - 3:.1f}px,{LANE_Y}px)}}"
           f"{pct(T_TURN):.3f}%{{opacity:1;transform:translate({x_turn:.1f}px,{LANE_Y}px)}}"
           f"{pct(T_TURN) + .001:.3f}%,100%{{opacity:0;transform:translate({x_turn:.1f}px,{LANE_Y}px)}}}}")
frames = [f"0%,{pct(T_TURN) - .001:.3f}%{{opacity:0;transform:translate({x_turn:.1f}px,{LANE_Y}px) scale(1)}}"]
kz = np.log(3200 / z_a) / (T_GONE - T_TURN)
for i in range(17):
    t = T_TURN + (T_GONE - T_TURN) * i / 16
    z = z_a * np.exp(kz * (t - T_TURN))
    haze_t = 1 - np.exp(-max(z - Z0, 0) / 1100)
    op = max(0.0, 1 - haze_t * 1.05) if i < 16 else 0
    frames.append(f"{pct(t):.3f}%{{opacity:{op:.2f};transform:translate({VPX + F * X_LANE / z:.2f}px,"
                  f"{VPY + F * HC / z:.2f}px) scale({z_a / z:.4f})}}")
frames.append(f"100%{{opacity:0;transform:translate({VPX:.1f}px,{VPY}px) scale(.02)}}")
css.append(f"@keyframes {kb}{{{''.join(frames)}}}")
# mientras está más cerca que la vereda de enfrente va por delante del carril lejano (turn_front); después, detrás
t_far = T_TURN + np.log(F * HC / (AVE_TOP + 2.5 - VPY) / z_a) / kz
WHEEL_CSS.append(f"@keyframes turnF{{0%,{pct(t_far):.3f}%{{opacity:1}}{pct(t_far) + .001:.3f}%,100%{{opacity:0}}}}")
WHEEL_CSS.append(f"@keyframes turnB{{0%,{pct(t_far):.3f}%{{opacity:0}}{pct(t_far) + .001:.3f}%,100%{{opacity:1}}}}")
turn_side = (f'<g style="animation:{ka} {T}s infinite linear">{ground_shadow(76, -38)}{image(side, -lw(side) / 2, -lh(side) + 2)}'
            f'{spinning_wheels(side, (x_turn - x_start) / (T_TURN - T_IN), -lw(side) / 2, -lh(side) + 2)}</g>')
turn_rear = (f'<g style="animation:{kb} {T}s infinite linear">{image(rear, -lw(rear) / 2, -lh(rear))}</g>')
# va solo en la copia del tile que está en pantalla durante el giro (sin vuelta del tile en esa ventana)
assert int(tile_g(T_IN) // TW) == int(tile_g(T_GONE) // TW), "el tile da la vuelta durante el giro del taxi"
copy_off = round((scr_turn - (tile_g(T_TURN) % TW) - x_turn) / TW) * TW
trk = track(TILE0, NEAR_SPEED, TW, 0, 0)
turn_front, turn_back = (f'<g style="{trk}"><g style="{WALK_VIS}"><g transform="translate({copy_off} 0)" style="animation:{k_} {T}s infinite linear">{g_}</g></g></g>'
                         for k_, g_ in (("turnF", turn_side + turn_rear), ("turnB", turn_rear)))
body.append(turn_back)

# ============================================================ extras: la gente de la calle
# Mismo criterio que los protagonistas (dibujo a 4x, telas con caída, luz de adelante y arriba) pero con
# ropa de oficina e invierno de fines de los 90, paleta apagada y sin brillo de cuero: acompañan, no compiten.
def _ramp(c):
    return [_sh(c, k, a) for k, a in ((.42, 0), (.62, 0), (.86, 1), (1.08, 3), (1.3, 7), (1.55, 14), (1.8, 26))]


def _tela(d, point, shade, ramp, ns=30, nv=24):
    """Superficie de tela: point(s, v) -> (x, y), shade(s, v) -> 0..1, con los tonos planos de ramp."""
    g = [[point(i / ns, j / nv) for i in range(ns + 1)] for j in range(nv + 1)]
    for j in range(nv):
        for i in range(ns):
            c = ramp[int(np.clip(shade((i + .5) / ns, (j + .5) / nv) * len(ramp), 0, len(ramp) - 1))]
            d.polygon([g[j][i], g[j][i + 1], g[j + 1][i + 1], g[j + 1][i]], fill=c, outline=c)


def civ_head(d, o, u, hx, hy, phase):
    """Cabeza de perfil, mirando a la izquierda, con planos de luz. (hx, hy): centro del cráneo; u: unidad."""
    P = lambda pts: [(hx + x * u, hy + y * u) for x, y in pts]
    poly = lambda pts, c: d.polygon(P(pts), fill=c)
    ell = lambda x, y, rx, ry, c: d.ellipse(P([(x - rx, y - ry)])[0] + P([(x + rx, y + ry)])[0], fill=c)
    line = lambda pts, c, w=.09: d.line(P(pts), fill=c, width=max(1, int(w * u)), joint="curve")
    fem, sk, hr, st = o.get("fem"), o["skin"], o["hair"], o["style"]
    hi, sh, dp, dk = _sh(sk, 1.08, 7), _sh(sk, .82), _sh(sk, .64), _sh(sk, .42)
    HH, HS = _sh(hr, 1.35, 22), _sh(hr, .6)
    flow = .16 * np.sin(4 * np.pi * phase + 1)
    # pelo que cae por detrás del cuello
    if st == "long":
        poly(_smooth([(.1, -1.2), (1.5, -1.0), (1.75, .6), (1.85 + flow, 2.4), (1.5 + flow, 4.0), (.9 + flow, 4.1), (.35, 2.8), (.2, .8)], 6), HS)
        for q in (.55, .95, 1.35):
            line([(q, .2), (q + .15, 2.0), (q + .1 + flow, 3.7)], hr, .22)
        line([(1.2, -.4), (1.42, 1.4), (1.35 + flow, 3.2)], HH, .1)
    elif st == "pony":
        poly(_smooth([(1.2, -1.1), (2.0, -.9), (2.35 + flow, .6), (2.15 + flow * 2, 2.5), (1.8 + flow * 2, 2.2), (1.7, .4)], 6), hr)
        line([(1.6, -.8), (2.1 + flow, .5), (2.02 + flow * 2, 2.0)], HH, .1); ell(1.42, -.95, .2, .28, HS)
    # cuello
    nw = .78 if fem else 1.0
    poly([(-.52 * nw, .9), (.9 * nw, .5), (1.0 * nw, 3.3), (-.6 * nw, 3.3)], sh)
    poly([(-.52 * nw, 1.2), (.7 * nw, .9), (.5 * nw, 1.75), (-.5 * nw, 2.0)], dp)
    # cráneo y perfil
    ell(.12, -.35, 1.46, 1.62, sk)
    if fem:
        prof = [(-.9, -1.7), (-1.2, -1.35), (-1.33, -.9), (-1.36, -.5), (-1.28, -.2), (-1.38, .08), (-1.62, .44), (-1.6, .55), (-1.42, .64),
                (-1.42, .74), (-1.55, .88), (-1.44, .97), (-1.51, 1.08), (-1.36, 1.2), (-1.38, 1.3), (-1.42, 1.5), (-1.28, 1.68), (-1.0, 1.7),
                (-.3, 1.42), (.42, 1.1), (.66, .7), (.8, 0), (.6, -1.6)]
    else:
        n = o.get("nose", 1.0)
        prof = [(-.9, -1.75), (-1.2, -1.4), (-1.34, -.95), (-1.42, -.55), (-1.46, -.4), (-1.36, -.18), (-1.42, 0), (-1.6 * n, .28), (-1.76 * n, .5),
                (-1.72 * n, .6), (-1.46, .7), (-1.44, .8), (-1.52, .92), (-1.44, .99), (-1.49, 1.08), (-1.4, 1.2), (-1.42, 1.32),
                (-1.5, 1.45), (-1.48, 1.66), (-1.34, 1.82), (-1.05, 1.86), (-.3, 1.6), (.42, 1.22), (.66, .8), (.8, 0), (.6, -1.6)]
    poly(prof, sk)
    poly([(-1.2, -1.3), (-1.33, -.9), (-1.36, -.55), (-1.05, -.6), (-.85, -1.3)], hi)
    poly([(-1.38, .02), (-1.6, .46), (-1.44, .46), (-1.28, .05)], hi)
    poly([(-1.02, .3), (-.4, .18), (-.25, .4), (-.92, .52)], hi)
    poly([(-.85, .64), (-.1, .5), (.5, .5), (.4, 1.04), (-.35, 1.28), (-.7, 1.1)], _sh(sk, .92))
    poly([(-1.0, 1.7 if fem else 1.86), (-.3, 1.42 if fem else 1.6), (.42, 1.12 if fem else 1.22), (.6, .8), (.3, .95), (-.4, 1.28 if fem else 1.4), (-1.05, 1.52 if fem else 1.66)], _sh(sk, .76))
    poly([(-1.6, .56), (-1.44, .68), (-1.26, .6), (-1.38, .48)], dp)
    lip = _mix(sk, (134, 44, 48), .62) if fem else _mix(sk, (104, 50, 46), .45)
    line([(-1.5, .93), (-1.06, 1.0)], lip if fem else dk, .17 if fem else .09)
    if o.get("age"):
        for q in (-1.12, -.9):
            line([(-1.24, q), (-.7, q - .07)], sh, .06)
        line([(-1.16, .64), (-.98, .86), (-.98, 1.08)], dp, .08); line([(-.62, .2), (-.32, .3)], dp, .06)
    # barba o bigote
    bc = _mix(hr, sk, .12)
    if o.get("beard"):
        poly([(-1.46, 1.16), (-1.5, 1.7), (-1.34, 2.0), (-1.0, 2.04), (-.25, 1.72), (.44, 1.28), (.42, -.1), (.12, -.1), (.02, .66), (-.5, .92), (-.92, .84), (-1.02, 1.1)], bc)
        poly([(-1.52, .72), (-1.0, .74), (-.86, 1.04), (-1.04, 1.02), (-1.46, .88)], bc)
        poly([(-1.4, 1.86), (-1.0, 2.04), (-.25, 1.72), (.44, 1.28), (.42, 1.02), (-.3, 1.42), (-1.0, 1.76)], _sh(bc, .66))
        line([(-1.1, 1.36), (-.5, 1.24), (.05, .86)], _sh(bc, 1.3, 12), .1)
    elif o.get("mustache"):
        poly([(-1.58, .84), (-1.46, .68), (-1.0, .76), (-.88, 1.02), (-1.2, .9)], bc)
    # oreja
    ell(.5, .06, .28, .44, sh); ell(.47, .02, .21, .35, sk); ell(.53, .05, .12, .24, dp)
    # ojo y ceja
    poly([(-1.32, -.3), (-.72, -.36), (-.66, .06), (-1.26, .1)], sh)
    line([(-1.24, -.1), (-.82, -.14)], (232, 226, 216), .14); ell(-1.12, -.1, .1, .11, (34, 26, 24))
    line([(-1.32, -.2), (-.76, -.24)], dk, .1)
    line([(-1.42, -.46), (-1.0, -.62), (-.62, -.5)], _mix(_sh(hr, .8), sk, .3) if fem else _sh(hr, .72), .1 if fem else .18)
    # peinado
    crown = [(-1.12, -1.36), (-.96, -1.8), (-.4, -2.1), (.3, -2.14), (1.0, -1.86), (1.5, -1.2), (1.64, -.45)]
    side = [(1.5, .3), (1.18, .92), (.88, .98), (.82, .28), (.76, -.3), (.42, -.52), (.16, -.48), (.12, .24), (-.05, .28), (-.1, -.55), (-.32, -1.04)]
    if st in ("short", "slick", "side"):
        poly(crown + side, hr); poly([(.76, -.3), (1.64, -.45), (1.5, .3), (1.18, .92), (.88, .98), (.82, .28)], HS)
        for j in range(6):
            t = j / 5
            line([(-1.02 + .3 * t, -1.44 + .12 * t), (-.4 + .3 * t, -1.94 + .5 * t), (.4 + .2 * t, -1.96 + .7 * t), (1.34 - .1 * t, -1.1 + .9 * t)],
                 _mix(hr, HH, .75 if st == "slick" else .5) if j % 3 == 0 else _mix(hr, HS, .5), .09)
    elif st == "crop":                                               # rapado al ras, con la línea bien marcada
        poly([(x * .985, y * .97) for x, y in crown] + side, _mix(hr, sk, .1)); poly([(.76, -.3), (1.6, -.45), (1.46, .3), (1.16, .9), (.88, .96), (.82, .28)], HS)
        line([(-.7, -1.72), (.1, -1.98), (.9, -1.72)], HH, .13)
    elif st == "bald":
        poly([(.5, -.9), (1.45, -1.0), (1.6, -.45), (1.48, .3), (1.16, .92), (.88, .98), (.82, .28), (.76, -.3), (.42, -.5), (.16, -.46), (.12, .2), (-.02, .2), (0, -.6)], hr)
        line([(.5, -.7), (1.4, -.7)], HH, .1); ell(-.35, -1.55, .42, .16, _sh(sk, 1.14, 14))
    elif st == "curly":
        rh = random.Random(o.get("seed", 5))
        poly([(-.9, -1.35), (-.6, -1.95), (.3, -2.2), (1.1, -1.85), (1.6, -.9), (1.6, .2), (1.2, 1.0), (.92, 1.02), (.84, .3), (.78, -.35), (.16, -.46), (.12, .3), (-.06, .3), (-.1, -.6)], HS)
        for _ in range(26):
            a_, r_ = rh.uniform(-3.1, .55), rh.uniform(.4, 1.0)
            x, y = .2 + 1.38 * r_ * np.cos(a_), -.7 + 1.42 * r_ * np.sin(a_)
            if y < np.interp(x, [-1.3, -.4, .1, .8, 1.5], [-1.2, -1.05, -.75, -.5, .5]):
                r_ = rh.uniform(.26, .4); ell(x, y, r_, r_, hr); d.arc(P([(x - r_ * .6, y - r_ * .6)])[0] + P([(x + r_ * .6, y + r_ * .6)])[0], 180, 310, fill=HH, width=max(1, int(.1 * u)))
    else:                                                            # largos, melena, rodete, colita: raya al costado
        poly([(-1.1, -1.2), (-1.06, -1.7), (-.5, -2.12), (.3, -2.2), (1.05, -1.92), (1.55, -1.2), (1.68, -.4), (1.56, .5)]
             + ([(1.5, 1.5), (1.3, 1.95), (.3, 1.8), (.02, 1.2)] if st == "bob" else [(1.5, 1.0), (.8, 1.0)] if st == "long" else [(1.2, .85), (.86, .7)])
             + [(.2, .5), (-.02, -.3), (-.36, -.9), (-.8, -1.1)], hr)
        poly([(.9, -.6), (1.66, -.6), (1.56, .5)] + ([(1.5, 1.5), (1.3, 1.95), (.7, 1.88)] if st == "bob" else [(1.2, .85), (.86, .7)]), HS)
        for j in range(5):
            t = j / 4
            line([(-.75 + .25 * t, -1.28 - .1 * t), (-.1 + .2 * t, -1.96 + .5 * t), (.8 + .1 * t, -1.6 + .6 * t), (1.3, -.6 + .7 * t)], HH if j == 1 else _mix(hr, HS if j % 2 else HH, .45), .09)
        if st == "bob":
            line([(.35, -.4), (.5, .7), (.42, 1.6)], HH, .1)
        if st == "bun":
            ell(1.55, -1.25, .66, .62, hr); ell(1.62, -1.12, .5, .46, HS); d.arc(P([(1.1, -1.7)])[0] + P([(2.0, -.8)])[0], 180, 320, fill=HH, width=max(1, int(.12 * u)))
    # anteojos
    if o.get("shades"):
        poly([(-1.56, -.36), (-.6, -.42), (-.6, .2), (-1.36, .28), (-1.52, .14)], (8, 9, 11)); line([(-1.44, -.24), (-.76, -.3)], (92, 104, 108), .1)
        line([(-.62, -.26), (.4, -.2)], (12, 12, 14), .12)
    elif o.get("glasses"):
        d.ellipse(P([(-1.44, -.38)])[0] + P([(-.72, .3)])[0], outline=o["glasses"], width=max(1, int(.11 * u))); line([(-.72, -.14), (.4, -.12)], o["glasses"], .1)
    # sombreros y audífonos
    if o.get("beanie"):
        r_ = _ramp(o["beanie"])
        poly(_smooth([(-1.3, -.78), (-1.24, -1.5), (-.6, -2.25), (.3, -2.42), (1.2, -2.0), (1.66, -1.1), (1.66, -.4), (.2, -.62)], 6), r_[2])
        poly(_smooth([(-1.1, -1.2), (-.6, -2.1), (.2, -2.3), (.1, -1.6), (-.5, -1.1)], 6), r_[4])
        poly([(-1.4, -.62), (-1.36, -1.12), (1.68, -.92), (1.7, -.26)], r_[3])
        for q in np.arange(-1.2, 1.7, .3):
            line([(q, -1.06 + (q + 1.2) * .06), (q + .02, -.64 + (q + 1.2) * .12)], r_[1], .07)
    if o.get("flatcap"):
        r_ = _ramp(o["flatcap"])
        poly(_smooth([(-1.9, -.98), (-1.5, -1.5), (-.4, -2.12), (.8, -2.02), (1.64, -1.3), (1.6, -.72), (.2, -.92)], 6), r_[2])
        poly(_smooth([(-1.5, -1.36), (-.4, -2.02), (.5, -1.98), (-.3, -1.5)], 6), r_[4]); line([(-2.02, -.9), (-1.2, -1.02), (1.56, -.74)], r_[0], .16)
    if o.get("policecap"):
        poly([(-1.5, -1.9), (-1.0, -2.6), (.6, -2.72), (1.9, -2.2), (1.72, -1.6), (1.5, -.9), (-1.24, -.98)], (22, 27, 42))
        poly([(-1.4, -1.95), (-.9, -2.48), (.5, -2.58), (.2, -2.2)], (50, 60, 84)); poly([(-1.3, -1.4), (1.6, -1.28), (1.52, -.84), (-1.26, -.94)], (10, 11, 15))
        poly([(-1.2, -1.02), (-2.2, -.66), (-2.1, -.5), (-1.1, -.74)], (12, 12, 15)); line([(-2.1, -.68), (-1.3, -.96)], (88, 94, 104), .07); ell(-1.02, -1.84, .24, .32, (190, 158, 82))
    if o.get("phones"):
        d.arc(P([(-.75, -2.4)])[0] + P([(1.55, 1.4)])[0], 196, 300, fill=(26, 28, 31), width=max(1, int(.2 * u))); ell(.48, .02, .46, .58, (24, 26, 29)); ell(.42, -.05, .26, .34, (94, 98, 100))
    if o.get("earpiece"):
        line([(.5, .3), (.7, .8), (.55, 1.3), (.8, 1.8), (.7, 2.4)], (206, 208, 198), .1)


def civ(H_, o, phase=0.0, amp=.36, res=HR, legs=None, arms=None, anchor=.5, extra=None):
    """Persona de perfil caminando a la izquierda. o: cuerpo, ropa y accesorios (ver CAST).
    legs / arms: ángulos fijos para poses; extra(d, Q, Hs): dibujo adicional sobre la figura.
    El raster lleva en info su escala y su desplazamiento: ocupa el mismo lugar nominal que las figuras de antes."""
    K = 4 if res >= HR else 6
    Hs = H_ * res * K
    Wc, pad = int(1.0 * H_ * res) * K, int(np.ceil(.14 * H_)) * res * K
    im = Image.new("RGBA", (Wc, int(H_ * res + 2) * K + pad), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    fem, cx = o.get("fem"), Wc / 2
    fine = res >= HR
    px = lambda f: max(1, int(round(f * Hs)))
    rm = _ramp(o["coat"]); lin = _ramp(o.get("lining", _sh(o["coat"], .55))); pr = _ramp(o["pants"]); sr = _ramp(o.get("shoe", (30, 27, 26)))
    gloss = o.get("gloss", 0.0)
    posed = legs is not None
    legs = legs or gait_legs(phase, .43, amp)
    drop = max(0.0, .43 - max(.205 * np.cos(t) + .225 * np.cos(t - k) for t, k in legs))
    hip = .52 + drop
    X = lambda x, y=.5: cx + (x - (.52 - min(y, .52)) * .022) * Hs
    Y = lambda y: pad + (y + drop) * Hs
    Q = lambda x, y: (X(x, y), Y(y))
    poly = lambda pts, c: d.polygon([Q(*p) for p in pts], fill=c)
    line = lambda pts, c, w=.006: d.line([Q(*p) for p in pts], fill=c, width=px(w), joint="curve")
    dot = lambda x, y, r, c: d.ellipse([X(x, y) - r * Hs, Y(y) - r * Hs, X(x, y) + r * Hs, Y(y) + r * Hs], fill=c)
    joints = []
    for t, k in legs:
        kx, ky = -.205 * np.sin(t), .52 + .205 * np.cos(t)
        joints.append((kx, ky, kx - .225 * np.sin(t - k), ky + .225 * np.cos(t - k), t, k))
    w2 = 4 * np.pi * phase
    bare = o.get("bare")                                             # piernas descubiertas (medias)

    def leg(i, m):
        kx, ky, ax, ay, t, k = joints[i]
        pc = [_sh(c, m) for c in pr]; sc = [_sh(c, m) for c in sr]
        w = (.074, .054, .034) if bare else (.082, .062, .05) if fem else (.096, .074, .062)
        for off, f, c in ((.0, 1.0, pc[1]), (-.007, .8, pc[2]), (-.014, .45, pc[3])):
            limb(d, Q(off, .52), Q(kx + off, ky), w[0] * f * Hs, w[1] * f * Hs, c); limb(d, Q(kx + off, ky), Q(ax + off * .8, ay), w[1] * f * Hs, w[2] * f * Hs, c)
        if not bare:
            line([(-.026, .54), (kx - .022, ky), (ax - .017, ay - .02)], pc[5], .005)      # raya planchada
            for q in (-.012, .012):
                line([(kx - .024, ky + q), (kx + .02, ky + q + .014)], pc[0], .005)
            line([(ax + (kx - ax) * .27 + .014, ay + (ky - ay) * .27), (ax + (kx - ax) * .16 - .018, ay + (ky - ay) * .16)], pc[0], .005)               # quiebre sobre el zapato
        pit = 0.0 if posed else float(np.arcsin(np.clip((max(joints[0][3], joints[1][3]) - ay) / .085, 0, .62)))   # el pie en el aire apunta abajo
        F = lambda x, y, l=0.0: (ax + (x * np.cos(pit) + y * np.sin(pit)) * .78, ay + y * np.cos(pit) - x * np.sin(pit) * .78)
        kind = o.get("shoes", "oxford")
        if kind == "heel":
            poly([F(.026, -.022), F(-.02, -.014), F(-.07, .02, .7), F(-.106, .034, 1), F(-.106, .046, 1), F(-.04, .046, .5), F(.004, .02), F(.026, .016)], sc[2])
            poly([F(.012, .01), F(.03, .0), F(.028, .049), F(.018, .049)], sc[1]); line([F(-.02, -.012), F(-.07, .022, .7)], sc[5], .006)
            if o.get("boot"):
                limb(d, Q(ax + (kx - ax) * .62, ay + (ky - ay) * .62), Q(ax, ay), .046 * Hs, .038 * Hs, sc[2]); line([(ax + (kx - ax) * .6 - .014, ay + (ky - ay) * .6), (ax - .012, ay - .01)], sc[5], .006)
        else:
            if kind == "boot":
                limb(d, Q(ax + (kx - ax) * .3, ay + (ky - ay) * .3), Q(ax, ay), .062 * Hs, .056 * Hs, sc[2])
            top = _smooth([F(.034, -.028), F(-.03, -.028), F(-.068, -.002, .6), F(-.11, .014, 1), F(-.118, .036, 1), F(.036, .036)], 5)
            poly(top, sc[2]); poly([F(-.03, -.024), F(-.066, .0, .6), F(-.1, .016, 1), F(-.05, .014, .5)], sc[4])
            sole = _sh((206, 204, 194), m) if kind == "sneaker" else sc[0]
            poly([F(-.12, .03, 1), F(-.04, .034, .5), F(.038, .03), F(.038, .05), F(-.04, .05, .5), F(-.12, .049, 1)], sole)
            if kind != "oxford" and fine:
                for q in (-.05, -.034, -.018):
                    line([F(q, -.014 + (q + .034) * -.5, .5), F(q + .012, -.004, .5)], sc[5], .004)

    waist_b = .056 if fem else .072
    bulk = o.get("bulk", 0.0)
    yt = [.158, .19, .235, .3, .37, .43]
    if fem:
        fr, bk = [-.03, -.054, -.082, -.07, -.054, -.058], [.038, .062, .068, .056, .05, .064]
    else:
        fr, bk = [-.036, -.07, -.09, -.092, -.086, -.08], [.05, .08, .092, .086, .074, .072]
    fr = [v - bulk for v in fr]; bk = [v + bulk for v in bk]
    hem = o.get("hem", .52)
    tail = hem > .56
    y_end = .43 if tail else hem

    def skirt(far):
        """Faldón del abrigo: sigue el paso; far: el lado de atrás, del que se ve el forro."""
        mv = min(1.0, amp / .25); L = (hem - .43) / .47
        e = joints[1 if far else 0]
        closed = o.get("closed")
        kf = min(joints[0][0], joints[1][0]) if closed else e[0]
        kb = max(joints[0][0], joints[1][0])

        def pt(s, v):
            y = .43 + (hem - .43) * v
            xf = fr[-1] * (1 - v) + (min(-.05, kf - .03) if closed else -.06 + .55 * kf - (.02 if far else 0)) * v
            xb = bk[-1] + (.03 + o.get("flare", .03)) * v ** 1.2 * (L + .35) + (max(0, kb - .02) * .5 + .05 * mv * L) * v ** 1.5 + .012 * mv * v * np.sin(w2 - 4 * v + (.6 if far else 0))
            if closed:
                xb = max(bk[-1] + .008 * v, kb + .034) * v + bk[-1] * (1 - v)
            return Q(xf + (xb - xf) * s + .005 * v * np.sin(2 * np.pi * 3 * s + w2), y - .028 * mv * s * v * L + .006 * v * np.sin(2 * np.pi * 2 * s - w2))

        def sd(s, v):
            c = np.cos(2 * np.pi * (2.6 * s ** .9 - .2 * v) + .4 * np.sin(w2 + 2 * s))
            if far:
                return .3 + .12 * c
            return .48 + (.13 + .12 * gloss) * c * (.4 + .6 * v) - .26 * max(0, s - .55) - (.1 if v > .95 else 0) + .1 * (s < .12)
        _tela(d, pt, sd, lin if far else rm, 34 if fine else 16, 22 if fine else 10)
        if not far:
            if not closed:
                d.line([pt(0, q) for q in np.linspace(0, 1, 12)], fill=rm[5], width=px(.006), joint="curve")
            d.line([pt(s, .985) for s in np.linspace(0, 1, 18)], fill=rm[1], width=px(.006), joint="curve")

    aw = (.074, .056, .044) if fem else (.092, .07, .056)
    if o.get("sleeveless"):
        aw = (.05, .042, .032)
    aw = tuple(v + bulk for v in aw)
    ar = _ramp(o["skin"]) if o.get("sleeveless") else rm

    def arm(near):
        m = 1.0 if near else .66
        fixed = (arms or {}).get("near" if near else "far") or (o.get("pose") if near else None)
        al = (-1 if near else 1) * legs[0][0] * .42
        be = al + .22 + .3 * max(0, al)
        if fixed:
            al, be = fixed[0] + .03 * np.sin(w2), fixed[1] + .03 * np.sin(w2)
        sx, sy = .008, .205
        ex, ey = sx - .155 * np.sin(al), sy + .155 * np.cos(al)
        fo = .145 * (fixed[2] if fixed and len(fixed) > 2 else 1)
        hx, hy = ex - fo * np.sin(be), ey + fo * np.cos(be)
        tone = [_sh(c, m) for c in ar]
        for off, f, i in ((0, 1.0, 1), (-.007, .78, 2), (-.015, .44, 3 + (gloss > .5))):
            limb(d, Q(sx + off, sy), Q(ex + off, ey), aw[0] * f * Hs, aw[1] * f * Hs, tone[i]); limb(d, Q(ex + off, ey), Q(hx + off, hy), aw[1] * f * Hs, aw[2] * f * Hs, tone[i])
        if not o.get("sleeveless"):
            line([(sx - .028, sy), (sx - .03 + (ex - sx) * .6, sy + (ey - sy) * .6)], tone[5], .005)
            for q in (-.016, .004):
                line([(ex - .022, ey + q), (ex + .024, ey + q + .01)], tone[0], .005)
        ux, uy = -np.sin(be), np.cos(be)
        at = lambda a_, c_: (hx + ux * a_ - uy * c_, hy + uy * a_ + ux * c_)
        sk = _ramp(o.get("gloves", o["skin"])); sk = [_sh(c, m) for c in sk]
        poly([at(0, -.018), at(0, .018), at(.02, .025), at(.044, .02), at(.054, .004), at(.05, -.012), at(.024, -.02)], sk[3])
        line([at(.018, .02), at(.036, .008)], sk[1], .006); line([at(.004, .014), at(.02, .021), at(.04, .017)], sk[5], .004)
        if not o.get("sleeveless"):
            line([at(-.002, -aw[2] * .52), at(-.002, aw[2] * .52)], tone[0], .008)
            if o.get("cuff") and near:
                line([at(.006, -.022), at(.006, .022)], (206, 208, 200), .007)
        return at(.036, .004) if near else at(.036, .004)

    def carry(x, y, it, m=1.0):
        """Lo que cuelga de la mano: cuelga siempre a plomo."""
        k_, c = it; r_ = [_sh(q, m) for q in _ramp(c)]
        if k_ == "briefcase":
            line([(x - .024, y + .024), (x - .02, y - .002), (x + .02, y - .002), (x + .024, y + .024)], r_[0], .01)
            poly([(x - .092, y + .022), (x + .092, y + .022), (x + .096, y + .138), (x - .096, y + .138)], r_[2]); poly([(x - .092, y + .022), (x + .092, y + .022), (x + .09, y + .062), (x - .09, y + .062)], r_[3])
            line([(x - .092, y + .024), (x + .092, y + .024)], r_[5], .006); line([(x - .09, y + .064), (x + .09, y + .064)], r_[0], .005)
            for q in (-.05, .05):
                dot(x + q, y + .064, .008, (176, 150, 92))
        elif k_ == "handbag":
            line([(x - .03, y + .05), (x - .014, y - .004), (x + .016, y - .004), (x + .032, y + .05)], r_[1], .008)
            poly(_smooth([(x - .05, y + .046), (x + .05, y + .046), (x + .062, y + .12), (x - .062, y + .12)], 3), r_[2]); poly([(x - .048, y + .05), (x + .03, y + .05), (x + .0, y + .086), (x - .046, y + .08)], r_[4]); dot(x, y + .08, .007, (180, 156, 98))
        elif k_ == "umbrella":
            line([(x + .012, y - .03), (x - .006, y - .04), (x - .01, y - .02)], (120, 84, 52), .009); limb(d, Q(x - .008, y + .02), Q(x - .02, y + .24), .028 * Hs, .01 * Hs, r_[2]); line([(x - .014, y + .02), (x - .024, y + .22)], r_[5], .005); line([(x - .02, y + .24), (x - .022, y + .275)], (150, 152, 150), .006)
    # ------------------------------ de atrás hacia adelante
    if o.get("backpack"):
        r_ = _ramp(o["backpack"]); b_ = bk[2]
        poly(_smooth([(b_ - .03, .18), (b_ + .06, .185), (b_ + .092, .25), (b_ + .086, .39), (b_ - .02, .41)], 5), r_[2]); poly([(b_ + .02, .3), (b_ + .086, .3), (b_ + .08, .385), (b_ + .016, .39)], r_[3]); line([(b_ - .02, .188), (b_ + .05, .19), (b_ + .082, .245)], r_[5], .006)
    fx_, fy_ = arm(False)
    if o.get("far_item"):
        carry(fx_, fy_, o["far_item"], .72)
    if tail and not o.get("closed"):
        skirt(True)
    leg(1, .68); leg(0, 1.0)
    if o.get("skirt"):                                               # pollera tubo debajo del saco
        r0, h0, c0 = rm, hem, o.get("closed")
        rm, hem_s = _ramp(o["skirt"]), o.get("skirt_hem", .7)
        kf, kb = min(joints[0][0], joints[1][0]), max(joints[0][0], joints[1][0])
        q_ = (hem_s - .52) / .205
        _tela(d, lambda s, v: Q((-.058 * (1 - v) + min(-.046, kf * q_ - .03) * v) * (1 - s) + (.07 * (1 - v) + max(.05, kb * q_ + .034) * v) * s, .44 + (hem_s - .44) * v),
              lambda s, v: .5 + .14 * np.cos(2 * np.pi * (1.3 * s - .1)) - .24 * max(0, s - .5), rm, 20, 12)
        rm = r0
    if tail:
        skirt(False)

    def tpt(s, v):
        y = .158 + (y_end + .004 - .158) * v
        a_, b_ = np.interp(y, yt + [.54], fr + [fr[-1] - .006]), np.interp(y, yt + [.54], bk + [bk[-1] + (.022 if fem else .012)])
        return Q(a_ + (b_ - a_) * s, y)

    def tsh(s, v):
        k = .4 + .22 * np.exp(-((s - .3) / .2) ** 2) + (.1 + .1 * gloss) * np.exp(-((s - .9) / .06) ** 2) - .2 * (s > .58) * (s < .86)
        k += (.05 + .06 * gloss) * np.cos(2 * np.pi * (1.8 * s + 2.8 * v)) * np.clip(v * 2 - .6, 0, 1)
        if o.get("tweed"):
            k += .05 if (int(s * 22) + int(v * 26)) % 2 else -.03
        if o.get("quilt"):
            k += -.2 if (v * 6.5) % 1 < .14 else .08 * np.sin(np.pi * ((v * 6.5) % 1))
        if o.get("knit"):
            k += .06 * np.cos(2 * np.pi * v * 24)
        return k
    _tela(d, tpt, tsh, rm, 30 if fine else 14, 28 if fine else 12)
    F_ = lambda y, dx=0.0: (np.interp(y, yt + [.54], fr + [fr[-1] - .006]) + dx, y)
    lap_ = o.get("lapel")
    if o.get("open"):                                                # abierto: se ve la ropa de abajo
        vee = lap_ == "short" and not o.get("wide")                 # saco prendido: sólo asoma la V del pecho
        ir = _ramp(o["open"]); b_y = .3 if vee else min(y_end, .46)
        poly([F_(.165, .0), (-.012, .162), (-.03, .24), F_(b_y, .004 if vee else .036)] + [F_(y) for y in np.linspace(b_y, .18, 8)], ir[3])
        poly([F_(.2), F_(.2, .022)] + [F_(y, .012 * (1 - (y - .24) / (b_y - .24)) if vee else .014) for y in np.linspace(.24, b_y, 6)] + [F_(y) for y in np.linspace(b_y, .22, 6)], ir[4])
        if o.get("tie"):
            poly([(-.044, .158), (-.012, .162), (-.036, .24), F_(.235, .008), F_(.19, .004)], (206, 208, 200)); poly([F_(.182, .012), F_(.176, .024), F_(.27, .02), F_(.29, .008), F_(.26, .003)], o["tie"])
        elif o.get("knit_in"):
            for y in np.arange(.2, b_y, .018):
                line([F_(y, .004), F_(y + .004, .034)], ir[2], .004)
    if o.get("sleeveless"):                                         # escote y hombros descubiertos
        kr = _ramp(o["skin"]); poly([(-.03, .155), (.034, .155), (.03, .172), (-.008, .196), F_(.222, .004), F_(.19)], kr[3]); line([(.03, .172), (-.008, .196), F_(.224, .004)], rm[5], .005)
    lap = o.get("lapel")
    if lap:                                                          # solapa en pico con filo claro
        e_ = .33 if lap == "long" else .29
        pts = [(-.02, .155), (.026, .158), (.03, .2), (.036, .222), (.006, .232), F_(e_, .03), F_(e_, .016), F_(.23, .03), F_(.195, .018)]
        poly(pts, rm[3]); line(pts[2:6], rm[5], .005); line([(-.034, .196), (.03, .2)], rm[1], .005); line([pts[-1], pts[-2], pts[-3]], rm[5], .005)
        line([(.0, .24), F_(e_ + .004, .034)], rm[0], .005)
    if o.get("zip"):
        line([F_(y, .012) for y in np.linspace(.185, y_end, 9)], (150, 154, 156), .006); line([F_(y, .022) for y in np.linspace(.185, y_end, 9)], rm[0], .005)
    if o.get("buttons"):
        for y in np.arange(.29, min(y_end, .5), .055):
            dot(*F_(y, .02), .0065, o["buttons"]); (o["coat"] and o.get("double")) and dot(*F_(y, .056), .0065, o["buttons"])
    if o.get("belt"):
        br = _ramp(o["belt"])
        line([F_(.425, -.002), (0, .432), (bk[-1] + .002, .426)], br[2], .024); line([F_(.417, -.002), (0, .424), (bk[-1], .418)], br[5], .004)
        x_, y_ = F_(.428, .028); poly([(x_ - .014, y_ - .015), (x_ + .014, y_ - .015), (x_ + .014, y_ + .015), (x_ - .014, y_ + .015)], (168, 146, 98)); poly([(x_ - .006, y_ - .008), (x_ + .007, y_ - .008), (x_ + .007, y_ + .008), (x_ - .006, y_ + .008)], br[1])
    if not o.get("no_pocket"):
        line([(.012, min(y_end - .04, .455)), (.046, min(y_end - .02, .475))], rm[0], .008); line([(.01, min(y_end - .045, .45)), (.044, min(y_end - .025, .47))], rm[5], .004)
    if o.get("strap"):                                               # morral cruzado
        r_ = _ramp(o["strap"]); line([(.022, .168), (-.05, .28), F_(.36, .01)], r_[1], .016); line([(.018, .168), (-.054, .28)], r_[4], .004)
        poly([(.0, .4), (.128, .392), (.142, .5), (.012, .51)], r_[2]); poly([(.0, .4), (.128, .392), (.134, .452), (.006, .46)], r_[3]); line([(.006, .46), (.134, .452)], r_[0], .005); line([(.0, .4), (.128, .392)], r_[5], .005)
    if o.get("paper"):                                               # diario doblado bajo el brazo
        poly([(-.13, .318), (.1, .288), (.106, .338), (-.126, .368)], (188, 186, 174)); line([(-.13, .318), (.1, .288)], (226, 224, 212), .007)
        for q in (.014, .026, .037):
            line([(-.12, .318 + q), (-.03, .306 + q)], (96, 98, 96), .004)
    if o.get("backpack"):
        r_ = _ramp(o["backpack"]); line([(.03, .166), (-.03, .2), (-.022, .3), (.03, .36)], r_[1], .018); line([(.026, .166), (-.036, .2), (-.028, .3)], r_[4], .004)
    if extra:
        extra(d, Q, Hs, "under", px)
    u = (.0425 if fem else .044) * Hs
    nx, ny = X(-.006, .165), Y(.165)

    def head():
        civ_head(d, o, u, nx + .02 * u, ny - 2.55 * u, phase)
    longhair = o["style"] == "long"
    if not longhair:
        head()
    # cuellos: van por delante del cuello de la persona
    col = o.get("collar", "flat")
    if col == "up":
        poly([(-.044, .19), (-.034, .15), (.0, .134), (.05, .108), (.066, .15), (.066, .19)], rm[2]); poly([(.02, .124), (.05, .108), (.066, .15), (.066, .19), (.04, .19)], rm[1]); line([(-.044, .19), (-.034, .15), (0, .134), (.05, .108)], rm[5], .006)
    elif col == "hood":
        poly(_smooth([(-.04, .17), (.0, .13), (.06, .116), (.1, .15), (.098, .21), (.05, .216), (.0, .196)], 5), rm[2]); poly(_smooth([(.0, .15), (.05, .128), (.085, .155), (.05, .17)], 5), rm[0]); line([(-.04, .17), (.0, .13), (.06, .116)], rm[5], .006)
    elif col == "turtle":
        ir = _ramp(o.get("open", o["coat"])); poly([(-.04, .13), (.042, .118), (.05, .178), (-.05, .184)], ir[3]); line([(-.04, .13), (.042, .118)], ir[5], .006); line([(-.044, .15), (.046, .138)], ir[1], .005)
    elif col == "flat":
        poly([(-.042, .172), (-.026, .15), (.042, .142), (.056, .18), (.0, .186)], rm[3]); line([(-.042, .172), (-.026, .15), (.042, .142)], rm[5], .005)
    if o.get("scarf"):
        r_ = _ramp(o["scarf"]); sw = .008 * np.sin(w2)
        poly([(-.052, .17), (-.03, .2), (-.05 + sw, .33), (-.094 + sw, .33), (-.082, .2)], r_[2]); line([(-.066, .19), (-.078 + sw, .325)], r_[4], .008)
        for q in range(5):
            line([(-.092 + sw + q * .01, .33), (-.094 + sw * 1.4 + q * .01, .345)], r_[3], .004)
        poly(_smooth([(-.056, .14), (.0, .122), (.056, .12), (.066, .16), (.05, .186), (-.03, .2), (-.064, .178)], 5), r_[3]); line([(-.05, .148), (.0, .136), (.056, .134)], r_[5], .007); line([(-.056, .172), (.0, .166), (.06, .156)], r_[1], .007)
    if longhair:
        head()
    if o.get("hidden_arm") is None:
        hx_, hy_ = arm(True)
        if o.get("item"):
            carry(hx_, hy_, o["item"])
        if o.get("coffee"):
            poly([(hx_ - .022, hy_ - .062), (hx_ + .02, hy_ - .062), (hx_ + .015, hy_ + .006), (hx_ - .017, hy_ + .006)], (196, 192, 178)); poly([(hx_ - .02, hy_ - .042), (hx_ + .018, hy_ - .042), (hx_ + .016, hy_ - .014), (hx_ - .018, hy_ - .014)], (112, 78, 54)); line([(hx_ - .024, hy_ - .064), (hx_ + .022, hy_ - .064)], (60, 54, 50), .012)
        if o.get("cell"):                                            # teléfono negro, de los de tapita deslizante
            poly([(hx_ - .034, hy_ + .02), (hx_ - .018, hy_ + .03), (hx_ + .034, hy_ - .034), (hx_ + .018, hy_ - .046)], (18, 20, 22)); line([(hx_ + .024, hy_ - .04), (hx_ + .034, hy_ - .072)], (18, 20, 22), .007); line([(hx_ - .03, hy_ + .016), (hx_ + .016, hy_ - .042)], (96, 104, 104), .004)
    if extra:
        extra(d, Q, Hs, "over", px)
    out = _finish(im, Wc // K, im.height // K)
    nom = (int(12 * H_ * res / 24) + 4) / res
    out.info = dict(grade=o.get("grade", "crowd"), res=res, lw=nom, ox=nom * anchor - out.width / res / 2, oy=-pad / K / res)
    return out


NAVY, CHAR, BLACK, CAMEL, OLIVE, WINE, GREY, CREAM = (38, 44, 62), (56, 60, 64), (30, 31, 35), (146, 120, 84), (72, 74, 54), (92, 38, 44), (104, 108, 108), (196, 188, 168)
SK_A, SK_B, SK_C, SK_D = (216, 176, 148), (190, 142, 110), (134, 94, 70), (98, 68, 52)
CAST = {
    # abogado al teléfono: sobretodo camel sobre traje oscuro, maletín
    "abogado": dict(skin=SK_A, hair=(128, 124, 118), style="slick", age=True, coat=CAMEL, hem=.76, open=(48, 52, 58), tie=(92, 36, 40), lapel="long", pants=(48, 52, 58), shoe=(44, 28, 22),
                    cell=True, pose=(1.0, 3.75, 1.12), far_item=("briefcase", (74, 46, 32)), lining=(70, 56, 42)),
    # ejecutiva: tapado gris carbón, bufanda bordó, cartera
    "ejecutiva": dict(fem=True, skin=SK_A, hair=(56, 38, 30), style="bob", coat=CHAR, hem=.74, lapel="long", buttons=(24, 24, 26), double=True, scarf=WINE, pants=(30, 30, 34), shoes="heel", boot=True,
                      shoe=(28, 25, 25), item=("handbag", (92, 50, 38)), gloves=(40, 32, 30)),
    # cadete: parka verde oliva, gorro de lana, morral cruzado
    "cadete": dict(skin=SK_B, hair=(40, 30, 24), style="short", beard=True, beanie=(52, 56, 60), coat=OLIVE, hem=.555, bulk=.008, collar="hood", zip=True, strap=(84, 66, 46), pants=(50, 58, 74), shoes="boot", shoe=(86, 62, 42)),
    # marino de civil: chaquetón azul, polera cruda, café en mano
    "chaqueton": dict(skin=SK_D, hair=(26, 22, 20), style="crop", coat=NAVY, hem=.57, open=CREAM, knit_in=True, collar="turtle", lapel="long", buttons=(150, 130, 84), pants=(62, 62, 60), shoes="boot", shoe=(40, 32, 28), coffee=True, pose=(.12, 1.75)),
    # mujer del piloto: trench con cinturón, pelo cobrizo, paraguas cerrado
    "piloto": dict(fem=True, skin=(224, 186, 160), hair=(112, 58, 38), style="long", coat=(150, 134, 104), hem=.71, collar="up", lapel="long", belt=(112, 92, 64), flare=.05, pants=(32, 30, 33), shoes="heel", shoe=(34, 26, 24), boot=True, item=("umbrella", (36, 40, 48))),
    # fotógrafa: campera de cuero corta, colita, auriculares, borcegos
    "campera": dict(fem=True, skin=SK_B, hair=(34, 26, 24), style="pony", phones=True, coat=(40, 36, 36), gloss=1.0, hem=.475, open=(126, 126, 120), wide=True, lapel="short", collar="up", pants=(52, 62, 82), shoes="boot", shoe=(28, 26, 27), backpack=(66, 60, 50)),
    # profesor: saco de tweed, chaleco tejido, anteojos, diario bajo el brazo
    "profesor": dict(skin=SK_A, hair=(150, 146, 138), style="bald", mustache=True, age=True, glasses=(44, 36, 30), coat=(104, 90, 70), tweed=True, hem=.54, open=(96, 58, 50), knit_in=True, wide=True, lapel="short", pants=(74, 72, 66), shoe=(66, 42, 30), paper=True, pose=(.25, 1.25)),
    # contadora: traje sastre con pollera, rodete, maletín
    "contadora": dict(fem=True, skin=SK_C, hair=(28, 22, 22), style="bun", glasses=(30, 28, 30), coat=(66, 58, 68), hem=.5, open=(200, 198, 188), lapel="short", skirt=(66, 58, 68), skirt_hem=.7, bare=True, pants=(96, 70, 58), shoes="heel", shoe=(26, 24, 26), item=("briefcase", (48, 38, 36))),
    # obrero: campera acolchada, gorra chata, manos libres
    "obrero": dict(skin=SK_B, hair=(74, 62, 54), style="short", beard=True, age=True, flatcap=(76, 74, 68), coat=(68, 54, 44), hem=.53, quilt=True, bulk=.008, zip=True, collar="up", pants=(56, 62, 72), shoes="boot", shoe=(92, 68, 46)),
    # oficinista joven: traje gris, bufanda
    "oficinista": dict(skin=SK_A, hair=(64, 44, 30), style="side", coat=(74, 80, 84), hem=.54, open=(74, 80, 84), tie=(44, 56, 78), lapel="short", cuff=True, pants=(70, 76, 80), shoe=(30, 26, 25), item=("briefcase", (40, 32, 30))),
    # paseadora: tapado bordó largo, bufanda clara
    "paseadora": dict(fem=True, skin=SK_A, hair=(122, 84, 52), style="long", coat=(84, 46, 46), hem=.77, flare=.05, lapel="long", buttons=(34, 26, 26), scarf=(156, 146, 126), pants=(38, 36, 40), shoes="heel", boot=True, shoe=(54, 36, 28), gloves=(48, 36, 32), pose=(.25, .95)),
}
AGENT_LOOK = dict(skin=(206, 166, 138), hair=(50, 38, 30), style="slick", shades=True, earpiece=True, age=True, coat=(46, 52, 50), hem=.55, open=(204, 208, 200), tie=(16, 18, 18), lapel="short",
                  cuff=True, pants=(42, 48, 46), shoe=(18, 18, 19), gloss=.3)
RED_LOOK = dict(fem=True, skin=(232, 194, 166), hair=(214, 174, 96), style="long", coat=(196, 22, 40), sleeveless=True, hem=.71, closed=True, tail=True, gloss=.8, collar="none", no_pocket=True,
                bare=True, pants=(226, 186, 158), shoes="heel", shoe=(170, 16, 32), item=("handbag", (70, 14, 24)), grade="red")
# quién camina en cada lugar (los nombres respetan el ritmo y la altura que ya tenía cada peatón)
CAST_NEAR = {1: "ejecutiva", 2: "obrero", 4: "abogado", 5: "piloto", 7: "campera", 10: "chaqueton"}
# enfrente se ven a la vez que los de nuestra vereda: mismos cortes, otra ropa y otro pelo
CAST.update({
    "abogado2": dict(CAST["abogado"], coat=(62, 68, 72), hair=(44, 34, 28), age=False, tie=(50, 62, 88), lining=(36, 40, 44)),
    "ejecutiva2": dict(CAST["ejecutiva"], coat=(112, 92, 68), scarf=(64, 74, 82), hair=(168, 130, 80), style="bun"),
    "piloto2": dict(CAST["piloto"], coat=(62, 74, 70), hair=(40, 30, 26), belt=(40, 46, 44), item=("handbag", (88, 52, 38))),
})
CAST_FAR = ["oficinista", "contadora", "profesor", "ejecutiva2", "cadete", "piloto2", "abogado2"]
CAST_CROSS = ["abogado", "piloto", "cadete", "contadora", "chaqueton", "ejecutiva", "obrero", "campera", "oficinista", "paseadora"]


# ------------------------------------------------ gente caminando por las veredas de la calle transversal
PREF, PH_Z0 = 18, 8.2                                    # alto del sprite y alto de una persona a la distancia z0
ZN, ZR = 104.0, 640.0                                    # tramo de vereda que recorren
peds = []
prng = random.Random(7)
for i in range(10):
    sd = (-1, 1)[i % 2]
    X = sd * (WR + 3.5 + prng.uniform(0, 6))
    away = prng.random() < .5
    vz = ZR / WALK * prng.choice([1, 1, 2])            # (se sortea igual para no alterar la secuencia aleatoria)
    vz = ZR / WALK                                       # una vuelta por ciclo: paso de caminata para todos
    zst = prng.uniform(0, ZR)
    look = crowd_look(KINDS[(i * 5) % len(KINDS)], prng)
    fr = walk_frames(lambda ph, a, who=CAST[CAST_CROSS[i]]: civ(PREF, who, ph, a, res=S), .3)
    flip = (sd > 0) != away                              # de perfil, mirando hacia donde camina
    FADE = 40.0                                          # tramo (en z) de aparición / desaparición

    def pose(q):
        z = ZN + (q if away else ZR - q)
        s_ = PH_Z0 * Z0 / z / PREF
        x = VPX + F * X / z - lw(fr[0]) * s_ / 2
        y = VPY + F * HC / z - PREF * s_
        th = 1 - np.exp(-(z - Z0) / 1100)
        op = max(0.0, min(1.0, q / FADE, (ZR - q) / FADE)) * max(0.0, 1 - th * 1.1)
        return x, y, s_, op

    def frame_at(t, q, op=None):
        x, y, s_, o = pose(q)
        o = o if op is None else op
        return (t, f"transform:translate({x:.1f}px,{y:.1f}px) scale({s_:.3f});opacity:{o:.2f}")

    kf = [frame_at(t, (zst + vz * eff(t)) % ZR) for t in np.arange(0, T + .001, .5)]
    # vuelta del tramo: corte exacto e invisible (sin interpolar de punta a punta)
    e_w = (ZR - zst) / vz
    while e_w < WALK:
        t_w = e_w if e_w < F0 else e_w + (F1 - F0)
        kf += [frame_at(t_w - .002, ZR - 1e-6, 0.0), frame_at(t_w + .002, 0.0, 0.0)]
        e_w += ZR / vz
    kf.sort(key=lambda f: f[0])
    kf = [f"{pct(t):.3f}%{{{body_}}}" for t, body_ in kf]
    k = nid("cp")
    css.append(f"@keyframes {k}{{{''.join(kf)}}}")
    spr = sprite_group(fr, 0, 0, step=1.15, freeze_img=frozen(fr[0]), flip=flip)
    peds.append(f'<g style="transform-origin:0 0;animation:{k} {T}s infinite linear">{spr}</g>')
cross_peds = "".join(peds)
cross_peds += f'<g transform="translate({-TW} 0)">{cross_peds}</g>'
body.append(f'<g style="{track(TILE0, NEAR_SPEED, TW, 0, 0)}">{cross_peds}</g>')

# ------------------------------------------------ gente en la vereda de enfrente (detrás del tránsito)
FAR_SW_Y = AVE_TOP + 2.5                                 # pies sobre la vereda de enfrente
FAR_H = round(PERSP_K * (FAR_SW_Y - HORIZON))            # ~20 px: misma regla de perspectiva
frng = random.Random(31)
FSPAN, FMARG = W + 60, 30
FSPAN_R = 457                                             # con k = 2: ~38 px/s relativo => ~11 px/s propios (~1 m/s)
far_peds = []
for i in range(7):
    look = crowd_look(KINDS[(i * 7 + 3) % len(KINDS)], frng)
    right = i % 2 == 0
    span_f = FSPAN_R if right else FSPAN
    k = 2 if right else 1
    v = k * span_f / WALK
    world = v - NEAR_SPEED
    A_, cyc_ = gait_params(FAR_H, world)
    fr = walk_frames(lambda ph, a, who=CAST[CAST_FAR[i]]: civ(FAR_H, who, ph, a, res=4), A_)
    spr = sprite_group(fr, 0, -FAR_H, step=cyc_, freeze_img=frozen(fr[0]), flip=right)
    far_peds.append(f'<g style="{track(i * span_f / 7 + frng.uniform(-10, 10), v, span_f, FMARG, FAR_SW_Y + frng.uniform(-.6, .6))}">{spr}</g>')
body.extend(far_peds)

# ------------------------------------------------ un peatón dobla en la esquina y se va por la calle del fondo
# Viene por la vereda de enfrente, dobla en la esquina y sigue por la vereda izquierda de la calle del fondo,
# en perspectiva, hasta perderse en la bruma. En tiempo efectivo: se congela con el resto.
TA0, TTURN, TB1 = 16.0 + SHIFT, 19.5 + SHIFT, 23.5 + SHIFT                       # tiempos efectivos: llega, dobla, desaparece
XS = -(WR + 6)                                            # vereda izquierda de la calle del fondo
z_t = F * HC / (FAR_SW_Y - VPY)
x_corner = VPX + F * XS / z_t                            # en coordenadas del tile
V_A = 11.0                                               # paso tranquilo por la vereda de enfrente (~1 m/s)
kz_t = np.log(1500 / z_t) / (TB1 - TTURN)
A_t, cyc_t = gait_params(FAR_H, V_A)
fr_t = walk_frames(lambda ph, a: civ(FAR_H, CAST["paseadora"], ph, a, res=4), A_t)
kf_t = []
for t in np.arange(0, T + .001, .2):
    e = eff(t)
    if e < TA0 - .2 or e > TB1:
        x, y, sc, op = x_corner, FAR_SW_Y, 1.0, 0.0
    elif e <= TTURN:
        x, y, sc, op = x_corner - V_A * (TTURN - e), FAR_SW_Y, 1.0, min(1.0, max(0.0, (e - TA0 + .2) / .2))
    else:
        z = z_t * np.exp(kz_t * (e - TTURN))
        sc = z_t / z
        x, y = VPX + F * XS / z, VPY + F * HC / z
        op = max(0.0, 1 - (1 - np.exp(-(z - Z0) / 1100)) * 1.15)
    kf_t.append(f"{pct(t):.2f}%{{transform:translate({x:.1f}px,{y:.1f}px) scale({sc:.3f});opacity:{op:.2f}}}")
kt_ = nid("turnP")
css.append(f"@keyframes {kt_}{{{''.join(kf_t)}}}")
# va en las dos copias del tramo: siempre está cerca de la esquina, así la otra copia queda fuera de cuadro
# y la vuelta del tramo no lo hace saltar
turner_one = (f'<g style="transform-origin:0 0;animation:{kt_} {T}s infinite linear">'
              f'{sprite_group(fr_t, -lw(fr_t[0]) / 2, -FAR_H, step=cyc_t, freeze_img=frozen(fr_t[0]), flip=True)}</g>')
turner = "".join(f'<g transform="translate({off} 0)">{turner_one}</g>' for off in (0, -TW))
body.append(f'<g style="{track(TILE0, NEAR_SPEED, TW, 0, 0)}">{turner}</g>')

# tamaño real respecto de la gente (persona ~37 px = 1.75 m): auto ~4.6 m de largo
CSPAN, CMARG = W + 320, 160
LANES = [  # (base y, sentido, k: vueltas por ciclo, vehículos [(tipo, largo, color)])
    (AVE_TOP + 11, -1, -1, [("box", 64, (98, 104, 106)), ("bus", 150, None), ("van", 60, (34, 38, 42)), ("vic", 66, (166, 168, 160))]),
    (NEAR_LANE, 1, 3, [("vic", 76, (46, 60, 82)), ("cargo", 72, (168, 166, 154)), ("vic", 78, (30, 33, 37)), ("box", 74, (134, 124, 100))]),
]


def taxi_ahead(t):
    """Tramo de pantalla que ocupa el taxi en el carril cercano, hasta que dobla."""
    if not T_IN <= t <= T_TURN:
        return None
    x = np.interp(t, [T_IN, T_TURN - .5, T_TURN], [x_start, x_turn - 3, x_turn]) + scr_turn - x_turn - NEAR_SPEED * (T_TURN - t)
    return x - 38, x + 38


def taxi_beyond(t):
    """Tramo que ocupa al cruzar el carril lejano y alejarse por la transversal, mientras se lo sigue de cerca."""
    if not T_TURN <= t <= T_TURN + 1.6:
        return None
    z = z_a * np.exp(kz * (t - T_TURN))
    x = VPX + F * X_LANE / z + scr_turn - x_turn + NEAR_SPEED * (t - T_TURN)
    return x - 13 * z_a / z, x + 13 * z_a / z


def lane_slots(vehs, v, taxi, hole=150):
    """Posiciones iniciales de un carril: un hueco grande, puesto donde pasa el taxi, y el resto repartido parejo."""
    gap = (CSPAN - hole - sum(ln for _, ln, _ in vehs)) / (len(vehs) - 1)
    xs = [sum(ln + gap for _, ln, _ in vehs[:j]) for j in range(len(vehs))]
    zones = [(t, taxi(t)) for t in np.arange(T_IN, T_GONE, .05) if taxi(t)]

    def room(off):                             # distancia mínima entre el taxi y cualquier vehículo del carril
        return min(max(a - (c + ln), c - b) for t, (a, b) in zones for x, (_, ln, _) in zip(xs, vehs)
                   for c in [(x + off + v * eff(t)) % CSPAN - CMARG])
    off = max(np.arange(0, CSPAN, 4.0), key=room)
    assert room(off) > 0, "un vehículo se superpone con el taxi que dobla"
    return [x + off for x in xs]


for ly, dirn, k, vehs in LANES:
    v = k * CSPAN / WALK                       # mismo ritmo en cada carril: no se pisan entre sí
    if dirn > 0:
        body.append(turn_front)
    xs = lane_slots(vehs, v, taxi_ahead if dirn > 0 else taxi_beyond)
    for x0, (kind, ln, col) in zip(xs, vehs):
        if kind != "bus":
            random.choice(VEH_COLS)            # (mismo consumo aleatorio que antes, para no mover el resto de la escena)
        im = road_vehicle(kind, ln, col, dirn)
        body.append(f'<g style="{track(x0, v, CSPAN, CMARG, ly)}"><g style="{WALK_VIS}">{ground_shadow(ln)}{image(im, 0, -lh(im) + 2)}'
                    f'{spinning_wheels(im, v - NEAR_SPEED, 0, -lh(im) + 2)}</g></g>')

# ============================================================ escena de infracción junto a nuestro cordón
# En el carril de estacionamiento (más cerca que el tránsito, más lejos que la gente de la vereda), de
# izquierda a derecha: el patrullero con la sirena, el oficial y un auto estacionado frente a un cartel de
# prohibido estacionar. El oficial, a escala de los autos (~1.75 m contra ~1.45 m), apoya un pie en el
# paragolpe trasero del infractor y escribe la multa. La escena cruza la costura del tile (x > W).
OFFICER = dict(skin=(196, 152, 120), hair=(48, 36, 28), style="short", policecap=True, mustache=True, coat=(42, 52, 78), hem=.475, collar="flat", no_pocket=True, bulk=.004,
               belt=(26, 26, 28), buttons=(168, 150, 98), pants=(36, 44, 66), shoes="boot", shoe=(22, 22, 25), hidden_arm=None)


def officer_writing(h, k, res=HR):
    """Policía mirando a la derecha, pie sobre un paragolpe, escribiendo en la libreta (cuadro k de 4)."""
    wob = [(0, 0), (-.012, .004), (-.006, .018), (-.016, .014)][k]

    def extra(d, Q, Hs, when, px):
        poly = lambda pts, c: d.polygon([Q(*p) for p in pts], fill=c)
        line = lambda pts, c, w: d.line([Q(*p) for p in pts], fill=c, width=px(w), joint="curve")
        if when == "under":
            poly([(-.014, .425), (.03, .43), (.034, .52), (.004, .525)], (18, 18, 20)); line([(-.01, .43), (.0, .5)], (84, 88, 92), .005)   # pistolera
            poly([(.044, .425), (.07, .425), (.07, .465), (.044, .465)], (20, 20, 22))                                                       # handy
            poly([(-.074, .232), (-.056, .226), (-.044, .238), (-.05, .258), (-.064, .264), (-.074, .252)], (206, 178, 104))                 # placa
            poly([(-.262, .252), (-.17, .272), (-.158, .358), (-.25, .342)], (206, 204, 190)); line([(-.262, .254), (-.17, .274)], (116, 44, 42), .014)
            for j in range(min(k + 1, 4)):
                y = .284 + j * .015
                line([(-.244, y), (-.198 + .01 * ((j + k) % 3), y + .009)], (74, 82, 96), .005)
        else:
            hx, hy = -.2 + wob[0], .322 + wob[1]
            line([(hx + .012, hy + .012), (hx - .014, hy - .03)], (24, 26, 34), .008)
            poly([(.0, .2), (.03, .2), (.028, .236), (.015, .246), (.002, .236)], (150, 138, 96)); line([(.008, .21), (.022, .21)], (40, 48, 70), .006)      # escudo en la manga
    al = (.42 + wob[1] * 3, 1.42 + wob[0] * 4)
    im = civ(h, OFFICER, 0.0, .05, res=res, legs=[(1.84, 1.87), (-.03, 0.0)], arms=dict(near=al, far=(.4, 1.5)), anchor=.38, extra=extra)
    out = im.transpose(Image.FLIP_LEFT_RIGHT); out.info = dict(im.info)
    return out


def hydrant():
    """Hidrante neoyorquino: bonete con tuerca, collares con bulones, bocas laterales con cadena y brida de base."""
    p = Prop(10, 15.2, 21); r, hi = (134, 34, 34), (226, 128, 112); c = 5
    p.cyl(1.2, 13.8, 8.8, 15.1, (84, 26, 26)); p.cyl(1.7, 13, 8.3, 13.9, r)
    for x in (1.7, 3.5, 5.6, 7.5):
        p.box(x, 12.6, x + .7, 13.2, (98, 88, 80)); p.ln([(x + .08, 12.66), (x + .6, 12.66)], (178, 166, 150), .14)
    p.cyl(2.7, 5.6, 7.3, 13, r, 2.5, 7.5)
    dome = [(2.5 + 2.5 * (1 - np.cos(a)), 5.4 - 3.3 * np.sin(a)) for a in np.linspace(0, np.pi, 28)]
    u = (p.x - 2.5) / 5; v = np.clip((p.y - 2) / 3.4, 0, 1)
    p.paint(dome, np.array(r, float) * np.clip(1.75 - np.hypot((u - .28) * 1.7, (v - .38) * 1.1) * 1.5, .45, 1.8)[..., None] + (np.exp(-(((u - .27) / .1) ** 2 + ((v - .4) / .2) ** 2)) * 90)[..., None])
    for x in (3.6, 5.1, 6.5):                                                    # nervios del bonete
        p.ln([(x, 5.1), (5 + (x - 5) * .35, 2.5)], (86, 22, 24), .16)
    p.cyl(4.2, 1.2, 5.8, 2.5, r); p.poly([(4.4, .1), (5.6, .1), (5.8, 1.3), (4.2, 1.3)], (100, 90, 82)); p.box(4.45, .15, 4.8, 1.2, (188, 176, 160))
    p.cyl(1.9, 5.1, 8.1, 6.1, r); p.ln([(2, 5.16), (6.8, 5.16)], hi, .16); p.ln([(2, 6.1), (8, 6.1)], (58, 16, 18), .18)
    for x in (2.2, 4, 5.8, 7.4):
        p.box(x, 5.35, x + .42, 5.75, (92, 28, 28))
    for s in (-1, 1):                                                            # bocas laterales, con su tapa
        X = lambda q: c + s * q
        g = np.interp(p.y, [7, 7.5, 8.2, 9.5], [1.2, 1.6, 1, .5])[..., None] * (1 if s < 0 else .72)
        p.paint([(X(2.2), 7.2), (X(3.7), 7.2), (X(3.7), 9.4), (X(2.2), 9.4)], np.array(r, float) * g); p.paint([(X(3.6), 6.9), (X(4.5), 6.9), (X(4.5), 9.7), (X(3.6), 9.7)], np.array([112, 104, 96.]) * g); p.paint([(X(4.5), 7.8), (X(5), 7.8), (X(5), 8.8), (X(4.5), 8.8)], np.array([92, 84, 78.]) * g)
    p.ell(c, 9.2, 2.05, (60, 16, 18)); p.ell(c - .05, 9.1, 1.85, (112, 104, 96)); p.ell(c, 9.2, 1.4, (76, 70, 66)); p.ell(c - .1, 9.1, 1.2, (138, 130, 120))   # boca de bomberos
    p.poly([(c - .5, 8.6), (c + .4, 8.6), (c + .4, 9.6), (c - .5, 9.6)], (84, 78, 72)); p.ln([(c - .45, 8.65), (c + .35, 8.65)], (206, 198, 182), .16)
    for pts in ([(1, 9.5), (1.5, 11.2), (2.6, 11.6), (3.4, 10.6)], [(9, 9.5), (8.6, 11), (7.6, 11.5), (6.6, 10.6)]):
        for i, (x, y) in enumerate(_smooth_open(pts, 5)):
            p.ell(x, y, .2, (52, 48, 46) if i % 2 else (148, 140, 128))          # cadenas
    p.ln([(3.2, 6.4), (3.1, 12.6)], hi, .22)
    p.wear(.55, (92, 58, 40), .35)
    return p.done(80)


def no_parking_sign(h):
    """Cartel argentino de prohibido estacionar: chapa reflectiva con la E tachada, en un caño galvanizado con abrazaderas."""
    w = h * .32; p = Prop(w, h, 23); c, r = w / 2, w * .47; y = r + .2
    p.cyl(c - .55, 1, c + .55, h - .3, (112, 118, 114)); p.cyl(c - 1.2, h - .9, c + 1.2, h, (74, 78, 74))
    p.ell(c + .15, y + .2, r, (54, 14, 18)); red = np.array([178, 34, 40.]) * np.interp(p.y - p.x * .3, [-2, 4, 12], [1.25, 1.0, .72])[..., None]
    circ = lambda q: [(c + q * np.cos(a), y + q * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 72)]
    p.paint(circ(r), red); p.paint(circ(r * .97), red); p.d.arc(p.P([(c - r * .97, y - r * .97)])[0] + p.P([(c + r * .97, y + r * .97)])[0], 170, 290, fill=(236, 120, 112), width=int(.18 * p.k))
    p.paint(circ(r * .74), np.array([222, 222, 210.]) * np.interp(p.y + p.x * .35, [3, 7, 9, 14], [1.08, 1.0, .93, .84])[..., None])
    e = r * .43; b = r * .15
    p.box(c - e * .72, y - e, c - e * .72 + b * 1.15, y + e, (24, 24, 25))
    for q in (-1, -b / 2 / e, 1 - b / e):
        p.box(c - e * .72, y + e * q, c + e * .7, y + e * q + b, (24, 24, 25))
    a = r * .56; p.ln([(c - a, y - a), (c + a, y + a)], (178, 34, 40), r * .19)
    for q in (-r * .85, r * .85):
        p.ell(c, y + q, .3, (120, 124, 118)); p.ell(c - .06, y + q - .06, .14, (214, 216, 206))
    p.box(c - .5, h * .56, c + .5, h * .56 + 2.4, (190, 182, 158)); p.ln([(c - .3, h * .56 + .6), (c + .3, h * .56 + .6)], (60, 66, 90), .2)
    p.wear(.22, (92, 76, 58), .15)
    return p.done(72)


hyd = hydrant()
PCL, VCL = 80, 76                                        # largo del patrullero y del infractor
PCX = GX + GW + 8                                        # pasada la esquina (cruza la costura del tile)
PBASE = GROUND                                           # ruedas contra el cordón
pcar = patrol_car(PCL)                                   # mira a la derecha
car_h = PCL * .31
OH = round(car_h * 1.75 / 1.45)                          # alto del oficial a escala del auto
ofr = [officer_writing(OH, k) for k in range(4)]
p_y = PBASE - lh(pcar) + 2
o_x = PCX + PCL + 1                                      # entre el frente del patrullero y el infractor
o_y = PBASE - OH
foot_x = o_x + int(lw(ofr[0]) * .38 + 4.6 * OH / 24 + 1.6 * OH / 24)
VCX = foot_x - 1                                         # paragolpe trasero del infractor bajo su pie
vcar = flipped(car_side(VCL, (112, 34, 40)))
v_y = PBASE - lh(vcar) + 2
sign = no_parking_sign(40)
SX, SY = VCX + VCL - 16, GROUND + 4 - lh(sign)       # en la vereda, junto al cordón, frente al infractor
_yb = lambda q: p_y + (CAR_PAD + q) * PCL * .31           # alto del auto -> escena
bar_y0, bar_y1 = _yb(-.1), _yb(-.03)
bar_xb, bar_xm, bar_xr = PCX + PCL * (1 - .63), PCX + PCL * (1 - .55), PCX + PCL * (1 - .47)         # azul a la izquierda, rojo a la derecha
defs.append('<radialGradient id="sirR"><stop offset="0" stop-color="#e0333f" stop-opacity=".75"/>'
            '<stop offset="1" stop-color="#e0333f" stop-opacity="0"/></radialGradient>'
            '<radialGradient id="sirB"><stop offset="0" stop-color="#3f6fe0" stop-opacity=".75"/>'
            '<stop offset="1" stop-color="#3f6fe0" stop-opacity="0"/></radialGradient>')
css.append("@keyframes sirR{0%,8%{opacity:1}9%,16%{opacity:0}17%,25%{opacity:1}26%,100%{opacity:0}}"
           "@keyframes sirB{0%,49%{opacity:0}50%,58%{opacity:1}59%,66%{opacity:0}67%,75%{opacity:1}76%,100%{opacity:0}}")
for k in range(4):                                       # escritura: 4 cuadros que se alternan
    a_, b_ = k * 25, (k + 1) * 25
    css.append(f"@keyframes wr{k}{{0%,100%{{opacity:0}}{a_}%,{b_ - .01}%{{opacity:1}}{b_}%{{opacity:0}}}}"
               if k else "@keyframes wr0{0%,24.99%{opacity:1}25%,100%{opacity:0}}")
bh_ = bar_y1 - bar_y0
siren = (f'<g style="animation:sirB .9s infinite steps(1)">'
         f'<ellipse cx="{(bar_xb + bar_xm) / 2:.1f}" cy="{bar_y0 + bh_ / 2:.1f}" rx="13" ry="8" fill="url(#sirB)"/>'
         f'<rect x="{bar_xb:.1f}" y="{bar_y0:.1f}" width="{PCL * .048:.1f}" height="{bh_:.1f}" fill="#d4e0ff"/></g>'
         f'<g style="animation:sirR .9s infinite steps(1)">'
         f'<ellipse cx="{(bar_xm + bar_xr) / 2:.1f}" cy="{bar_y0 + bh_ / 2:.1f}" rx="13" ry="8" fill="url(#sirR)"/>'
         f'<rect x="{bar_xr - PCL * .048:.1f}" y="{bar_y0:.1f}" width="{PCL * .048:.1f}" height="{bh_:.1f}" fill="#ffd0d4"/></g>')
writing = "".join(f'<g opacity="{1 if k == 0 else 0}" style="animation:wr{k} 1.6s infinite steps(1)">'
                  f'{image(ofr[k], o_x, o_y)}</g>' for k in range(4))
_floor = "".join(f'<ellipse cx="{x_ + l_ / 2:.1f}" cy="{PBASE - .2}" rx="{l_ * .49:.1f}" ry="1.8" fill="#04070a" opacity=".62"/>' for x_, l_ in ((PCX, PCL), (VCX, VCL)))
scene = (f'<g style="{WALK_VIS}">{_floor}{image(pcar, PCX, p_y)}{image(vcar, VCX, v_y)}{writing}{siren}'
         f'{image(sign, SX, SY)}</g>'
         f'<g opacity="0" style="{FRZ_VIS}">{image(frozen(pcar), PCX, p_y)}{image(frozen(vcar), VCX, v_y)}'
         f'{image(frozen(ofr[0]), o_x, o_y)}{image(frozen(sign), SX, SY)}</g>')
patrol = "".join(f'<g transform="translate({off} 0)">{scene}</g>' for off in (0, -TW))
body.append(f'<g style="{track(TILE0, NEAR_SPEED, TW, 0, 0)}">{patrol}</g>')

# ============================================================ contenedor de basura (cuadra larga)
def trash_bag(w, h, col, seed, gloss=1.0):
    """Bolsa de consorcio atada: volumen, pliegues que salen del nudo y brillo de plástico. Tamaño en píxeles."""
    r = random.Random(seed)
    yy_, xx_ = np.mgrid[0:h, 0:w]
    x, y = (xx_ + .5) / w * 2 - 1, (yy_ + .5) / h
    ph = [r.uniform(0, 6.3) for _ in range(5)]
    yk = .2                                              # altura del nudo
    half = np.interp(y, [0, .05, .14, yk, .27, .42, .66, .88, 1], [.2, .26, .13, .1, .34, .72, .95, .93, .74])
    half = half * (1 + .05 * np.sin(y * 17 + ph[0]) + .03 * np.sin(y * 31 + ph[1]))
    lean = .1 * np.sin(ph[2]) * (1 - y)
    u = (x - lean) / half
    m = np.abs(u) < 1
    ang = np.arctan2(x - lean, np.maximum(.02, y - yk + .04))
    wr = np.sin(ang * 15 + ph[3] + 2.2 * np.sin(y * 6 + ph[4])) * np.clip(1.25 - y, .25, 1) + .6 * np.sin(ang * 31 + y * 9 + ph[1])
    nz = np.sqrt(np.clip(1 - u ** 2, 0, 1))
    lam = np.clip(-.55 * u * .8 + .62 * nz + .5 * (.55 - y), 0, 1.3)
    k = .45 + .75 * lam + .16 * wr
    c = np.array(col, float) * k[..., None]
    sp = np.clip(wr - .72, 0, 1) * 2.2 * np.clip(lam - .25, 0, 1) * gloss
    sp += np.exp(-(((u + .42) / .13) ** 2 + ((y - .46) / .1) ** 2)) * .4 * gloss
    c = c + (np.array([196, 208, 206.]) - c) * np.clip(sp, 0, .8)[..., None]
    c = np.where((np.abs(y - yk) < .025)[..., None], np.array(col, float) * .4, c)
    return Image.fromarray(np.dstack([np.clip(c, 0, 255), m * 255.]).astype(np.uint8), "RGBA")


def dumpster(length):
    """Contenedor de carga frontal: caja de chapa con nervios, una tapa cerrada y la otra volcada, bolsas y cartones."""
    K = 4; k = HR * K
    WU, HU, OX, TOP = length + 25, 38.0, 8.0, 15.5       # lienzo (px lógicos), margen izquierdo y borde de la caja
    BW, BH = float(length), 19.0                         # caja
    size = (int(WU * k), int(HU * k))
    im = Image.new("RGBA", size, (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    P = lambda pts: [((OX + x) * k, (TOP + y) * k) for x, y in pts]
    poly = lambda pts, c: d.polygon(P(pts), fill=c)
    ln = lambda pts, c, w=.2: d.line(P(pts), fill=c, width=max(1, int(w * k)), joint="curve")
    yy_, xx_ = np.mgrid[0:size[1], 0:size[0]]
    X, Y = (xx_ + .5) / k - OX, (yy_ + .5) / k - TOP

    def paint(pts, col):
        nonlocal im, d
        m = Image.new("L", size, 0); ImageDraw.Draw(m).polygon(P(pts), fill=255)
        im.paste(Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), "RGB"), (0, 0), m); d = ImageDraw.Draw(im)

    def bag(x, base, w, h, col, seed, gloss=1.0, rot=0):
        b = trash_bag(int(w * k), int(h * k), col, seed, gloss)
        if rot:
            b = b.rotate(rot, expand=True, resample=Image.BICUBIC)
        q = P([(x, base)])[0]; im.alpha_composite(b, (max(0, int(q[0] - b.width / 2)), max(0, int(q[1] - b.height))))
    big = _grime(size[::-1], 5 * k, 4); fine = _grime(size[::-1], 1.1 * k, 9); drip = _grime((8, size[0]), .5 * k, 21)[3][None, :]
    blk, blk2, wht = (40, 43, 46), (52, 56, 58), (150, 152, 144)
    mid = BW * .47
    # tapa derecha volcada hacia atrás: se ve por dentro, con sus nervios
    paint([(mid + .6, -1), (mid + 1.4, -11.6), (BW - 1.8, -11.2), (BW - .4, -1)], np.array([46, 50, 52.]) * (np.interp(Y, [-12, -10.6, -9.8, 0], [1.7, 1.15, .95, .5]) * (.88 + .24 * fine))[..., None])
    for q in np.linspace(mid + 4, BW - 4, 4):
        ln([(q, -11), (q - .1, -1)], (24, 27, 28), .5); ln([(q - .35, -11), (q - .45, -1)], (78, 84, 85), .18)
    # interior: borde del fondo y bolsas que asoman
    poly([(mid + .3, -3.2), (BW - .5, -3.2), (BW, 0), (mid, 0)], (13, 16, 15))
    bag(mid + 5.4, 2.6, 9.6, 10.2, blk, 3); bag(BW - 4.6, 2.8, 9.0, 9.2, blk2, 8, rot=-9); bag(mid + 11.4, 3.2, 9.4, 9.0, wht, 5, .5, rot=5); bag(BW - 9.6, 3.6, 7.6, 6.4, blk, 14)
    poly([(BW - 3.6, 1), (BW - 1.4, -7.6), (BW + 1.6, -6.8), (BW - .4, 1)], (138, 112, 78)); poly([(BW - 1.4, -7.6), (BW + 1.6, -6.8), (BW + 1.4, -6.2), (BW - 1.6, -7.0)], (178, 150, 108)); ln([(BW - .2, -7.0), (BW - 2.2, 0)], (104, 82, 56), .16)      # cartón asomado
    # tapa izquierda cerrada (plástico negro), vista apenas desde arriba
    lid = [(-.6, .2), (1.6, -4.4), (mid - .2, -4.6), (mid + .5, .2)]
    paint(lid, np.array([48, 52, 54.]) * (np.interp(Y, [-4.6, -3.8, -1.2, .2], [1.75, 1.35, 1.0, .8]) * (.86 + .28 * fine))[..., None])
    for q in np.linspace(.14, .86, 5):
        a_, b_ = -.6 + (mid + 1.1) * q, 1.6 + (mid - 1.8) * q
        ln([(b_, -4.3), (a_, 0)], (26, 29, 30), .5); ln([(b_ - .32, -4.3), (a_ - .32, 0)], (112, 120, 120), .2)
    poly([(-.8, .1), (mid + .6, .1), (mid + .6, 1.3), (-.8, 1.3)], (34, 37, 39)); ln([(-.8, .2), (mid + .6, .2)], (108, 116, 116), .22)
    ln([(mid * .4, 1.0), (mid * .6, 1.0)], (12, 14, 15), .55); ln([(mid * .4, .75), (mid * .6, .75)], (84, 90, 90), .14)            # manija
    # caja: chapa verde con abolladuras, óxido que chorrea y mugre abajo
    base = np.array([50, 88, 70.])
    side = [(0, .6), (BW, .6), (BW - 1.3, BH - 2.0), (1.3, BH - 2.0)]
    t = np.clip((Y - .6) / (BH - 2.6), 0, 1)
    lit = np.interp(t, [0, .1, .45, 1], [1.16, 1.06, .94, .58]) * (1.06 - .2 * np.clip(X / BW, 0, 1)) * (.84 + .32 * big)
    col = base * lit[..., None]
    rust = np.clip((big * .55 + fine * .45 + .3 * t ** 2 - .66) * 5, 0, 1) * np.clip(.25 + 1.1 * t, 0, 1)
    runs_ = np.clip((drip - .6) * 5, 0, 1) * np.clip(1 - np.abs(t - .3) * 1.5, 0, 1) * .5
    col = col + (np.array([112, 66, 40.]) * (.7 + .5 * fine)[..., None] - col) * np.clip(rust + runs_ * .7, 0, .85)[..., None]
    col = col + (np.array([26, 27, 25.]) - col) * (np.clip((t - .8) * 3.4, 0, .75) * (.5 + .7 * fine))[..., None]
    col = col + (np.array([150, 172, 156.]) - col) * (np.clip((fine - .74) * 7, 0, .3) * (t < .7))[..., None]                       # pintura gastada
    paint(side, col)
    f = lambda x, y: (1.3 * y / (BH - 2.6) * (1 - 2 * x / BW) + x, y + .6)                                                      # la caja se angosta hacia abajo
    for q in (4.6, 13.4, 24.6, 33.4):                                                                                            # nervios de chapa plegada
        q = q * BW / 38
        for o0, o1, m_ in ((-.95, -.55, 1.5), (-.55, .4, 1.08), (.4, .95, .52)):
            paint([f(q + o0, .8), f(q + o1, .8), f(q + o1, BH - 3.2), f(q + o0, BH - 3.2)], col * m_)
        paint([f(q + .95, .8), f(q + 1.7, .8), f(q + 1.5, BH - 3.2), f(q + .95, BH - 3.2)], col * .7)
    paint([f(.1, 0), f(BW - .1, 0), f(BW - .1, 1.0), f(.1, 1.0)], col * np.where(Y < 1.0, 1.5, .95)[..., None])                    # refuerzo superior
    paint([f(0, 1.0), f(BW, 1.0), f(BW, 1.9), f(0, 1.9)], col * .52)
    paint([f(0, BH - 4.1), f(BW, BH - 4.1), f(BW, BH - 2.6), f(0, BH - 2.6)], col * np.where(Y < BH - 3.1, 1.35, .7)[..., None])   # zócalo
    # bocas para las horquillas del camión, a los costados
    for sx, x in ((-1, .5), (1, BW - .5)):
        a_, b_ = (x - 2.6, x + .6) if sx < 0 else (x - .6, x + 2.6)
        paint([(a_, 5.2), (b_, 5.2), (b_, 9.8), (a_, 9.8)], np.array([46, 80, 64.]) * np.interp(Y, [5.2, 5.7, 6.2, 9.2, 9.8], [1.8, 1.4, 1.0, .74, .45])[..., None] * (.8 + .4 * fine)[..., None])
        c_ = a_ if sx < 0 else b_
        poly([(c_ - .1 * sx - .5, 6.0), (c_ - .1 * sx + .5, 6.0), (c_ - .1 * sx + .5, 9.1), (c_ - .1 * sx - .5, 9.1)], (12, 15, 14))
    ln([(-.2, 10.2), (1.0, 12.8)], (24, 40, 33), .5); ln([(BW + .2, 10.2), (BW - 1.0, 12.8)], (22, 36, 30), .5)
    # rótulos: empresa pintada a plantilla, calco de advertencia y una firma en aerosol
    u = k // 3

    def stencil(px_, x, y, c, s_, wear):
        q = P([(x, y)])[0]
        for a_, b_ in px_:
            x0, y0 = int(q[0] + a_ * s_), int(q[1] + b_ * s_)
            if fine[min(y0, size[1] - 1), min(x0, size[0] - 1)] < wear:
                d.rectangle([x0, y0, x0 + s_ - 1, y0 + s_ - 1], fill=c)
    pts, w_ = sign_px("METRO")
    stencil(pts, BW / 2 - w_ * u / k / 2, 3.6, (168, 180, 162), u, .8)
    stencil(list(mini_px("WASTE CO", 0, 0)), BW / 2 - 31 * u / k / 2, 6.9, (150, 164, 148), u, .84)
    poly([(6.6, 11.0), (10.8, 11.0), (10.8, 13.8), (6.6, 13.8)], (178, 160, 88)); ln([(7.1, 11.8), (10.3, 11.8)], (44, 40, 32), .35); ln([(7.1, 12.5), (9.8, 12.5)], (84, 76, 52), .2); ln([(7.1, 13.1), (10.1, 13.1)], (84, 76, 52), .2)
    tag = _smooth_open([(26.6, 12.6), (27.4, 10.4), (28.2, 12.8), (29.0, 10.6), (29.4, 12.4), (30.4, 11.0), (30.0, 12.8), (31.4, 12.2), (32.6, 10.6), (32.2, 13.0), (27.2, 13.6)], 8)
    ln([(x * BW / 38, y) for x, y in tag], (118, 142, 148), .3)
    # ruedas giratorias
    for x in (4.4, BW - 4.4):
        poly([(x - 1.3, BH - 2.2), (x + 1.3, BH - 2.2), (x + .7, BH - .8), (x - .5, BH - .8)], (52, 56, 56)); ln([(x - 1.2, BH - 2.1), (x - .5, BH - .9)], (112, 118, 116), .2)
        q = P([(x + .2, BH - .6)])[0]
        for r_, c in ((1.45, (15, 16, 17)), (1.2, (36, 38, 39)), (.6, (92, 96, 95)), (.25, (30, 32, 33))):
            d.ellipse([q[0] - r_ * k, q[1] - r_ * k, q[0] + r_ * k, q[1] + r_ * k], fill=c)
    # al pie: cajas desarmadas apoyadas, dos bolsas y papeles
    bot = BH + .85
    paint([(BW + 1.2, bot), (BW + 3.4, 5.6), (BW + 8.8, 6.4), (BW + 7.4, bot)], np.array([150, 122, 86.]) * (np.interp(Y, [5.6, 6.2, bot], [1.25, 1.02, .66]) * (.86 + .28 * fine))[..., None])
    ln([(BW + 6.0, 6.0), (BW + 4.4, bot)], (98, 76, 50), .22); ln([(BW + 2.4, 11.6), (BW + 8.0, 12.2)], (112, 88, 60), .2); ln([(BW + 3.4, 5.6), (BW + 8.8, 6.4)], (196, 168, 126), .25)
    bag(BW + 10.6, bot, 9.2, 9.2, blk, 31); bag(BW + 4.6, bot + .1, 7.8, 7.0, blk2, 27); bag(-3.4, bot, 8.4, 8.2, blk, 41)
    return _hd(im, size[0] // K, size[1] // K, 96)


dump = dumpster(38)
DX = 472                                                 # en la cuadra larga, contra el cordón
DY = GROUND + .6 - 15.5 - 19                             # las ruedas apoyan junto al cordón
dump_svg = (f'<g style="{WALK_VIS}"><ellipse cx="{DX + 31}" cy="{GROUND + .7}" rx="29" ry="1.7" fill="#05080a" opacity=".5"/>{image(dump, DX, DY)}</g>'
            f'<g opacity="0" style="{FRZ_VIS}">{image(frozen(dump), DX, DY)}</g>')
dump_svg = "".join(f'<g transform="translate({off} 0)">{dump_svg}</g>' for off in (0, -TW))
body.append(f'<g style="{track(TILE0, NEAR_SPEED, TW, 0, 0)}">{dump_svg}</g>')

# ============================================================ árboles de nuestra vereda (capa propia)
OUR_TREE_H = 112                                             # ~5 m junto al cordón (la copa sale del cuadro)
# Cantero pegado al cordón: ocupa solo la franja de vereda que sigue al cordón (y 99..101.6). Los carriles de
# gente van por delante (LANE_FAR >= 103), así nadie lo pisa ni pasa "a través" del tronco.
PIT_FAR, PIT_NEAR = GROUND + 3.0, GROUND + 5.6               # borde de atrás (contra el cordón) y de adelante
PIT_HW_F, PIT_HW_N = 8.4, 9.6                                # semianchos (un poco de perspectiva)
PIT_RAIL = 3.2                                               # alto de la vallita (~20 cm)
PIT_BOX = (-12, PIT_FAR - 5, 12, PIT_NEAR + 1)               # lienzo del sprite, relativo al centro del cantero


def tree_pit_sprites(seed, res=HR):
    """Cantero con borde de cemento, tierra con terrones, hojas secas y yuyitos, y una vallita baja de hierro.
    Devuelve (atrás, adelante): atrás va antes del tronco (tierra, laterales); adelante, después (el frente
    de la vallita tapa la base del tronco)."""
    K = 4 * res
    x0, y0, x1, y1 = PIT_BOX
    Wc, Hc = int((x1 - x0) * K), int((y1 - y0) * K)
    P = lambda x, y: ((x - x0) * K, (y - y0) * K)
    rp = random.Random(seed)
    back = Image.new("RGBA", (Wc, Hc), (0, 0, 0, 0)); db = ImageDraw.Draw(back)
    front = Image.new("RGBA", (Wc, Hc), (0, 0, 0, 0)); dfr = ImageDraw.Draw(front)
    trap = lambda hf, hn, yf, yn: [P(-hf, yf), P(hf, yf), P(hn, yn), P(-hn, yn)]
    db.polygon(trap(PIT_HW_F, PIT_HW_N, PIT_FAR, PIT_NEAR), fill=(150, 150, 142))                  # borde de cemento
    db.polygon(trap(PIT_HW_F, PIT_HW_N, PIT_FAR, PIT_FAR + .25), fill=(190, 190, 182))             # canto iluminado
    db.polygon(trap(PIT_HW_F - .6, PIT_HW_N - .7, PIT_FAR + .35, PIT_NEAR - .4), fill=(68, 54, 42))  # tierra
    db.polygon(trap(PIT_HW_F - .6, PIT_HW_N - .7, PIT_FAR + .35, PIT_FAR + .8), fill=(46, 36, 30))   # sombra del borde
    for _ in range(46):                                                                            # terrones y hojas
        t_ = rp.uniform(.15, .95)
        y_ = PIT_FAR + .4 + t_ * (PIT_NEAR - PIT_FAR - .9)
        hw_ = (PIT_HW_F - .8) + (PIT_HW_N - PIT_HW_F) * t_
        x_ = rp.uniform(-hw_, hw_)
        kind_ = rp.random()
        col = ((92, 74, 54) if kind_ < .5 else (40, 32, 26) if kind_ < .75 else
               rp.choice([(170, 128, 56), (138, 96, 44), (186, 150, 70)]))
        r_ = rp.uniform(.18, .34)
        db.ellipse([*P(x_ - r_, y_ - r_ * .5), *P(x_ + r_, y_ + r_ * .5)], fill=col)
    for wx_ in (rp.uniform(-6, -3), rp.uniform(3, 6.5)):                                           # yuyitos
        for k_ in range(3):
            db.line([P(wx_ + k_ * .25 - .25, PIT_NEAR - .7), P(wx_ + k_ * .45 - .45, PIT_NEAR - 1.6 - .2 * (k_ % 2))],
                    fill=(84, 124, 56), width=max(1, K // 3))
    iron, iron_hi = (26, 28, 30), (92, 96, 100)
    lw_ = max(1, int(K * .45))
    for sg in (-1, 1):                                                                             # laterales y postes de atrás
        db.line([P(sg * PIT_HW_F, PIT_FAR - PIT_RAIL * .92), P(sg * PIT_HW_N, PIT_NEAR - PIT_RAIL)], fill=iron, width=lw_)
        db.line([P(sg * PIT_HW_F, PIT_FAR - 1.0), P(sg * PIT_HW_N, PIT_NEAR - 1.1)], fill=iron, width=max(1, lw_ - 1))
        db.line([P(sg * PIT_HW_F, PIT_FAR), P(sg * PIT_HW_F, PIT_FAR - PIT_RAIL * .92 - .2)], fill=iron, width=lw_)
    for xs_ in (-PIT_HW_N, -PIT_HW_N / 3, PIT_HW_N / 3, PIT_HW_N):                                 # frente: postes
        dfr.line([P(xs_, PIT_NEAR), P(xs_, PIT_NEAR - PIT_RAIL - .25)], fill=iron, width=lw_ + 1)
        dfr.line([P(xs_ - .15, PIT_NEAR - .2), P(xs_ - .15, PIT_NEAR - PIT_RAIL)], fill=iron_hi, width=max(1, K // 4))
    for yr_, w_ in ((PIT_NEAR - PIT_RAIL, lw_ + 1), (PIT_NEAR - 1.1, lw_)):                        # barandas del frente
        dfr.line([P(-PIT_HW_N, yr_), P(PIT_HW_N, yr_)], fill=iron, width=w_)
    dfr.line([P(-PIT_HW_N, PIT_NEAR - PIT_RAIL - .18), P(PIT_HW_N, PIT_NEAR - PIT_RAIL - .18)], fill=iron_hi, width=max(1, K // 4))
    for k_ in range(9):                                                                            # aros entre postes
        xa_ = -PIT_HW_N + (k_ + .5) * (2 * PIT_HW_N / 9)
        dfr.arc([*P(xa_ - .75, PIT_NEAR - PIT_RAIL + .1), *P(xa_ + .75, PIT_NEAR - .9)], 180, 360, fill=iron, width=max(1, K // 3))
    fin = lambda im_: _hd(im_, int(Wc / 4), int(Hc / 4), 64)
    return fin(back), fin(front)


css.append("@keyframes sway{0%,100%{transform:rotate(-.9deg)}50%{transform:rotate(1.1deg)}}"
           "@keyframes rustle{0%,100%{transform:translate(0,0)}33%{transform:translate(.6px,-.3px)}66%{transform:translate(-.4px,.2px)}}"
           "@keyframes flA{0%,49.9%{opacity:1}50%,100%{opacity:0}}@keyframes flB{0%,49.9%{opacity:0}50%,100%{opacity:1}}")
trees_svg = ""
for i_, tx_ in enumerate(OUR_TREES):
    trunk_i, (cb_i, cf_i), fl1, fl2, (px_c, py_c) = street_tree(OUR_TREE_H, 90 + i_, parts=True, y_min=28)
    pit_b, pit_f = tree_pit_sprites(300 + i_)
    x0_t, y0_t = tx_ - lw(trunk_i) / 2, (PIT_FAR + PIT_NEAR) / 2 + .4 - lh(trunk_i)   # el tronco nace en el medio del cantero
    ox_, oy_ = x0_t + px_c / HR, y0_t + py_c / HR             # pivote: donde el tronco se abre en ramas
    sw_d, sw_dl = 4.2 + i_ * .7, -i_ * 1.3
    swing = f'transform-origin:{ox_:.1f}px {oy_:.1f}px;animation:sway {sw_d:.1f}s {sw_dl:.1f}s infinite ease-in-out'
    trees_svg += (f'<g style="{swing}">{image(cb_i, x0_t, y0_t)}</g>' + image(pit_b, tx_ + PIT_BOX[0], PIT_BOX[1])
                  + image(trunk_i, x0_t, y0_t) + image(pit_f, tx_ + PIT_BOX[0], PIT_BOX[1]) +
                  f'<g style="{swing}"><g style="animation:rustle {1.7 + i_ * .3:.1f}s infinite ease-in-out">'
                  f'{image(cf_i, x0_t, y0_t)}'
                  f'<g style="animation:flA {1.1 + i_ * .2:.1f}s infinite steps(1)">{image(fl1, x0_t, y0_t)}</g>'
                  f'<g style="animation:flB {1.1 + i_ * .2:.1f}s infinite steps(1)">{image(fl2, x0_t, y0_t)}</g>'
                  f'</g></g>')
trees_svg = "".join(f'<g transform="translate({off} 0)">{trees_svg}</g>' for off in (0, -TW, TW))
body.append(f'<g style="{track(TILE0, NEAR_SPEED, TW, 0, 0)}">{trees_svg}</g>')

def mailbox():
    """Buzón de correo: chapa azul gastada, lomo curvo, boca con tirador, patas."""
    p = Prop(14, 27, 31); b = (38, 58, 96)
    for x in (.9, 11.6):
        p.cyl(x, 22, x + 1.5, 26.9, (30, 40, 60)); p.box(x - .3, 26.4, x + 1.8, 27, (34, 38, 46))
    p.box(3, 23, 11, 24, (12, 14, 18))
    out = [(.4, 23.4), (.4, 6.4)] + [(7 - 6.6 * np.cos(a), 6.4 - 6 * np.sin(a)) for a in np.linspace(0, np.pi, 40)] + [(13.6, 23.4)]
    g = np.interp(p.y, [.4, 1.2, 3, 7, 14, 23.4], [2.1, 1.7, 1.2, 1.0, .9, .6]) * np.interp(p.x, [.4, 1, 2, 11, 13, 13.6], [.9, 1.45, 1.05, .92, .66, .8])
    p.paint(out, np.array(b, float) * g[..., None] + np.interp(p.y, [.4, 2, 4], [46, 14, 0])[..., None])
    p.ln([(x * .93 + .49, y + .55) for x, y in out[1:-1]], (22, 34, 58), .2)
    p.box(2, 6.2, 12, 10.6, (24, 37, 64), .4); p.paint([(2.3, 6.5), (11.7, 6.5), (11.7, 10.2), (2.3, 10.2)], np.array(b, float) * np.interp(p.y, [6.5, 7, 10.2], [1.7, 1.2, .8])[..., None])
    p.box(4.4, 8.6, 9.6, 9.4, (14, 18, 26), .3); p.ln([(4.6, 8.6), (9.4, 8.6)], (178, 186, 190), .3)
    p.text("US MAIL", 7, 12, (214, 218, 210), 2); p.ln([(2, 14.6), (12, 14.6)], (150, 46, 48), .4)
    p.box(4.2, 15.8, 9.8, 19.6, (200, 198, 184)); p.box(4.5, 16.1, 9.5, 16.8, (52, 70, 108))                    # horarios de retiro
    for y in (17.3, 18, 18.7):
        p.ln([(4.8, y), (9.1, y)], (116, 114, 106), .18)
    p.ell(11.3, 17.4, .5, (22, 28, 40)); p.ell(11.2, 17.3, .24, (150, 156, 156))
    p.ln(_smooth_open([(1.6, 21.6), (2.5, 20.2), (3, 21.8), (3.9, 20.4), (4.8, 21.7), (6.6, 20.6)], 5), (186, 192, 190), .26)      # firma
    for x in (1.2, 12.6):
        for y in (8, 14, 20.6):
            p.ell(x, y, .24, (92, 112, 146))
    p.wear(.35, (74, 60, 48), .35)
    return p.done(80)


def news_box(col, name, seed):
    """Expendedor de diarios: vidriera con la tapa del día, monedero y pie."""
    p = Prop(11, 24, seed); lo = tuple(int(v * .5) for v in col); hi = tuple(min(255, int(v * 1.7 + 24)) for v in col)
    p.cyl(4, 16.6, 7, 22.6, (52, 56, 56)); p.box(1.4, 22.4, 9.6, 24, (40, 44, 44), .3); p.ln([(1.6, 22.5), (9.2, 22.5)], (128, 134, 130), .2)
    g = np.interp(p.x, [.4, 1, 2, 9, 10.6], [.9, 1.5, 1.05, .9, .6]) * np.interp(p.y, [.3, 1.2, 5, 17], [1.5, 1.1, 1, .7])
    p.paint([(.4, 1.4), (1.2, .4), (9.8, .4), (10.6, 1.4), (10.6, 17), (.4, 17)], np.array(col, float) * g[..., None]); p.ln([(1.2, .5), (9.7, .5)], hi, .22)
    p.box(1, 1.3, 10, 4.1, lo); p.text(name, 5.5, 1.95, (226, 222, 204), 2)
    p.box(1.2, 4.9, 9.8, 12.6, (18, 20, 21), .3); p.box(1.7, 5.4, 9.3, 12.2, (204, 200, 184))                      # la tapa del diario
    p.box(2, 5.8, 9, 6.5, (40, 40, 40)); p.box(2, 7.1, 5.6, 10, (96, 98, 94)); p.poly([(2.6, 10), (3.4, 8.2), (4.2, 8.2), (5, 10)], (44, 46, 46)); p.ell(3.8, 7.9, .5, (52, 52, 50))
    for y in (7.3, 8, 8.7, 9.4):
        p.ln([(6.1, y), (8.9, y)], (120, 118, 110), .2)
    for y in (10.6, 11.3):
        p.ln([(2, y), (8.8, y)], (128, 126, 116), .2)
    p.poly([(2, 12.2), (5.6, 5.4), (6.9, 5.4), (3.3, 12.2)], (222, 226, 214)); p.poly([(2.5, 12.2), (6.1, 5.4), (6.4, 5.4), (2.8, 12.2)], (190, 194, 184))      # reflejo
    p.box(2.4, 13.2, 8.6, 14, (150, 156, 152), .2); p.ln([(2.5, 13.25), (8.4, 13.25)], (222, 226, 218), .18)                        # manija
    p.box(7, 14.6, 9.4, 16.6, (118, 124, 122), .2); p.box(7.9, 15, 8.2, 15.9, (20, 22, 22)); p.box(1.6, 14.8, 4.6, 16.4, (178, 172, 146)); p.ln([(2, 15.5), (4.2, 15.5)], (124, 50, 46), .24)
    p.wear(.4, (70, 60, 48), .3)
    return p.done(80)


def litter_basket():
    """Canasto de alambre de la ciudad: malla que deja ver la bolsa, con basura asomando."""
    p = Prop(13, 20, 41); w = (62, 76, 68); X = lambda u, y: 6.5 + u * (6.1 - 1.3 * (y - 3) / 16.4)
    p.poly([(1.6, 4), (3, 1.9), (4.8, 2.6), (6, 1.2), (7.8, 2.2), (9.4, 1.6), (11.4, 4), (10.4, 5), (2.4, 5)], (150, 146, 130))
    p.poly([(3.2, 4.4), (4, 1.2), (5.8, 1.6), (5.4, 4.4)], (196, 190, 172)); p.box(3.9, 2.3, 5.6, 3, (140, 50, 46)); p.poly([(7.4, 4.6), (8.6, .6), (10, 1.1), (9.2, 4.6)], (112, 92, 66)); p.ln([(6, 4), (6.8, .5)], (206, 204, 190), .4)
    p.paint([(X(-.9, 4), 4), (X(.9, 4), 4), (X(.88, 19), 19), (X(-.88, 19), 19)], np.array([30, 34, 35.]) * np.interp(p.x + .5 * np.sin(p.y * 1.3), [2, 4, 5, 7, 8, 11], [1.3, 1.9, 1.1, 1.5, 1.0, .6])[..., None])
    for u in np.linspace(-1, 1, 13):                                                    # varillas y malla
        a = np.sin(u * np.pi / 2); p.ln([(X(a, 3), 3), (X(a, 19.4), 19.4)], tuple(int(v * (1.7 - .55 * (u + 1))) for v in w), .26)
    for y in np.arange(5, 19, 1.9):
        p.ln([(X(-1, y), y), (X(-.4, y), y + .28), (X(.4, y), y + .28), (X(1, y), y)], w, .2)
    for y, h in ((2.9, .95), (10.4, .6), (18.7, 1.1)):
        q = np.array([88, 104, 94.]) * np.interp(p.x, [.4, 2, 3.4, 8, 12.6], [.9, 1.9, 1.3, .9, .5])[..., None]
        p.paint([(X(-1.03, y), y), (X(1.03, y), y), (X(1.03, y + h), y + h), (X(-1.03, y + h), y + h)], q)
    p.box(4, 11.6, 9, 14.8, (190, 192, 178)); p.text("KEEP", 6.5, 11.9, (40, 70, 56)); p.text("CLEAN", 6.5, 13.3, (40, 70, 56))
    p.wear(.25, (84, 62, 44), .3)
    return p.done(72)


def parking_meter():
    """Parquímetro de monedas: caño galvanizado, cabezal gris con visor y ranura."""
    p = Prop(6, 31, 51); c = 3
    p.cyl(c - .6, 9, c + .6, 30.6, (104, 110, 106)); p.cyl(c - 1.3, 29.8, c + 1.3, 31, (70, 74, 70)); p.cyl(c - .95, 9.2, c + .95, 10.8, (66, 72, 70))
    out = _smooth([(.7, 9.4), (.5, 5), (.8, 2.2), (3, .4), (5.2, 2.2), (5.5, 5), (5.3, 9.4)], 7)
    g = np.interp(p.x, [.5, 1.2, 1.9, 3.6, 5.4], [.9, 1.6, 1.15, .9, .5])[..., None]; p.paint(out, np.array([92, 102, 104.]) * g)
    p.poly([(1.2, 4.6), (1.4, 2.6), (3, 1.4), (4.6, 2.6), (4.8, 4.6)], (18, 22, 22)); p.poly([(1.6, 4.3), (1.8, 2.8), (3, 1.9), (4.2, 2.8), (4.4, 4.3)], (184, 190, 170)); p.poly([(2.6, 4.3), (3.4, 4.3), (3.4, 2.7), (2.6, 2.7)], (176, 44, 40)); p.ln([(1.9, 4), (2.9, 2.1)], (240, 244, 230), .24)
    p.box(1.4, 5.3, 4.6, 7.8, (58, 65, 66), .25); p.box(2.7, 5.6, 3, 6.7, (10, 12, 12)); p.ell(3.7, 6.7, .55, (168, 174, 168)); p.ln([(3.5, 6.4), (3.9, 7)], (60, 64, 62), .16)
    p.box(c - .55, 15, c + .55, 17.4, (186, 176, 150)); p.ln([(c - .3, 15.8), (c + .3, 15.8)], (62, 80, 72), .2)
    p.wear(.25, (86, 72, 54), .2)
    return p.done(56)


# ============================================================ hidrante y mobiliario de nuestra vereda (capa propia)
# Por delante de los autos y sus sombras, por detrás de la gente de la vereda (pies más abajo).
def litter():
    """Basura suelta contra el cordón: lata aplastada, vaso de café, botella en bolsa de papel y un diario doblado."""
    a = Prop(4.6, 2.2, 61); a.paint([(.3, .5), (3.9, .3), (4.2, 1.1), (4, 1.9), (.4, 2), (.2, 1.2)], np.array([136, 36, 40.]) * np.interp(a.y, [.3, .7, 1.2, 2], [1.7, 1.2, .9, .5])[..., None])
    a.poly([(1.6, .45), (2.1, .42), (1.8, 1.95), (1.4, 1.95)], (196, 192, 184)); a.ln([(2.8, .4), (2.6, 1.2), (3, 1.9)], (74, 20, 24), .16); a.ell(4, 1.1, .4, (150, 154, 152), .75); a.ell(4.05, 1.1, .2, (58, 60, 60), .4)
    b = Prop(5.4, 3, 62); b.paint([(.5, .7), (4, .2), (4.3, 2.6), (.6, 2.3)], np.array([206, 202, 186.]) * np.interp(b.y, [.2, .9, 2.6], [1.12, .95, .55])[..., None]); b.poly([(1.5, .55), (3, .35), (3.1, 2.48), (1.6, 2.36)], (94, 66, 48))
    b.ell(4.2, 1.4, .5, (232, 228, 214), 1.25); b.ell(4.25, 1.4, .32, (52, 40, 32), .95); b.poly([(4.7, 2.4), (5.3, 2.2), (5.2, 2.9), (4.4, 2.9)], (70, 48, 34))
    c = Prop(4, 7.4, 63); c.paint([(.5, 2.4), (1.1, 1.7), (2.9, 1.6), (3.5, 2.5), (3.4, 7.2), (.6, 7.2)], np.array([142, 112, 76.]) * np.interp(c.x, [.5, 1, 1.6, 3.4], [.85, 1.35, 1.0, .55])[..., None])
    for q in ([(1.2, 2), (1.5, 3.6), (1.1, 5)], [(2.6, 1.9), (2.3, 3.4), (2.9, 4.6)], [(1.6, 5), (2.4, 6), (2, 7)]):
        c.ln(q, (86, 64, 42), .18)
    c.cyl(1.55, .1, 2.45, 2.2, (48, 70, 52)); c.box(1.45, 0, 2.55, .6, (150, 140, 98))
    e = Prop(9, 3, 64); e.poly([(.2, 1.7), (6.6, .3), (8.8, 1.6), (2.2, 2.9)], (120, 118, 108)); e.poly([(.3, 1.3), (6.5, .1), (8.6, 1.3), (2.2, 2.6)], (202, 198, 180)); e.poly([(1.5, 1.5), (6.2, .55), (6.8, .9), (2.1, 1.9)], (58, 58, 56))
    for q in (0, .4):
        e.ln([(2.5 + q, 2.1 + q * .5), (7.2 + q, 1.15 + q * .5)], (134, 132, 122), .16)
    for p, w in ((a, .3), (b, .2), (c, .2), (e, .3)):
        p.wear(w, (70, 58, 46), .1)
    return [p.done(40) for p in (a, b, c, e)]


can, cup, bottle, paper = litter()
meter = parking_meter()
curb_props = [(mailbox(), 74), (news_box((104, 40, 40), "METRO", 33), 91), (news_box((58, 78, 70), "POST", 35), 102.5), (litter_basket(), 117), (meter, 50), (meter, 554), (meter, 586),
              (can, 38), (bottle, 110), (cup, 446), (paper, 540), (can, 577), (cup, 628)]
curb_svg = "".join(f'<ellipse cx="{x + lw(im) / 2 + 1:.1f}" cy="{HB - .3}" rx="{lw(im) * .55:.1f}" ry="1" fill="#05080a" opacity=".4"/>{image(im, x, HB - lh(im))}' for im, x in curb_props)
hyd_svg = (f'<g style="{WALK_VIS}">{curb_svg}{image(hyd, HX, HB - lh(hyd))}</g>'
           f'<g opacity="0" style="{FRZ_VIS}">{image(frozen(hyd), HX, HB - lh(hyd))}</g>')
hyd_svg = "".join(f'<g transform="translate({off} 0)">{hyd_svg}</g>' for off in (0, -TW))
body.append(f'<g style="{track(TILE0, NEAR_SPEED, TW, 0, 0)}">{hyd_svg}</g>')

# ============================================================ alguien paseando un perro (una sola vez)
def dog(h, phase, res=S):
    """Perro tipo beagle de perfil, mirando a la izquierda, trotando (patas en diagonal)."""
    S4 = 4 * res
    L_ = int(h * 1.5) * S4
    im = Image.new("RGBA", (L_, int(h * 1.25) * S4), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    Hs_ = h * S4
    tan, white, black = (184, 128, 70), (232, 226, 212), (40, 32, 28)
    by_ = im.height - .55 * Hs_                              # línea del lomo
    bx0, bx1 = .3 * Hs_, 1.2 * Hs_
    for i_, (lx, sh) in enumerate(((.42, 1.0), (1.05, 1.0), (.5, .75), (1.12, .75))):   # patas: diagonal
        ph_ = phase + (0 if i_ in (0, 3) else .5)
        sw = np.sin(2 * np.pi * ph_) * .16 * Hs_
        lift = max(0.0, np.cos(2 * np.pi * ph_)) * .08 * Hs_
        col = white if sh == 1.0 else (196, 190, 178)
        limb(d, (lx * Hs_, by_ + .1 * Hs_), (lx * Hs_ - sw, im.height - 1 - lift), .14 * Hs_, .11 * Hs_, col)
    d.ellipse([bx0, by_ - .2 * Hs_, bx1, by_ + .25 * Hs_], fill=tan)                 # cuerpo
    d.ellipse([.55 * Hs_, by_ - .2 * Hs_, 1.0 * Hs_, by_ + .02 * Hs_], fill=black)    # montura negra
    d.ellipse([bx0 + .05 * Hs_, by_ + .02 * Hs_, .75 * Hs_, by_ + .25 * Hs_], fill=white)   # pecho y panza
    wag = np.sin(4 * np.pi * phase) * .08 * Hs_
    limb(d, (1.15 * Hs_, by_ - .1 * Hs_), (1.35 * Hs_ + wag * .3, by_ - .45 * Hs_ + wag), .07 * Hs_, .04 * Hs_, tan)  # cola
    d.ellipse([1.3 * Hs_ + wag * .3, by_ - .5 * Hs_ + wag, 1.38 * Hs_ + wag * .3, by_ - .42 * Hs_ + wag], fill=white)
    hx_, hy_ = .22 * Hs_, by_ - .32 * Hs_                    # cabeza y hocico
    d.ellipse([hx_ - .16 * Hs_, hy_ - .16 * Hs_, hx_ + .16 * Hs_, hy_ + .15 * Hs_], fill=tan)
    d.polygon([(hx_ - .1 * Hs_, hy_ - .02 * Hs_), (hx_ - .3 * Hs_, hy_ + .04 * Hs_), (hx_ - .3 * Hs_, hy_ + .14 * Hs_),
               (hx_ - .06 * Hs_, hy_ + .15 * Hs_)], fill=white)
    d.ellipse([hx_ - .33 * Hs_, hy_ + .02 * Hs_, hx_ - .26 * Hs_, hy_ + .08 * Hs_], fill=black)   # nariz
    d.ellipse([hx_ - .02 * Hs_, hy_ - .12 * Hs_, hx_ + .12 * Hs_, hy_ + .14 * Hs_], fill=(120, 76, 40))   # oreja caída
    d.ellipse([hx_ - .12 * Hs_, hy_ - .07 * Hs_, hx_ - .07 * Hs_, hy_ - .02 * Hs_], fill=black)   # ojo
    d.rectangle([hx_ + .06 * Hs_, hy_ + .1 * Hs_, hx_ + .14 * Hs_, hy_ + .18 * Hs_], fill=(200, 40, 40))  # collar
    return _finish(im, int(L_ / 4), int(im.height / 4))


DW_Y = LANE_FAR                                              # carril de enfrente: va hacia la derecha
DW_H = round(PERSP_K * (DW_Y - HORIZON))
DOG_H = max(6, round(DW_H * .26))                            # ~45 cm a la cruz
DW_WORLD = 18.0                                              # paseo tranquilo (~0.9 m/s)
DW_REL = DW_WORLD + NEAR_SPEED
DW_T0 = 2.5 + SHIFT                                                  # entra por la izquierda
DW_T1 = DW_T0 + (W + 120) / DW_REL                           # sale por la derecha
A_dw, cyc_dw = gait_params(DW_H, DW_WORLD)
dw_frames = walk_frames(lambda ph, a: civ(DW_H, CAST["paseadora"], ph, a), A_dw)
dog_frames = [dog(DOG_H, i / GAIT_N) for i in range(GAIT_N)]
cyc_dog = .42                                                # trote corto y rápido
walker = sprite_group(dw_frames, 0, -DW_H, step=cyc_dw, flip=True)
pup = sprite_group(dog_frames, 0, 0, step=cyc_dog, flip=True)
hand_x, hand_y = lw(dw_frames[0]) / 2 + DW_H * .19, -DW_H * .54        # mano que lleva la correa (mirando a la derecha)
dog_x = lw(dw_frames[0]) + 10
leash = (f'<path d="M{hand_x:.1f} {hand_y:.1f} Q{(hand_x + dog_x) / 2:.1f} {-DOG_H * .4:.1f} '
         f'{dog_x + 2:.1f} {-DOG_H * .75:.1f}" stroke="#2a2420" stroke-width=".7" fill="none"/>')
kdw = nid("dw")
css.append(f"@keyframes {kdw}{{0%,{pct(DW_T0):.3f}%{{transform:translate(-60px,{DW_Y}px)}}"
           f"{pct(DW_T1):.3f}%,100%{{transform:translate({W + 60:.0f}px,{DW_Y}px)}}}}")
dog_walker = (f'<g style="transform:translate(-60px,{DW_Y}px);animation:{kdw} {T}s infinite linear">'
              f'<g style="{WALK_VIS}">{leash}</g>{walker}'
              f'<g transform="translate({fnum(dog_x)} {fnum(-lh(dog_frames[0]) + 1)})">{pup}</g></g>')

# ============================================================ multitud: dos carriles de vereda
# Carril de enfrente: gente que va hacia la derecha (~1 m/s). Carril cercano (el nuestro): gente que va
# hacia la izquierda como Claude y Lucas pero más despacio (~0.5 m/s): ellos la pasan. Nadie está apurado.
SPAN, MARGIN = W + 60, 30
SPAN_FAR_LANE = 572                                       # con k = 2: ~47.7 px/s relativo => ~21 px/s propios
crowd_back = []
for i in range(11):
    kind = KINDS[i % len(KINDS)]
    look = crowd_look(kind, random)
    h = random.randint(33, 37) if look.get("female") else random.randint(36, 40)
    k = random.choice([-1, 1, 1, 2, 2, 3])                     # (se sortea igual para no alterar la secuencia)
    near_lane = i % 3 == 2
    ly = LANE_NEAR if near_lane else LANE_FAR
    h = round(PERSP_K * (ly - HORIZON) * min(h, 37) / 38)      # regla de perspectiva: ningún extra más alto que los protagonistas
    span_i = SPAN if near_lane else SPAN_FAR_LANE
    k = 1 if near_lane else 2
    v = k * span_i / WALK                                       # relativo a la cámara (siempre hacia la derecha)
    world = v - NEAR_SPEED                                      # propio: + derecha, - izquierda
    flip = world > 0                                            # mira hacia donde camina
    A_, cyc_ = gait_params(h, world)
    random.choice([.45, .5, .55])                               # (mismo consumo aleatorio que antes)
    x0_c = i * span_i / 11 + random.uniform(-8, 8)
    if i not in CAST_NEAR:                             # (los sorteos se hacen igual para no alterar la secuencia)
        continue
    fr = walk_frames(lambda ph, a, h=h, who=CAST[CAST_NEAR[i]]: civ(h, who, ph, a), A_)
    s = sprite_group(fr, 0, -h, step=cyc_, freeze_img=frozen(fr[0]), flip=flip)
    crowd_back.append((ly, f'<g style="{track(x0_c, v, span_i, MARGIN, ly)}">{s}</g>'))
crowd_back.append((LANE_FAR, dog_walker))                    # paseador de perro (una sola vez por vuelta)
crowd_back = [g_ for _, g_ in sorted(crowd_back, key=lambda c: c[0])]   # el carril de enfrente se dibuja primero
body.extend(crowd_back)

# ============================================================ la mujer del vestido rojo (y el agente)
WY = LANE_FAR
WH, APPEAR, TURN = round(PERSP_K * (WY - HORIZON)), 14.3 + SHIFT, 18.6 + SHIFT                                            # carril medio: entre la multitud y los protagonistas
W_WORLD = 47 - NEAR_SPEED                                # su velocidad propia (WV relativo menos la cámara)
A_w, cyc_w = gait_params(WH, W_WORLD)
wred = walk_frames(lambda ph, a: civ(WH, RED_LOOK, ph, a), A_w)
wagt = walk_frames(lambda ph, a: civ(WH, AGENT_LOOK, ph, a), A_w)
# aparece de golpe (con un parpadeo) y cruza; al "mirá de nuevo" se vuelve agente
css.append(f"@keyframes wred{{0%,{pct(APPEAR) - .001:.3f}%{{opacity:0}}{pct(APPEAR):.3f}%{{opacity:1}}"
           f"{pct(APPEAR + .08):.3f}%{{opacity:.15}}{pct(APPEAR + .16):.3f}%,{pct(TURN) - .001:.3f}%{{opacity:1}}"
           f"{pct(TURN):.3f}%,100%{{opacity:0}}}}")
css.append(f"@keyframes wagt{{0%,{pct(TURN) - .001:.3f}%{{opacity:0}}{pct(TURN):.3f}%{{opacity:1}}{pct(TURN + .1):.3f}%{{opacity:.2}}"
           f"{pct(TURN + .2):.3f}%{{opacity:1}}{pct(TURN + .3):.3f}%{{opacity:.4}}{pct(TURN + .4):.3f}%,99.9%{{opacity:1}}100%{{opacity:0}}}}")
GRADE = "red"
w_red = f'<g opacity="0" style="animation:wred {T}s infinite linear">{sprite_group(wred, 0, -WH, step=cyc_w, flip=True)}</g>'
GRADE = "scene"
w_agt = (f'<g opacity="0" style="animation:wagt {T}s infinite linear">'
         f'{sprite_group(wagt, 0, -WH, step=cyc_w, freeze_img=frozen(wagt[0]), flip=True)}</g>')
WV, WX0 = 47, -10                                   # más rápida que la cámara; pasa junto a Lucas ~17.6 s
x_at = lambda t: WX0 + WV * (t - APPEAR)
kw = nid("wk")
css.append(f"@keyframes {kw}{{0%,{pct(APPEAR):.3f}%{{transform:translate({WX0}px,{WY}px)}}"
           f"{pct(F0):.3f}%,{pct(F1):.3f}%{{transform:translate({x_at(F0):.1f}px,{WY}px)}}"
           f"100%{{transform:translate({x_at(F0) + WV * (T - F1):.1f}px,{WY}px)}}}}")
body.append(f'<g style="transform:translate({WX0}px,{WY}px);animation:{kw} {T}s infinite linear">{w_red}{w_agt}</g>')

# ============================================================ protagonistas
FEET = LANE_NEAR
PH = round(PERSP_K * (FEET - HORIZON))                  # misma regla que el resto de la gente


# ============================================================ protagonistas (diseño propio, a 4x)
HERO_STYLE = {
    "neo": dict(coat=(16, 16, 19), coat_hi=(96, 98, 110), inner=(40, 40, 46), inner_hi=(60, 60, 68), pants=(16, 16, 18),
                boot=(14, 14, 16), boot_hi=(60, 60, 66), skin=(212, 166, 134), skin_sh=(170, 124, 98),
                hair=(56, 38, 26), hair_hi=(92, 66, 46), flare=.05, hem=.92, collar="mao", buttons=False,
                lean=.045, arm=.42),                                   # decidido: inclinado hacia adelante
    "morpheus": dict(coat=(18, 22, 20), coat_hi=(88, 104, 96), inner=(96, 30, 42), inner_hi=(140, 52, 64),
                     pants=(34, 30, 28), boot=(54, 36, 26), boot_hi=(100, 72, 54), skin=(198, 142, 108),
                     skin_sh=(160, 108, 80), hair=None, hair_hi=None, flare=.08, hem=.93, collar="lapel", buttons=True,
                     lean=.02, arm=.28),                              # erguido y solemne
}


def _poly(d, pts, col):
    d.polygon([(float(x), float(y)) for x, y in pts], fill=col)


def _seg(d, p0, p1, w0, w1, col):
    limb(d, p0, p1, w0, w1, col)


def claude_spark(size=13):
    """Asterisco tipo logo de Claude: rayos en cuña que se afinan, largos levemente desparejos."""
    S8 = 8
    R = size * S8 / 2
    big = Image.new("L", (size * S8, size * S8), 0); d8 = ImageDraw.Draw(big)
    c8 = size * S8 / 2
    rays = [1.0, .84, .96, .8, 1.0, .88, .93, .82]           # 8 rayos gruesos: se leen a 13 px
    for i_, ln in enumerate(rays):
        ang = i_ * 2 * np.pi / len(rays) + .13
        tip = (c8 + np.cos(ang) * R * ln, c8 + np.sin(ang) * R * ln)
        side = .6
        b1 = (c8 + np.cos(ang + side) * R * .25, c8 + np.sin(ang + side) * R * .25)
        b2 = (c8 + np.cos(ang - side) * R * .25, c8 + np.sin(ang - side) * R * .25)
        d8.polygon([b1, tip, b2], fill=255)
    d8.ellipse([c8 - R * .22, c8 - R * .22, c8 + R * .22, c8 + R * .22], fill=255)
    a = np.asarray(big.resize((size, size), Image.BOX), dtype=float) / 255
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    px_ = out.load()
    yy_, xx_ = np.mgrid[0:size, 0:size]
    rr_ = np.hypot(xx_ - (size - 1) / 2, yy_ - (size - 1) / 2)
    for y_ in range(size):
        for x_ in range(size):
            if a[y_, x_] > .3:
                col = (240, 150, 114) if rr_[y_, x_] < size * .14 else ((217, 119, 87) if a[y_, x_] > .55 else (196, 102, 74))
                px_[x_, y_] = col + (255,)
    return out


# Cabezas de los protagonistas: dibujo propio a HR x, con planos de luz.
HERO_HEAD = {
    "neo": dict(skin=(208, 164, 134), hair=(48, 34, 26), hair_hi=(104, 76, 54), hair_sh=(24, 17, 14), brow=(34, 24, 19),
                lens=(22, 30, 36), lens_hi=(112, 136, 146), frame=(118, 126, 130)),
    "morpheus": dict(skin=(192, 144, 114), hair=(138, 138, 134), hair_hi=(196, 196, 190), hair_sh=(78, 80, 80), brow=(92, 90, 86),
                     lens=(84, 46, 24), lens_hi=(206, 140, 84), frame=(30, 27, 26)),
}


def hero_head(kind, u):
    """Perfil adusto y afeitado, mirando a la izquierda. u: píxeles finales por unidad de cabeza.
    Devuelve (parche RGBA, x, y del centro del cráneo dentro del parche)."""
    c = HERO_HEAD[kind]
    K = 6                                                     # supermuestreo
    wu, hu, ox, oy = 5.6, 6.6, 2.7, 3.0                       # lienzo y origen, en unidades
    w_, h_ = int(wu * u), int(hu * u)
    im = Image.new("RGBA", (w_ * K, h_ * K), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    k = u * K
    P = lambda pts: [((x + ox) * k, (y + oy) * k) for x, y in pts]
    poly = lambda pts, col: d.polygon(P(pts), fill=col)
    ell = lambda x, y, rx, ry, col: d.ellipse(P([(x - rx, y - ry)])[0] + P([(x + rx, y + ry)])[0], fill=col)
    line = lambda pts, col, w=.09: d.line(P(pts), fill=col, width=max(1, int(w * k)), joint="curve")
    sk = c["skin"]
    hi, sh, dp, dk = _sh(sk, 1.1, 8), _sh(sk, .8), _sh(sk, .62), _sh(sk, .44)
    old = kind == "morpheus"
    # cuello ancho, con el músculo marcado y la sombra de la mandíbula
    poly([(-.62, .9), (.95, .5), (1.12, 3.3), (-.72, 3.3)], sh)
    poly([(-.62, 1.2), (.7, .9), (.5, 1.75), (-.6, 2.05)], dp)
    line([(.62, 1.1), (-.2, 2.9)], dp, .12)
    ell(-.6, 2.15, .13, .2, sh)                                                      # nuez
    # cráneo y perfil: arco superciliar saliente, nariz recta, labios finos, mentón cuadrado
    ell(.12, -.35, 1.5, 1.66, sk)
    prof = [(-.9, -1.75), (-1.2, -1.4), (-1.34, -.95), (-1.42, -.6), (-1.5, -.42), (-1.4, -.2), (-1.44, -.08), (-1.6, .2), (-1.82, .5),
            (-1.8, .6), (-1.66, .68), (-1.46, .7), (-1.44, .8), (-1.54, .92), (-1.44, .99), (-1.5, 1.08), (-1.4, 1.2), (-1.42, 1.3),
            (-1.54, 1.42), (-1.55, 1.66), (-1.4, 1.84), (-1.08, 1.9), (-.3, 1.66), (.42, 1.26), (.66, .8), (.8, 0), (.6, -1.6)]
    poly(prof, sk)
    poly([(-1.2, -1.4), (-1.34, -.95), (-1.44, -.56), (-1.1, -.6), (-.9, -1.4)], hi)     # frente
    poly([(-1.44, -.08), (-1.6, .2), (-1.8, .5), (-1.62, .5), (-1.38, 0)], hi)           # caballete
    poly([(-1.05, .28), (-.35, .16), (-.2, .4), (-.95, .52)], hi)                       # pómulo
    poly([(-.95, .56), (-.15, .42), (.55, .5), (.42, 1.1), (-.35, 1.34), (-.72, 1.1)], _sh(sk, .91))   # mejilla hundida
    poly([(-.5, .66), (.1, .54), (.3, .8), (-.22, 1.1)], _sh(sk, .85))
    poly([(-1.08, 1.9), (-.3, 1.66), (.42, 1.26), (.6, .92), (.34, 1.05), (-.36, 1.44), (-1.1, 1.68)], _sh(sk, .72))   # filo de la mandíbula
    line([(-1.02, 1.6), (-.36, 1.38), (.3, 1.02)], _sh(sk, .95), .07)
    poly([(-1.52, 1.42), (-1.54, 1.62), (-1.36, 1.66), (-1.3, 1.44)], hi)                # mentón
    poly([(-1.4, 1.2), (-1.42, 1.3), (-1.1, 1.3), (-1.12, 1.18)], dp)                    # bajo el labio
    poly([(-1.78, .6), (-1.46, .7), (-1.3, .62), (-1.42, .5)], dp)                       # base de la nariz
    line([(-1.32, .5), (-1.24, .62)], dk, .08)
    line([(-1.2, .62), (-1.02, .84), (-1.02, 1.06)], sh if not old else dp, .08)        # surco
    line([(-1.52, .955), (-1.2, .97), (-1.04, 1.04)], dk, .09)                          # boca cerrada, comisura hacia abajo
    line([(-1.47, 1.06), (-1.24, 1.08)], _mix(sk, (120, 60, 56), .4), .07)
    if old:                                                                                # líneas de la edad
        line([(-1.22, -1.12), (-.7, -1.2)], sh, .06); line([(-1.28, -.88), (-.72, -.95)], sh, .06)
        line([(-.62, .22), (-.34, .3)], dp, .06); line([(-.86, 1.1), (-.8, 1.36)], sh, .06)
    # oreja
    ell(.5, .06, .3, .47, sh); ell(.47, .02, .23, .38, sk); ell(.53, .04, .13, .26, dp)
    line([(.36, .3), (.44, .46)], sk, .13)
    # pelo
    H_, HH, HS_ = c["hair"], c["hair_hi"], c["hair_sh"]
    if old:                                                                                # canoso, corto y peinado hacia atrás
        poly([(-1.18, -1.42), (-1.0, -1.86), (-.5, -2.16), (.2, -2.22), (.95, -1.98), (1.48, -1.35), (1.68, -.55), (1.56, .3),
              (1.2, .95), (.9, 1.02), (.84, .3), (.78, -.3), (.42, -.52), (.16, -.5), (.12, .3), (-.06, .34), (-.1, -.55), (-.3, -1.08), (-.8, -1.34)], H_)
        poly([(.78, -.3), (1.68, -.5), (1.56, .3), (1.2, .95), (.9, 1.02), (.84, .3)], HS_)
        for j in range(8):                                                                # mechones marcados por el peine
            t = j / 7
            line([(-1.08 + .28 * t, -1.5 + .12 * t), (-.5 + .3 * t, -2.02 + .5 * t), (.35 + .2 * t, -2.06 + .72 * t), (1.36 - .1 * t, -1.2 + 1.0 * t)],
                 _mix(H_, HH, .6) if j % 3 == 0 else _mix(H_, HS_, .55) if j % 3 == 2 else _sh(H_, 1.1), .07)
    else:                                                                                  # rulos oscuros, laterales cortos
        poly([(-.95, -1.35), (-.7, -1.95), (.3, -2.2), (1.1, -1.8), (1.6, -.9), (1.6, .2), (1.2, 1.0), (.92, 1.05), (.84, .3), (.78, -.35),
              (.4, -.5), (.16, -.46), (.12, .36), (-.06, .4), (-.1, -.55), (-.35, -1.05)], HS_)
        rh = random.Random(77)
        curls = []
        for a_ in np.linspace(-2.95, .35, 11):                                            # contorno
            curls.append((.18 + 1.42 * np.cos(a_), -.72 + 1.5 * np.sin(a_), rh.uniform(.36, .52)))
        for _ in range(20):
            a_, r_ = rh.uniform(-3.05, .5), rh.uniform(.25, .95)
            x, y = .2 + 1.4 * r_ * np.cos(a_), -.75 + 1.42 * r_ * np.sin(a_)
            if y < np.interp(x, [-1.3, -.4, .1, .8, 1.5], [-1.25, -1.1, -.75, -.55, .5]):
                curls.append((x, y, rh.uniform(.34, .5)))
        curls += [(-1.12, -1.4, .36), (-.72, -1.2, .3), (-1.3, -1.12, .2)]               # caen sobre la frente
        for x, y, r_ in curls:
            ell(x, y, r_, r_ * .92, HS_); ell(x - .03, y - .04, r_ * .82, r_ * .76, H_)
            bb = P([(x - r_ * .6, y - r_ * .6)])[0] + P([(x + r_ * .55, y + r_ * .5)])[0]
            lit = max(0.0, min(1.0, (-.25 - y) / 1.6 + (.4 - x) * .18))
            d.arc(bb, 185, 320, fill=_mix(H_, HH, .25 + .75 * lit), width=max(1, int(.11 * k)))
            d.arc(bb, 20, 130, fill=HS_, width=max(1, int(.07 * k)))
    # ceño: ceja baja e inclinada hacia la nariz, cuenca en sombra
    poly([(-1.4, -.3), (-.72, -.42), (-.62, .12), (-1.34, .1)], dp)
    poly([(-1.5, -.36), (-1.44, -.54), (-.7, -.74), (-.6, -.62), (-1.0, -.52)], c["brow"])
    line([(-1.4, -.62), (-1.34, -.78)], dp, .07)
    # anteojos: rectangulares de metal (Lucas) / ámbar de marco oscuro (Claude)
    fr, ln_, lh_ = c["frame"], c["lens"], c["lens_hi"]
    if old:
        ell(-1.1, -.02, .47, .4, fr); ell(-1.1, -.02, .37, .3, ln_)
        d.pieslice(P([(-1.47, -.32)])[0] + P([(-.73, .28)])[0], 195, 300, fill=_mix(ln_, lh_, .55))
        line([(-1.3, .1), (-1.12, -.22)], lh_, .07)
    else:
        poly([(-1.68, -.38), (-.62, -.42), (-.58, .3), (-1.46, .34), (-1.62, .2)], fr)
        poly([(-1.62, -.32), (-.67, -.36), (-.64, .24), (-1.44, .28), (-1.57, .17)], ln_)
        poly([(-1.59, -.29), (-.7, -.33), (-.69, -.18), (-1.57, -.13)], _mix(ln_, lh_, .4))
        line([(-1.3, .16), (-1.02, -.24)], lh_, .08); line([(-1.12, .16), (-.9, -.16)], _mix(ln_, lh_, .5), .05)
    line([(-.64, -.24), (.42, -.2)], fr, .11)
    return _finish(im, w_, h_), ox * u, oy * u


def stamp_head(im, kind, neck_x, neck_y, collar_y):
    """Cabeza de los protagonistas, a HR x. neck_*: base del cuello; collar_y: borde de arriba del cuello del tapado."""
    u_h = 1.86 * HR
    patch, ox, oy = hero_head(kind, u_h)
    hx, hy = neck_x + .02 * u_h, neck_y - (2.5 if kind == "morpheus" else 2.65) * u_h
    # el cuello se corta en el borde del tapado: la cabeza va detrás de la ropa
    a = np.asarray(patch).copy()
    y0 = int(round(hy - oy))
    cut = max(0, int(round(collar_y + .012 * im.height)) - y0)
    a[cut:, :, 3] = 0
    paste_patch(im, Image.fromarray(a, "RGBA"), int(round(hx - ox)), y0)


def claude_pin(d, cx_, cy_, r_):
    """Prendedor con la chispa de Claude (8 rayos en cuña), para la solapa del tapado."""
    for i_ in range(8):
        ang = i_ * np.pi / 4 + .13
        ln = 1.0 if i_ % 2 == 0 else .82
        tip = (cx_ + np.cos(ang) * r_ * ln, cy_ + np.sin(ang) * r_ * ln)
        b1 = (cx_ + np.cos(ang + .6) * r_ * .28, cy_ + np.sin(ang + .6) * r_ * .28)
        b2 = (cx_ + np.cos(ang - .6) * r_ * .28, cy_ + np.sin(ang - .6) * r_ * .28)
        d.polygon([b1, tip, b2], fill=(217, 119, 87))
    d.ellipse([cx_ - r_ * .3, cy_ - r_ * .3, cx_ + r_ * .3, cy_ + r_ * .3], fill=(240, 150, 114))


def rim_light(im, col):
    """Filo de luz fría de un píxel en los bordes de arriba y de adelante: separa la ropa negra del fondo."""
    a = np.asarray(im).astype(float).copy()
    m = a[..., 3] > 0
    dark_ = m & (a[..., :3].max(-1) < 70)
    up, left = np.zeros_like(m), np.zeros_like(m)
    up[1:], left[:, 1:] = m[:-1], m[:, :-1]
    e = dark_ & (~up | ~left)
    a[e, :3] = a[e, :3] * .45 + np.array(col, float) * .55
    return Image.fromarray(a.astype(np.uint8), "RGBA")


HERO_N = 12                                              # cuadros de marcha: más que la multitud, para que el tapado ondee
HERO_CW = .96                                            # ancho del lienzo (fracción del alto): entra el vuelo del tapado
HERO_BOX = .62                                           # ancho nominal con el que se ubican en la escena
WARDROBE = {
    # Lucas: tapado negro ceñido, cuello mao alto, cierre cruzado con broches de plata, forro petróleo
    "neo": dict(ramp=[(7, 8, 11), (13, 14, 18), (21, 23, 28), (33, 36, 43), (54, 59, 69), (92, 100, 114), (150, 160, 176)],
                lining=[(8, 20, 30), (14, 36, 52), (24, 58, 80), (40, 88, 116), (74, 130, 158)], metal=(176, 184, 190),
                trail=.17, flare=.05, waist=.072, croc=False),
    # Claude: cuero grabado, solapas anchas, cuello levantado, chaleco bordó con cadena, forro bordó
    "morpheus": dict(ramp=[(8, 11, 10), (15, 19, 17), (24, 30, 27), (38, 46, 41), (60, 71, 63), (98, 111, 99), (152, 164, 148)],
                     lining=[(34, 8, 14), (62, 14, 24), (94, 24, 36), (130, 40, 52), (172, 74, 80)], metal=(206, 172, 96),
                     trail=.15, flare=.075, waist=.08, croc=True),
}


def _cloth(d, point, shade, ramp, ns=54, nv=30):
    """Superficie de tela: point(s, v) -> (x, y) y shade(s, v) -> 0..1, pintada con los tonos planos de ramp."""
    ss, vv = np.linspace(0, 1, ns + 1), np.linspace(0, 1, nv + 1)
    g = [[point(s, v) for s in ss] for v in vv]
    for j in range(nv):
        for i in range(ns):
            k = shade((ss[i] + ss[i + 1]) / 2, (vv[j] + vv[j + 1]) / 2)
            c = ramp[int(np.clip(k * len(ramp), 0, len(ramp) - 1))]
            d.polygon([g[j][i], g[j][i + 1], g[j + 1][i + 1], g[j + 1][i]], fill=c, outline=c)


def hero(kind, H_, phase=0.0, amp=.36, facing_right=False, arms_back=0.0):
    """Claude (Morpheus) o Lucas (Neo) de perfil, caminando hacia la izquierda. Dibujado a 4x y reducido."""
    st, wd = HERO_STYLE[kind], WARDROBE[kind]
    ramp, lin, metal = wd["ramp"], wd["lining"], wd["metal"]
    old = kind == "morpheus"
    S_ = 4                                                    # supermuestreo sobre la resolución final (HR x)
    Hs = H_ * HR * S_
    pad_top = int(.12 * Hs)
    Wc = int(HERO_CW * Hs)
    img = Image.new("RGBA", (Wc, int(Hs + pad_top + .1 * Hs)), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = Wc * .5
    px = lambda f: max(1, int(round(f * Hs)))
    dark = lambda c, f=.7: tuple(int(min(255, v * f)) for v in c)
    # --- marcha: muslo, rodilla, tobillo
    th_l, sh_l = .205 * Hs, .225 * Hs
    legs = gait_legs(phase, th_l + sh_l, amp)
    drop = (th_l + sh_l) - max(th_l * np.cos(t) + sh_l * np.cos(t - k) for t, k in legs)
    hip_y = pad_top + .52 * Hs + drop
    Yd = lambda f: pad_top + f * Hs + drop                    # alto desde la coronilla; el cuerpo baja con el paso
    XL = lambda f, yf: cx + f * Hs - (.52 - yf) * Hs * np.tan(st["lean"])   # + atrás, - adelante, con la inclinación
    Q = lambda x, y: (XL(x, y), Yd(y))
    line = lambda pts, col, w=.006: d.line([Q(*p) for p in pts], fill=col, width=px(w), joint="curve")
    pts = []
    for t, k in legs:
        kx, ky = cx - th_l * np.sin(t), hip_y + th_l * np.cos(t)
        pts.append(((kx, ky), (kx - sh_l * np.sin(t - k), ky + sh_l * np.cos(t - k)), t, k))

    def leg(i, sh):
        (kx, ky), (ax, ay), t, k = pts[i]
        pc, bc, bh = dark(st["pants"], sh), dark(st["boot"], sh), dark(st["boot_hi"], sh)
        _seg(d, (cx, hip_y), (kx, ky), .1 * Hs, .076 * Hs, pc)
        _seg(d, (kx, ky), (ax, ay), .074 * Hs, .056 * Hs, pc)
        d.line([(cx - .03 * Hs, hip_y), (kx - .026 * Hs, ky), (kx + (ax - kx) * .4 - .024 * Hs, ky + (ay - ky) * .4)],
               fill=dark(st["pants"], 1.9 * sh), width=px(.007))                       # raya del pantalón
        for q in (-.02, .008):                                                         # pliegues de la rodilla
            d.line([(kx - .03 * Hs, ky + q * Hs), (kx + .02 * Hs, ky + (q + .016) * Hs)], fill=dark(pc, .55), width=px(.005))
        # bota alta: caña con vuelta, correas con hebilla, empeine curvo y taco
        at = lambda q, o: (kx + (ax - kx) * q + o * Hs, ky + (ay - ky) * q)
        _poly(d, [at(.4, -.043), at(.4, .04), at(1, .034), at(1, -.034)], bc)
        d.line([at(.41, -.043), at(.41, .04)], fill=bh, width=px(.008))
        d.line([at(.45, -.03), at(.95, -.024)], fill=bh, width=px(.006))
        toe = max(0.0, k - .25) * .05 * Hs
        F_ = lambda x, y, lift=0.0: (ax + x * .8 * Hs, ay + y * Hs + toe * lift)
        _poly(d, _smooth([F_(.036, -.03), F_(-.034, -.03), F_(-.075, -.004, .6), F_(-.118, .016, 1), F_(-.124, .036, 1), F_(.036, .036)], 6), bc)
        _poly(d, [F_(-.124, .034, 1), F_(-.05, .036, .5), F_(-.02, .03), F_(.038, .03), F_(.038, .05), F_(-.012, .05), F_(-.018, .042),
                  F_(-.124, .05, 1)], dark((40, 40, 42), sh))                          # suela y taco
        d.line([F_(-.108, .012, 1), F_(-.07, -.006, .6), F_(-.034, -.024)], fill=bh, width=px(.007))
        for q in (.62, .82):
            d.line([at(q, -.04), at(q, .038)], fill=dark(bh, .62), width=px(.009))
            bx, by = at(q, -.02)
            d.rectangle([bx - .008 * Hs, by - .009 * Hs, bx + .008 * Hs, by + .009 * Hs], outline=dark(metal, sh * .85), width=px(.004))

    mv = float(np.clip(amp / .3, 0, 1))                       # 0 quieto .. 1 caminando
    w2 = 2 * np.pi * 2 * phase                                # el tapado ondea una vez por paso
    near_x = (pts[0][1][0] - cx) / Hs                         # tobillo cercano: empuja la abertura

    def skirt(far):
        """Faldón: far = lado de atrás, del que se ve el forro."""
        o = .55 if far else 0.0
        tr = (wd["trail"] + .035 * np.sin(w2 + o)) * mv + (.05 if far else 0) * mv + .012
        edge = -.085 - .02 * mv if far else -.01 + .30 * near_x * mv + (0 if mv > .3 else -.055)

        def point(s, v):
            xf = -.075 * (1 - v) + edge * v - .014 * np.sin(np.pi * v)
            xb = wd["waist"] + wd["flare"] * v + tr * v ** 1.7 + .026 * mv * v * np.sin(w2 + o - 5.2 * v)
            fold = .007 * v * np.sin(2 * np.pi * (4 * s) + w2 * .5 * 2)
            hem = (.905 if old else .895) - .075 * mv * s ** 1.6 + v * .011 * np.sin(2 * np.pi * 2.5 * s - w2 + o) * (.35 + .65 * mv)
            y = .425 + (hem - .425) * v
            return XL(xf + (xb - xf) * s + fold, min(y, .52)), Yd(y)

        def shade(s, v):
            c = np.cos(2 * np.pi * (3.6 * s ** .85 - .28 * v * (1 - s)) + .5 * np.sin(w2 + 2 * s) * mv)
            if far:
                return .34 + .26 * c - .22 * (1 - v) + .1 * s
            k = .25 + .13 * c + .5 * max(0.0, c) ** 5 * (.25 + .75 * np.sin(np.pi * min(1, v * .85 + .12))) - .1 * s * (1 - v)
            if wd["croc"]:                                    # cuero grabado: escamas apenas marcadas
                k += .07 if (int(s * 26) + int(v * 22)) % 2 and k > .2 else 0
            return k - (.12 if v > .965 else 0)

        _cloth(d, point, shade, lin if far else ramp, 78 if wd["croc"] else 60, 44)
        edge_l = [point(0, v) for v in np.linspace(0, 1, 24)]
        hem_l = [point(s, .985) for s in np.linspace(0, 1, 40)]
        if not far:
            d.line(edge_l, fill=ramp[5], width=px(.009), joint="curve")                # vista delantera
            d.line([(x + .018 * Hs, y) for x, y in edge_l[2:]], fill=ramp[1], width=px(.004), joint="curve")   # pespunte
            d.line([point(1, v) for v in np.linspace(.05, 1, 24)], fill=ramp[3], width=px(.006), joint="curve")
        d.line(hem_l, fill=(lin[4] if far else ramp[4]), width=px(.005), joint="curve")

    def arm(alpha, k_, skin_c):
        tone = lambda i: dark(ramp[i], k_)
        kb = arms_back
        sx, sy = XL(.012, .21), Yd(.21)
        up_l, fo_l = .16 * Hs, .15 * Hs
        alpha = alpha * (1 - kb) - .5 * kb                     # el brazo se lleva hacia atrás
        ex, ey = sx - up_l * np.sin(alpha), sy + up_l * np.cos(alpha)
        beta = (alpha + .3) * (1 - kb) + (-.12) * kb
        hx_, hy_ = ex - fo_l * np.sin(beta), ey + fo_l * np.cos(beta)
        # manga en capas: sombra, cuero, luz (la luz viene de adelante y arriba)
        for off, w0, w1, w2_, i in ((0, .118, .086, .068, 1), (-.008, .094, .064, .05, 2), (-.02, .05, .034, .028, 3)):
            o_ = off * Hs
            _seg(d, (sx + o_, sy), (ex + o_, ey), w0 * Hs, w1 * Hs, tone(i))
            _seg(d, (ex + o_, ey), (hx_ + o_, hy_), w1 * Hs, w2_ * Hs, tone(i))
        d.line([(sx - .036 * Hs, sy - .006 * Hs), (sx - .04 * Hs + (ex - sx) * .5, sy + (ey - sy) * .5), (ex - .03 * Hs, ey - .02 * Hs)],
               fill=tone(5), width=px(.009), joint="curve")
        for q, i in ((-.028, 4), (-.012, 0), (.004, 4), (.018, 0)):                    # arrugas del codo
            d.arc([ex - .036 * Hs, ey + (q - .012) * Hs, ex + .034 * Hs, ey + (q + .02) * Hs], 20, 160, fill=tone(i), width=px(.005))
        ux, uy = -np.sin(beta), np.cos(beta)
        at = lambda al, ac: (hx_ + (ux * al - uy * ac) * Hs, hy_ + (uy * al + ux * ac) * Hs)   # ac > 0: adelante
        # mano cerrada
        _poly(d, [at(.004, -.022), at(.004, .024), at(.022, .032), at(.046, .03), at(.056, .012), at(.054, -.014), at(.034, -.026)], skin_c)
        for q in (.026, .038):
            d.line([at(q, .03), at(q + .002, .008)], fill=dark(skin_c, .62), width=px(.004))
        d.line([at(.014, .006), at(.03, -.004), at(.046, .002)], fill=dark(skin_c, .72), width=px(.006))
        # puño ancho dado vuelta, con vivo de forro y gemelo
        _poly(d, [at(-.05, -.04), at(-.05, .04), at(.008, .044), at(.008, -.042)], tone(2))
        _poly(d, [at(-.05, .012), at(-.05, .04), at(.008, .044), at(.008, .016)], tone(4))
        d.line([at(-.05, -.04), at(-.05, .04)], fill=tone(5), width=px(.006))
        d.line([at(.006, -.042), at(.006, .044)], fill=dark(lin[3], k_), width=px(.009))
        cxx, cyy = at(-.022, -.012)
        d.ellipse([cxx - .007 * Hs, cyy - .007 * Hs, cxx + .007 * Hs, cyy + .007 * Hs], fill=dark(metal, k_))

    a_near = -legs[0][0] * st["arm"]
    # ------------------------------ de atrás hacia adelante
    arm(-a_near, .62, st["skin_sh"])
    skirt(True)
    leg(1, .7)
    leg(0, 1.0)
    skirt(False)
    # torso: pecho y espalda con volumen, cintura entallada
    yt = [.158, .19, .235, .3, .37, .43, .452]
    fr = [-.045, -.088, -.112, -.112, -.094, -.078, -.08]
    bk = [.058, .092, .108, .1, .082, wd["waist"], wd["waist"] + .006]

    def tpoint(s, v):
        y = .158 + (.452 - .158) * v
        a_, b_ = np.interp(y, yt, fr), np.interp(y, yt, bk)
        return Q(a_ + (b_ - a_) * s, y)

    def tshade(s, v):
        k = .2 + .24 * np.exp(-((s - .42) / .13) ** 2) + .13 * np.exp(-((s - .93) / .05) ** 2) - .1 * (s > .62) * (s < .88)
        k += .1 * np.cos(2 * np.pi * (2.2 * s + 3.2 * v)) * np.clip((v - .55) * 2.4, 0, 1)   # frunces hacia la cintura
        if wd["croc"]:
            k += .06 if (int(s * 15) + int(v * 17)) % 2 and k > .2 else 0
        return k
    _cloth(d, tpoint, tshade, ramp, 46, 34)
    dot = lambda x, y, r, c: d.ellipse([XL(x, y) - r * Hs, Yd(y) - r * Hs, XL(x, y) + r * Hs, Yd(y) + r * Hs], fill=c)
    if old:
        # chaleco bordó de satén con botones, camisa y corbata oscura, cadena de reloj
        vest = [Q(-.05, .162), Q(-.02, .165), Q(-.028, .3), Q(-.042, .452), Q(-.08, .452), Q(-.095, .37), Q(-.112, .29), Q(-.109, .225), Q(-.088, .19)]
        _poly(d, vest, lin[2])
        _poly(d, [Q(-.088, .19), Q(-.109, .225), Q(-.112, .3), Q(-.095, .37), Q(-.08, .452), Q(-.07, .452), Q(-.084, .36), Q(-.098, .29), Q(-.094, .22)], lin[3])
        for y0 in (.265, .325, .385):
            line([(-.09, y0), (-.045, y0 + .028)], lin[1], .005)
        _poly(d, [Q(-.05, .155), Q(-.022, .16), Q(-.05, .245), Q(-.1, .215), Q(-.085, .185)], (112, 116, 112))     # camisa
        _poly(d, [Q(-.066, .172), Q(-.048, .176), Q(-.064, .25), Q(-.09, .235)], (18, 20, 22))                       # corbata
        for yy in (.268, .308, .348, .388, .428):
            dot(np.interp(yy, yt, fr) + .02, yy, .0075, metal)
        line([(-.078, .35), (-.066, .378), (-.048, .384), (-.036, .366)], metal, .005)                              # cadena
        # solapa ancha en pico, con filo brillante y ojal
        lap = [Q(-.03, .155), Q(.03, .158), Q(.034, .215), Q(.056, .246), Q(.012, .262), Q(-.034, .405), Q(-.046, .4), Q(-.036, .27), Q(-.052, .2)]
        _poly(d, lap, ramp[2])
        _poly(d, [Q(-.03, .155), Q(-.052, .2), Q(-.036, .27), Q(-.046, .4), Q(-.03, .3), Q(-.014, .225)], ramp[3])
        line([(.034, .215), (.056, .246), (.012, .262), (-.034, .405)], ramp[5], .007)
        line([(-.052, .2), (.034, .215)], ramp[0], .006)
        line([(-.052, .2), (-.036, .27), (-.046, .4)], ramp[5], .007)
    else:
        # cierre cruzado con broches, canesú y paneles acolchados en el pecho
        _poly(d, [Q(-.05, .16), Q(-.088, .19), Q(-.112, .24), Q(-.112, .3), Q(-.094, .37), Q(-.078, .43), Q(-.05, .43), Q(-.052, .3), Q(-.02, .18)], ramp[2])
        _poly(d, [Q(-.088, .19), Q(-.112, .24), Q(-.112, .3), Q(-.094, .37), Q(-.082, .37), Q(-.098, .29), Q(-.096, .23)], ramp[4])
        for y0 in (.225, .262, .299, .336, .373, .408):
            line([(np.interp(y0, yt, fr) + .004, y0), (-.05, y0 + .012)], ramp[0], .005)
            line([(np.interp(y0, yt, fr) + .004, y0 + .008), (-.052, y0 + .019)], ramp[4], .003)
        line([(-.018, .175), (-.05, .3), (-.048, .43)], ramp[5], .009)
        line([(-.006, .175), (-.038, .3), (-.036, .43)], ramp[0], .005)
        for yy in (.215, .262, .309, .356, .403):
            x_ = np.interp(yy, [.175, .3, .43], [-.018, -.05, -.048]) + .004
            line([(x_ - .011, yy), (x_ + .013, yy + .003)], metal, .008)
            line([(x_ - .011, yy + .006), (x_ + .013, yy + .009)], ramp[0], .003)
    # cinturón con hebilla
    line([(-.082, .437), (0, .444), (wd["waist"] + .004, .438)], ramp[0], .026)
    line([(-.082, .428), (0, .435), (wd["waist"] + .004, .429)], ramp[4], .004)
    bx, by = Q(-.06, .439)
    d.rectangle([bx - .015 * Hs, by - .016 * Hs, bx + .015 * Hs, by + .016 * Hs], fill=dark(metal, .9))
    d.rectangle([bx - .008 * Hs, by - .009 * Hs, bx + .008 * Hs, by + .009 * Hs], fill=ramp[0])
    # bolsillo en diagonal con vivo
    line([(.03, .475), (.062, .52)], ramp[0], .012); line([(.024, .478), (.056, .523)], ramp[5], .005)
    arm(a_near, 1.0, st["skin"])
    # hombrera estructurada
    line([(-.03, .176), (.02, .163), (.066, .178), (.086, .206)], ramp[5], .007)
    if not old:
        _poly(d, [Q(-.046, .108), Q(.052, .1), Q(.066, .18), Q(-.052, .186)], ramp[2])        # cuello mao alto
        _poly(d, [Q(-.046, .108), Q(-.028, .107), Q(-.032, .185), Q(-.052, .186)], ramp[4])
        line([(-.046, .108), (.052, .1)], ramp[5], .007)
        line([(-.05, .17), (.064, .164)], ramp[0], .005)
        dot(-.04, .147, .008, metal)
    else:
        claude_pin(d, XL(-.034, .222), Yd(.222), .022 * Hs)
    out = _finish(img, int(Wc / S_), int(img.height / S_)).copy()
    out = rim_light(out, st["coat_hi"])
    neck_x, neck_y = XL(-.01, .165) / S_, Yd(.165) / S_       # base del cuello (en píxeles finales)
    stamp_head(out, kind, neck_x, neck_y, Yd(.152 if old else .1) / S_)
    if old:                                                    # cuello levantado: abraza la nuca, por delante del pelo
        img = Image.new("RGBA", img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(img)
        _poly(d, [Q(-.05, .2), Q(-.034, .16), Q(.0, .138), Q(.034, .112), Q(.066, .104), Q(.074, .14), Q(.072, .185), Q(.03, .186)], ramp[2])
        _poly(d, [Q(.034, .112), Q(.066, .104), Q(.074, .14), Q(.072, .185), Q(.052, .186), Q(.054, .14)], ramp[1])
        line([(-.05, .2), (-.034, .16), (0, .138), (.034, .112), (.066, .104)], ramp[5], .007)
        line([(-.03, .19), (.0, .165), (.044, .15)], ramp[3], .005)
        out.alpha_composite(_finish(img, out.width, out.height))
    # recortar abajo para que la suela toque el piso (la imagen termina en la suela)
    a = np.asarray(out)[..., 3] > 0
    out = out.crop((0, 0, out.width, int(np.nonzero(a.any(1))[0].max()) + 1))
    if facing_right:
        out = out.transpose(Image.FLIP_LEFT_RIGHT)
    return out


def hero_w(im):
    """Ancho nominal (lógico) de un protagonista, sin el margen para el vuelo del tapado."""
    return im.width / HR * HERO_BOX / HERO_CW


def hero_frames(fn, A):
    return [fn(i / HERO_N, A) for i in range(HERO_N)]


for i_ in range(HERO_N):
    a0_, a1_ = i_ / HERO_N * 100, (i_ + 1) / HERO_N * 100
    WHEEL_CSS.append(f"@keyframes hw{i_}{{0%,100%{{opacity:0}}{a0_:.2f}%,{a1_ - .01:.2f}%{{opacity:1}}{min(a1_, 99.995):.3f}%{{opacity:0}}}}"
                     if i_ else f"@keyframes hw0{{0%,{a1_ - .01:.2f}%{{opacity:1}}{a1_:.2f}%,100%{{opacity:0}}}}")


def himage(im, x):
    """Protagonista (a HR x) con los pies en FEET; x: borde izquierdo de su ancho nominal."""
    return image(im, x - (im.width / HR - hero_w(im)) / 2, FEET + 1 - im.height / HR, res=HR)


def protagonist(frames, idle, ox, cyc, delay=0.0, idle_seq=None):
    walk = "".join(f'<g opacity="{1 if i == 0 else 0}" style="animation:hw{i} {cyc:.3f}s {delay:.3f}s infinite steps(1)">'
                   f'{himage(f, ox)}</g>' for i, f in enumerate(frames))
    if not idle_seq:
        return (f'<g style="{WALK_VIS}">{walk}</g>'
                f'<g opacity="0" style="{FRZ_VIS}">{himage(idle, ox)}</g>')
    seq = ""
    for (t0, t1), im_ in idle_seq:                        # secuencia de poses durante el final
        seq += f'<g opacity="0" style="{window(t0, t1)}">{himage(im_, ox)}</g>'
    return f'<g style="{WALK_VIS}">{walk}</g>{seq}'


# Final (fondo negro con lluvia de código): Claude se para de frente y lleva las manos a la espalda;
# Lucas se da vuelta y camina hacia él hasta quedar enfrentados.
ARMS0, ARMS1 = F0 + .9, F0 + 2.1                          # Claude lleva los brazos atrás
L_TURN, L_ARRIVE = F0 + 1.3, F0 + 4.3                     # Lucas se da vuelta / llega frente a Claude


# Cada uno con su andar (los dos a la velocidad de la cámara, sin patinar): Claude un poco más alto, con
# zancadas largas y lentas; Lucas con pasos más cortos y frecuentes. Así no caminan sincronizados.
PH_C = round(PH * 1.05)
A_c, cyc_c = gait_params(PH_C, NEAR_SPEED, cadence=1.3, amax=.5)
A_p, cyc_p = gait_params(PH, NEAR_SPEED, cadence=1.0, amax=.5)
cl = hero_frames(lambda ph, a: hero("morpheus", PH_C, ph, a), A_c)
cl_idle = hero("morpheus", PH_C, 0.0, .04, facing_right=True)
cl_back = [hero("morpheus", PH_C, 0.0, .04, facing_right=True, arms_back=k) for k in (.25, .5, .75, 1.0)]
lu = hero_frames(lambda ph, a: hero("neo", PH, ph, a), A_p)
lu_idle = hero("neo", PH, 0.0, .04)
CLX, LUX = 98, 146
# ============================================================ congelado: fundido a negro y lluvia de código
# Todo se apaga a negro (rápido, empezando un instante antes del congelado), cae la lluvia de código de
# Matrix y sólo quedan Claude y Lucas. Al terminar, la lluvia se apaga y la calle vuelve.
css.append(f"@keyframes blackout{{0%{{opacity:1}}{pct(.8):.3f}%,{pct(F0 - .6):.3f}%{{opacity:0}}{pct(F0):.3f}%,100%{{opacity:1}}}}")
css.append(f"@keyframes rainvis{{0%{{opacity:1}}{pct(.6):.3f}%,{pct(F0 - .25):.3f}%{{opacity:0}}{pct(F0 + .5):.3f}%,100%{{opacity:1}}}}")
# Claude y Lucas se disuelven en el código al final y aparecen caminando juntos al empezar
css.append(f"@keyframes heroio{{0%{{opacity:0}}{pct(.7):.3f}%,{pct(T - 1.6):.3f}%{{opacity:1}}{pct(T - .3):.3f}%,100%{{opacity:0}}}}")
body.append(rect(-60, -80, W + 120, H + 160, "#000", f' opacity="0" style="animation:blackout {T}s infinite linear"'))
rrng = random.Random(1999)
RAIN_GLYPHS = [c for c in MINI if c not in " .,'"]
STEP_Y = 6
# Glifos de 5x7 tipo katakana de media anchura (como en la película), números y algún signo; se dibujan a S x
# (un punto = 2 px dibujados, ~2/3 de píxel lógico) y se espejan al azar. Cada columna es una tira raster.
KATA = [
    ["#####", "....#", "...#.", "..##.", "..#..", ".#...", "#...."], ["....#", "...#.", "..##.", ".#.#.", "#..#.", "...#.", "...#."],
    ["..#..", "#####", "#...#", "....#", "...#.", "..#..", ".#..."], [".....", "#####", "..#..", "..#..", "..#..", "..#..", "#####"],
    ["...#.", "#####", "...#.", "..##.", ".#.#.", "#..#.", "..##."], [".#...", "#####", ".#..#", ".#..#", ".#..#", "#...#", "#..##"],
    ["..#..", "#####", "..#..", "#####", "..#..", "..#..", "..#.."], [".#...", ".####", "#...#", "....#", "...#.", "..#..", "##..."],
    [".#...", ".####", "#..#.", "...#.", "...#.", "..#..", ".#..."], [".....", "#####", "....#", "....#", "....#", "....#", "#####"],
    [".#.#.", "#####", ".#.#.", ".#.#.", "...#.", "..#..", ".#..."], ["#....", ".#..#", "#...#", ".#..#", "....#", "...#.", "###.."],
    ["#.#.#", "#.#.#", "#.#.#", "....#", "...#.", "..#..", "##..."], [".###.", ".....", "#####", "..#..", "..#..", ".#...", "#...."],
    ["..#..", "#####", "..#..", "..#..", "..#..", ".#...", "#...."], ["#....", "#..##", "###..", "#....", "#....", "#...#", ".###."],
    [".....", "#####", "....#", "....#", "...#.", "..#..", "##..."], ["..#..", "#####", "..#..", "#.#.#", "#.#.#", "..#..", "..#.."],
    [".###.", "....#", ".###.", "....#", ".....", ".###.", "....#"], ["..#..", "..#..", ".#...", ".#..#", "#...#", "#####", "....#"],
    [".#...", "#####", ".#..#", "..#..", "..#..", "..#..", "..#.."], [".###.", ".....", "#####", "....#", "...#.", "..#..", "##..."],
    ["#...#", "#...#", "#...#", "....#", "...#.", "..#..", ".#..."], ["#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"],
    [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."], ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    [".###.", "#...#", "....#", "..##.", ".#...", "#....", "#####"], [".###.", "#...#", "....#", "..##.", "....#", "#...#", ".###."],
    ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."], ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
    [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."], [".....", ".....", "#####", ".....", "#####", ".....", "....."],
    [".....", "..#..", "#.#.#", ".###.", "#.#.#", "..#..", "....."], ["..#..", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
]
DOT = 2                                                   # px dibujados por punto del glifo
GPAD = 4                                                  # margen para el brillo de la punta


def rain_strip(glyphs):
    """glyphs: [(bitmap, espejado, color, alfa)] de arriba (cola) a abajo (punta). Tira RGBA a S x con brillo en la punta."""
    n_ = len(glyphs)
    Wp, Hp = 5 * DOT + 2 * GPAD, int(n_ * STEP_Y * S) + 2 * GPAD
    a_ = np.zeros((Hp, Wp, 4))
    head = np.zeros((Hp, Wp))
    for j_, (bm, mir, col, al) in enumerate(glyphs):
        y0_ = GPAD + int(round(j_ * STEP_Y * S))
        for r_, row in enumerate(bm):
            row = row[::-1] if mir else row
            for c_, ch_ in enumerate(row):
                if ch_ == "#":
                    ys_, xs_ = y0_ + r_ * DOT, GPAD + c_ * DOT
                    a_[ys_:ys_ + DOT, xs_:xs_ + DOT, :3] = col
                    a_[ys_:ys_ + DOT, xs_:xs_ + DOT, 3] = al * 255
                    if j_ == n_ - 1:
                        head[ys_:ys_ + DOT, xs_:xs_ + DOT] = 1
    halo = np.asarray(Image.fromarray((head * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(2.2)), float) / 255
    glow_a = np.clip(halo * 1.6, 0, 1) * .55 * 255
    m_ = glow_a > a_[..., 3]                              # el halo va por detrás del glifo
    a_[m_, :3] = (120, 255, 150)
    a_[m_, 3] = glow_a[m_]
    return Image.fromarray(np.clip(a_, 0, 255).astype(np.uint8), "RGBA")


GRADE = "keep"
rain2 = []
for cx_ in range(-12, W + 12, 5):
    n = rrng.randint(9, 18)
    dur = rrng.uniform(1.6, 3.6)
    dl = -rrng.uniform(0, dur)
    k = nid("mr")
    span_ = (n * STEP_Y) + H + 80
    css.append(f"@keyframes {k}{{from{{transform:translateY({-n * STEP_Y - 40}px)}}to{{transform:translateY({H + 40}px)}}}}")
    glyphs = []
    for j in range(n):                                   # j = 0 arriba (cola) ... n-1 abajo (punta)
        ch = rrng.choice(RAIN_GLYPHS)
        mir = rrng.random() < .5                         # algunos espejados, como en la película
        t_ = j / max(1, n - 1)
        if j == n - 1:
            col, op = (230, 255, 233), 1.0
        elif j == n - 2:
            col, op = (141, 255, 166), .95
        else:
            col, op = (34, 197, 90), .12 + .75 * t_ ** 1.4
        glyphs.append((KATA[(RAIN_GLYPHS.index(ch) * 7 + j) % len(KATA)], mir, col, op))
    strip = rain_strip(glyphs)
    rain2.append(f'<g style="animation:{k} {dur:.2f}s {dl:.2f}s infinite linear">'
                 f'{image(strip, cx_ - .17 - GPAD / S, -.3 - GPAD / S)}</g>')
body.append(f'<g opacity="0" style="animation:rainvis {T}s infinite linear">{"".join(rain2)}</g>')

GRADE = "hero"
HERO_START = len(body)
body.append(f'<ellipse cx="{fnum(CLX + hero_w(cl[0]) / 2)}" cy="{FEET}" rx="8" ry="1.6" fill="#000" opacity=".22"/>')
_steps = np.linspace(ARMS0, ARMS1, len(cl_back) + 1)
cl_seq = [((F0, ARMS0), cl_idle)] + [((a_, b_), im_) for a_, b_, im_ in zip(_steps, _steps[1:], cl_back[:-1])] \
    + [((_steps[-2], T), cl_back[-1])]
cl_seq[-2] = ((cl_seq[-2][0][0], _steps[-2]), cl_seq[-2][1])
body.append(protagonist(cl, cl_idle, CLX, cyc_c, idle_seq=cl_seq))

# ------------------------------------------------ Lucas se queda de pie, distraído con la mujer de rojo
# Camina junto a Claude; al verla venir de frente se frena (queda quieto en el mundo, así que la cámara,
# que sigue a Claude, lo deja atrás); cuando ella pasa se da vuelta y la sigue con la mirada hasta que se
# vuelve agente y todo se funde a negro. La vuelta termina ahí y empieza de nuevo con los dos juntos.
T_STOP = 17.2 + SHIFT                                            # se frena
T_TURN = APPEAR + (LUX + 10 + NEAR_SPEED * 0) / 1 * 0    # (se recalcula abajo)
# instante en que ella lo pasa: su x = WX0 + WV (t - APPEAR); la de él = LUX + NEAR_SPEED (t - T_STOP)
T_TURN = (LUX - WX0 + WV * APPEAR - NEAR_SPEED * T_STOP) / (WV - NEAR_SPEED)
LAG = NEAR_SPEED * (F0 - T_STOP)                         # cuánto queda atrás al congelarse
lu_stand_l = hero("neo", PH, 0.0, .04)                   # parado mirándola venir
lu_stand_r = hero("neo", PH, 0.0, .04, facing_right=True)   # se da vuelta y la sigue con la mirada
GAP = 7                                                  # distancia final entre los dos (px)
TARGET = CLX + hero_w(cl_idle) + GAP - LUX   # borde izq. de Lucas al llegar
TARGET = TARGET - LUX * 0                                # (desplazamiento relativo a LUX)
D_APPROACH = TARGET - (LUX + LAG) + LUX - LUX            # (negativo: camina hacia la izquierda)
D_APPROACH = (CLX + hero_w(cl_idle) + GAP) - (LUX + LAG)
A_ap, cyc_ap = gait_params(PH, abs(D_APPROACH) / (L_ARRIVE - L_TURN - .2), cadence=1.0, amax=.5)
lu_approach = hero_frames(lambda ph, a: hero("neo", PH, ph, a), A_ap)
css.append(f"@keyframes lucx{{0%,{pct(T_STOP):.3f}%{{transform:translateX(0)}}{pct(F0):.3f}%,{pct(L_TURN + .2):.3f}%"
           f"{{transform:translateX({LAG:.2f}px)}}{pct(L_ARRIVE):.3f}%,100%{{transform:translateX({LAG + D_APPROACH:.2f}px)}}}}")
css.append(f"@keyframes lwalk{{0%,{pct(T_STOP) - .001:.3f}%{{opacity:1}}{pct(T_STOP):.3f}%,100%{{opacity:0}}}}")
lstand_l = window(T_STOP, T_TURN)
lstand_r = window(T_TURN, L_TURN)
lapproach = window(L_TURN, L_ARRIVE)
lface = window(L_ARRIVE, T)


def frames_svg(frames, cyc, delay=0.0):
    return "".join(f'<g opacity="{1 if i == 0 else 0}" style="animation:hw{i} {cyc:.3f}s {delay:.3f}s infinite steps(1)">'
                   f'{himage(f, LUX)}</g>' for i, f in enumerate(frames))


lucas_svg = (f'<ellipse cx="{fnum(LUX + hero_w(lu[0]) / 2)}" cy="{FEET}" rx="8" ry="1.6" fill="#000" opacity=".22"/>'
             f'<g style="animation:lwalk {T}s infinite linear">{frames_svg(lu, cyc_p, -cyc_p * .4)}</g>'
             f'<g opacity="0" style="{lstand_l}">{himage(lu_stand_l, LUX)}</g>'
             f'<g opacity="0" style="{lstand_r}">{himage(lu_stand_r, LUX)}</g>'
             f'<g opacity="0" style="{lapproach}">{frames_svg(lu_approach, cyc_ap)}</g>'
             f'<g opacity="0" style="{lface}">{himage(lu_stand_l, LUX)}</g>'
             )
body.append(f'<g style="animation:lucx {T}s infinite linear">{lucas_svg}</g>')
body[HERO_START:] = [f'<g opacity="0" style="animation:heroio {T}s infinite linear">{"".join(body[HERO_START:])}</g>']

# ============================================================ cámara más cerca
scene_svg = "".join(body)
body = [f'<g transform="translate({W / 2} {HORIZON - CAM_DY}) scale({ZOOM}) translate({-W / 2} {-HORIZON})">{scene_svg}</g>']

# ============================================================ viñeta, franjas y tinte verde
defs.append('<radialGradient id="vig" cx=".5" cy=".5" r=".75"><stop offset=".55" stop-color="#000" stop-opacity="0"/>'
            '<stop offset="1" stop-color="#000" stop-opacity=".68"/></radialGradient>')
body.append(rect(0, 0, W, H, "#1e4a36", ' opacity=".08"'))
body.append(rect(0, 0, W, H, "url(#vig)"))
body.append(rect(0, 0, W, 6, "#000") + rect(0, H - 6, W, 6, "#000"))

# imágenes repetidas (las dos copias de cada tramo): se definen una vez y se reutilizan
_all = "".join(body); _n = {}
for m_ in re.finditer(r"<image [^>]*/>", _all):
    _n[m_.group(0)] = _n.get(m_.group(0), 0) + 1
_ids = {t_: f"i{j_}" for j_, t_ in enumerate(t_ for t_, c_ in _n.items() if c_ > 1)}
defs += [f'<image id="{id_}"{t_[6:]}' for t_, id_ in _ids.items()]
body = [re.sub(r"<image [^>]*/>", lambda m_: f'<use href="#{_ids[m_.group(0)]}"/>' if m_.group(0) in _ids else m_.group(0), b_) for b_ in body]
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{OUT_W}" height="{OUT_H}" '
       f'shape-rendering="crispEdges"><defs>{"".join(defs)}</defs><style>{"".join(css + WHEEL_CSS)}</style>'
       f'{rect(0, 0, W, H, "#05060c")}{"".join(body)}</svg>')
out = ROOT / "assets" / "lucas-himelfarb-construct.svg"
out.write_text(svg)
print(f"{out} ({len(svg) // 1024} KB)")
