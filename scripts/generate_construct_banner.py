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


def facade(u, v, hb, base, aw, det, bid, kind="shop", corner_edge=False, width=None):
    """Fachada de un barrio de Nueva York de los 2000, a escala real, común a toda la ciudad.

    u: posición horizontal sobre la cara, v: altura sobre el piso, hb: altura del edificio.
    Cada edificio (bid) elige material y detalles con un hash estable: piedra caliza clara (la mayoría),
    ladrillo rojo/marrón u ocre con hiladas, o hierro fundido estilo SoHo. Planta baja de comercio
    (cartel sin letras, vidriera, puerta, toldo) o de hall (marquesina, puerta iluminada, número).
    Pisos con ventanas de guillotina, dinteles, alféizares, cortinas, aires acondicionados de ventana,
    molduras, escaleras de incendio en los de ladrillo y cornisa con dentículos.
    """
    hsh = stable_hash(bid)
    mat = ["stone", "stone", "stone", "brick", "brick", "tan", "iron"][hsh % 7]
    det = np.asarray(det, float)
    det = det if det.ndim == 3 else np.broadcast_to(det, u.shape)[..., None]
    if mat == "brick":
        base = np.array(BRICKS[hsh % 3], float) * (np.asarray(base, float).mean() / 200)
    elif mat == "tan":
        base = np.array(BRICKS[3 + hsh % 2], float) * (np.asarray(base, float).mean() / 200)
    elif mat == "iron":
        base = np.array([214, 208, 192], float) * (np.asarray(base, float).mean() / 200)
    base = np.asarray(base, float)
    c = np.broadcast_to(base, u.shape + (3,)).copy()
    trim = np.array([212, 208, 198]) * (base.mean() / 190) if mat in ("brick", "tan") else base * 1.1
    up = v >= G_FLOOR
    d = hb - v
    rr = (v - G_FLOOR) % FLOOR_H                               # altura dentro del piso
    fl = np.floor((v - G_FLOOR) / FLOOR_H)
    bx = u % BAY
    bay = np.floor(u / BAY)
    # material
    if mat in ("brick", "tan"):
        course = (v % 2.6) < .55
        joint = ((u + (np.floor(v / 2.6) % 2) * 3) % 6) < .5
        c = np.where(((course | joint) & up)[..., None], c * (1 - det * .25) + det * .25 * 205, c)
        c = c + (((np.floor(u / 6) * 7 + np.floor(v / 2.6) * 3) % 5)[..., None] - 2) * 2.5 * det   # ladrillos desparejos
    elif mat == "iron":
        col_ = up & (bx < 2.4)                                # columnas de hierro entre ventanales
        c = np.where(col_[..., None], c * .9, c)
    c = np.where((up & (rr < 1.2))[..., None], c * (1 - det) + trim * .94 * det, c)                 # moldura de piso
    # ventanas
    w0, w1 = (3.0, 15.0) if mat == "iron" else (4.5, 13.5)
    h0, h1 = 6.0, (22.0 if mat == "iron" else 20.0)
    win = up & (bx >= w0) & (bx < w1) & (rr >= h0) & (rr < h1) & (d > 10)
    wid = (fl * 31 + bay * 17 + hsh) % 23
    glass = np.zeros(u.shape + (3,)) + (44, 54, 60)
    glass = glass + ((rr - h0) / (h1 - h0))[..., None] * -10 + ((bx - w0) < 2)[..., None] * 14   # reflejo
    curtain = (wid % 5 == 1) & (rr > (h0 + h1) / 2)
    glass = np.where(curtain[..., None], [196, 186, 164], glass)
    blinds = (wid % 7 == 3) & ((rr % 1.5) < .6)
    glass = np.where(blinds[..., None], [176, 176, 170], glass)
    lit = wid == 11
    glass = np.where(lit[..., None], [206, 196, 150], glass)
    sash = (np.abs(rr - (h0 + h1) / 2) < .55) | ((bx - w0) < .6) | ((w1 - bx) < .6)            # marco de guillotina
    glass = np.where(sash[..., None], [222, 222, 214], glass)
    c = np.where(win[..., None], c * (1 - det) + glass * det, c)
    lint = up & (bx >= w0 - 1) & (bx < w1 + 1) & (rr >= h1) & (rr < h1 + 2.2) & (d > 10)
    sill = up & (bx >= w0 - 1.2) & (bx < w1 + 1.2) & (rr >= h0 - 1.6) & (rr < h0) & (d > 10)
    c = np.where((lint | sill)[..., None], c * (1 - det) + trim * det, c)
    # volumen: la ventana está hundida (sombra del dintel y de la jamba) y las salientes arrojan sombra
    deep = win & ((rr > h1 - 2.0) | (bx < w0 + 1.1))
    c = np.where(deep[..., None], c * (1 - .5 * det), c)
    c = np.where((win & (rr < h0 + .7))[..., None], c * (1 - .25 * det) + 40 * det, c)
    lit_ = (lint & (rr >= h1 + 1.6)) | (sill & (rr >= h0 - .5))
    c = np.where(lit_[..., None], c + 16 * det, c)
    drop = up & (d > 10) & (bx >= w0 - .6) & (bx < w1 + 1.8) & (rr >= h0 - 3.0) & (rr < h0 - 1.6)
    c = np.where(drop[..., None], c * (1 - .3 * det), c)
    stain = up & (d > 10) & (bx >= w0 + 1) & (bx < w1 - 1) & (rr >= 1.2) & (rr < h0 - 3.0) & (((bx * 2.3 + wid) % 3.1) < 1.3)
    c = np.where(stain[..., None], c * (1 - .1 * det), c)
    c = np.where((up & (rr >= FLOOR_H - 1.2) & ~win)[..., None], c * (1 - .26 * det), c)          # bajo la moldura de piso
    pier = up & ((bx < 1.0) | (bx >= BAY - 1.6)) & (d > 5)                                        # pilastras entre vanos
    c = np.where((pier & (bx < 1.0))[..., None], c * (1 + .07 * det), c)
    c = np.where((pier & (bx >= BAY - 1.6) & (bx < BAY - .8))[..., None], c * (1 - .16 * det), c)
    ac = win & (wid % 6 == 2) & (bx >= w0 + 1.5) & (bx < w1 - 1.5) & (rr < h0 + 4)                 # aire acondicionado
    c = np.where(ac[..., None], c * (1 - det) + np.array([150, 152, 150]) * det, c)
    c = np.where((ac & ((bx % 1.2) < .4))[..., None], c - 26 * det, c)
    # escaleras de incendio (ladrillo), dos vanos por edificio y por cada 4 vanos en las caras largas
    if mat in ("brick", "tan"):
        fe_b = np.floor(u / (BAY * 4)) * BAY * 4 + BAY
        t_ = u - fe_b
        in_fe = up & (t_ >= 0) & (t_ < 2 * BAY) & (d > 14) & (v > G_FLOOR + 4)
        plat = in_fe & (rr >= 3) & (rr < 4.4)
        rail = in_fe & (((rr >= 11) & (rr < 11.8)) | (((t_ % 2.2) < .5) & (rr >= 4.4) & (rr < 11)))
        lad = in_fe & (np.abs((rr - 4) - (t_ - 4) * (FLOOR_H / 24)) < .9) & (t_ > 4) & (t_ < 28)
        fe = plat | rail | lad
        c = np.where(fe[..., None], c * (1 - det * .9) + np.array([28, 30, 32]) * det * .9, c)
    # planta baja
    gf = v < G_FLOOR
    e = u % 40
    if kind == "lobby":
        ston = np.array([206, 202, 192]) * (base.mean() / 190 if mat == "stone" else 1)
        c = np.where(gf[..., None], c * (1 - det) + ston * det, c)
        c = np.where((gf & ((v % 4) < .7))[..., None], c - 14 * det, c)                             # sillares
        door = gf & (e > 13) & (e < 27) & (v < 19)
        dc = np.where(((e > 14) & (e < 26) & (v < 18))[..., None], [214, 196, 140], [36, 40, 38])
        dc = np.where(((np.abs(e - 20) < .5) & (v < 18))[..., None], [90, 80, 60], dc)
        c = np.where(door[..., None], c * (1 - det) + dc * det, c)
        tran = gf & (e > 14) & (e < 26) & (v >= 19.5) & (v < 23)                                     # banderola
        c = np.where(tran[..., None], c * (1 - det) + np.array([196, 186, 140]) * det, c)
        can = gf & (e > 9) & (e < 31) & (v >= 24) & (v < 27.5)                                       # marquesina
        c = np.where(can[..., None], c * (1 - det) + np.array(CANOPY[hsh % 4]) * det, c)
        num = gf & (e > 30) & (e < 33) & (v > 12) & (v < 15)                                         # número
        c = np.where(num[..., None], c * (1 - det) + np.array([226, 210, 150]) * det, c)
    else:
        sign = gf & (v >= 24) & (v < 31)                                                             # marquesina de cartel
        sc = np.array(CANOPY[(hsh // 3) % 4]) + 10
        c = np.where(sign[..., None], c * (1 - det) + sc * det, c)
        glyph = sign & (v >= 26) & (v < 29) & (e > 6) & (e < 34) & (((e * 1.7 + hsh) % 3.4) < 1.6)   # (sin letras legibles)
        c = np.where(glyph[..., None], c * (1 - det) + np.array([226, 220, 196]) * det, c)
        frame = gf & (v < 24)
        fc = np.where(((v > 2) & (v < 22.5) & (e > 2) & (e < 38))[..., None], [64, 86, 80], [40, 46, 44])
        fc = np.where(((v > 2) & (v < 22.5) & ((e % 9) < .7) & (e > 2) & (e < 38))[..., None], [40, 46, 44], fc)
        fc = np.where(((e > 16) & (e < 24) & (v < 20))[..., None], [30, 36, 34], fc)                # puerta
        fc = np.where(((v > 12) & (v < 21) & (e > 4) & (e < 15) & ((u * 3 + v) % 7 < 1.2))[..., None], [190, 196, 180], fc)  # reflejo
        c = np.where(frame[..., None], c * (1 - det) + fc * det, c)
        if aw is not None:
            band = gf & (v >= 18) & (v < 24) & (e > 1) & (e < 39)
            stripe = (np.floor(u / 3) % 2)[..., None]
            c = np.where(band[..., None], c * (1 - det) + (np.asarray(aw) * (.85 + .3 * stripe)) * det, c)
    # cornisa con dentículos
    cor = (d < 5) & (d >= 0)
    c = np.where(cor[..., None], c * (1 - det) + trim * 1.08 * det, c)
    c = np.where((cor & (d > 1.5) & (d < 2.8) & ((u % 2.4) < 1.1))[..., None], c - 30 * det, c)
    if kind == "billboard_led":
        c = led_frame(c, u, v, det)
    elif kind.startswith("billboard"):
        design = {"billboard_soda": 0, "billboard_rabbit": 1, "billboard_fashion": 2}.get(kind, hsh % 3)
        c = billboard(c, u, v, det, design, width)
    elif kind == "grand":
        c = grand_entrance(c, u, v, det, base, width)
    if corner_edge:
        c = np.where((u < 1.2)[..., None], c + 14, c)   # arista de la esquina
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
    """Entrada monumental Beaux-Arts: columnas acanaladas, entablamento, puerta en arco de bronce."""
    W_ = width if width else 40.0
    u_ = u if width else u % 40
    uc = W_ / 2
    stone = np.array([226, 222, 210], float)                    # siempre piedra clara
    zone = v < 60
    sc = np.broadcast_to(stone, u.shape + (3,)).copy()
    sc = np.where((((v % 6) < .6) | ((((u_ + (np.floor(v / 6) % 2) * 5) % 10) < .5)))[..., None], sc - 14, sc)
    steps = v < 3.4
    sc = np.where(steps[..., None], stone * (1 - .06 * np.floor(v))[..., None] + ((v % 1.15) < .35)[..., None] * -30, sc)
    DW = 9.0
    du = u_ - uc
    # puerta en arco
    arch_r = np.hypot(du, v - 30)
    opening = ((np.abs(du) < DW) & (v >= 3.4) & (v < 30)) | ((arch_r < DW) & (v >= 30))
    ring = ((np.abs(du) < DW + 2) & (v >= 3.4) & (v < 30) & ~opening) | ((arch_r < DW + 2) & (arch_r >= DW) & (v >= 30))
    sc = np.where(ring[..., None], stone + 18, sc)
    sc = np.where(((np.abs(du) < 1.6) & (arch_r >= DW - .5) & (arch_r < DW + 2.6) & (v > 36))[..., None], stone + 30, sc)  # clave
    bronze = np.zeros(u.shape + (3,)) + (146, 104, 50)
    panel = ((((v - 3.4) % 8.6) > 1.6) & (((v - 3.4) % 8.6) < 7.2)) & (np.abs(du) > 1.4) & (np.abs(du) < DW - 1.4)
    bronze = np.where(panel[..., None], [112, 78, 38], bronze)
    bronze = np.where((np.abs(du) < .5)[..., None], [70, 50, 26], bronze)
    bronze = np.where(((np.abs(du) > .6) & (np.abs(du) < 1.8) & (v > 14) & (v < 18))[..., None], [236, 200, 96], bronze)  # manijas
    fan = (v >= 26) & opening
    ang = np.arctan2(v - 30, du)
    fanc = np.where(((((ang / np.pi) * 9) % 1) < .18)[..., None] | ((arch_r < 2.4) & (v >= 30))[..., None],
                    [90, 70, 40], [226, 204, 140])
    fanc = np.where((np.abs(v - 26.5) < .6)[..., None], [90, 70, 40], fanc)
    door_c = np.where(fan[..., None], fanc, bronze)
    sc = np.where(opening[..., None], door_c, sc)
    # profundidad: la puerta está hundida y las columnas arrojan sombra sobre el muro
    sc = np.where((opening & ((du < -DW + 1.8) | (arch_r > DW - 1.8) & (v >= 30)))[..., None], sc * .55, sc)
    sc = np.where((opening & (np.abs(du) < DW) & (v < 26) & (v > 23.6))[..., None], sc * .6, sc)
    for off in (DW + 7, DW + 19):
        for sgn_ in (-1, 1):
            q_ = u_ - (uc + sgn_ * off)
            sc = np.where(((q_ > 2) & (q_ < 5) & (v >= 3.4) & (v < 50))[..., None], sc * .74, sc)
    sc = np.where(((v >= 46.4) & (v < 50) & ~opening)[..., None], sc * .8, sc)
    # columnas acanaladas con base y capitel
    for off in (DW + 7, DW + 19):
        for sgn_ in (-1, 1):
            cx_ = uc + sgn_ * off
            if cx_ < 3 or cx_ > W_ - 3:
                continue
            dx_ = u_ - cx_
            shaft = (np.abs(dx_) < 2.6) & (v >= 5.4) & (v < 46)
            col_c = np.where((((dx_ + 2.6) % 1.3) < .4)[..., None], stone - 26, stone + 10)
            col_c = col_c + (dx_ < -1.2)[..., None] * 14 - (dx_ > 1.4)[..., None] * 22                  # volumen
            sc = np.where(shaft[..., None], col_c, sc)
            sc = np.where(((np.abs(dx_) < 3.6) & (v >= 3.4) & (v < 5.4))[..., None], stone + 6, sc)       # base
            sc = np.where(((np.abs(dx_) < 3.8) & (v >= 46) & (v < 50))[..., None], stone + 20, sc)       # capitel
            sc = np.where(((np.abs(np.abs(dx_) - 3) < .7) & (v >= 47) & (v < 49))[..., None], stone - 40, sc)  # volutas
    # faroles a los lados de la puerta
    for sgn_ in (-1, 1):
        lx_ = uc + sgn_ * (DW + 3.6)
        lam = (np.abs(u_ - lx_) < 1.3) & (v >= 22) & (v < 27)
        sc = np.where(lam[..., None], [236, 210, 140], sc)
        sc = np.where(((np.abs(u_ - lx_) < 1.6) & ((np.abs(v - 21.6) < .5) | (np.abs(v - 27.3) < .5)))[..., None], [30, 30, 32], sc)
    # entablamento: arquitrabe, friso con triglifos y cornisa con dentículos
    sc = np.where(((v >= 50) & (v < 52))[..., None], stone + 14, sc)
    sc = np.where(((v >= 52) & (v < 56) & ((u_ % 5) < 1.2))[..., None], stone - 24, sc)
    sc = np.where(((v >= 54.4) & (v < 56))[..., None], sc * .68, sc)                     # sombra de la cornisa
    sc = np.where(((v >= 56) & (v < 58.5))[..., None], stone + 24, sc)
    sc = np.where(((v >= 56.6) & (v < 57.6) & ((u_ % 2.2) < 1))[..., None], stone - 30, sc)
    return np.where(zone[..., None], c * (1 - det) + sc * det, c)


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


def _band(mask, base, stops, y0, y1):
    """Pinta una máscara con bandas horizontales de luz (reflejos de chapa). stops: [(y 0..1, factor)]."""
    ys = np.clip((np.arange(mask.shape[0]) - y0) / max(1, y1 - y0), 0, 1)
    k = np.interp(ys, [p for p, _ in stops], [v for _, v in stops])
    k = np.round(k * 14) / 14                                                # escalones: sigue siendo pixel art
    return np.clip(np.array(base, float)[None, None] * k[:, None, None], 0, 255)


VEH_RATIO = {"sedan": .31, "taxi": .31, "police": .31, "van": .42, "bus": .27}
VEH_WHEELS = {"bus": ([(.16, .87), (.74, .87)], .12), "van": ([(.165, .83), (.82, .83)], .165)}   # (centros, radio / alto)
CAR_WHEELS = ([(.19, .79), (.8, .79)], .195)
SPOKES, SPIN_N = 5, 6                                    # cuadros para girar un rayo (72°); después se repite
WHEEL_CSS = []                                           # aparte de css: no altera los desfasajes ligados a len(css)


def draw_rim(d, cx, cy, r, ang=0.0):
    """Llanta de cinco rayos girada `ang` radianes."""
    disc = lambda k, c: d.ellipse([cx - r * k, cy - r * k, cx + r * k, cy + r * k], fill=c)
    disc(.66, (146, 152, 152)); disc(.56, (44, 48, 50))
    for i_ in range(SPOKES):
        a_ = i_ * 2 * np.pi / SPOKES - np.pi / 2 + ang
        limb(d, (cx, cy), (cx + np.cos(a_) * r * .56, cy + np.sin(a_) * r * .56), r * .26, r * .2, (150, 156, 156))
    disc(.2, (96, 102, 104)); disc(.09, (30, 32, 34))


def spinning_wheels(im, length, kind, speed, x, y, flip=False, res=S):
    """Llantas animadas para superponer a un vehículo `im` (de vehicle_side) ubicado en (x, y).
    speed: px/s respecto del asfalto; define la vuelta para que la rueda no patine."""
    VSr = VS * res
    ratio = VEH_RATIO[kind]
    L, Hh = length * VSr, length * ratio * VSr
    top_pad = int(Hh * (.14 if kind in ("taxi", "police") else .02))
    wheels, rk = VEH_WHEELS.get(kind, CAR_WHEELS)
    r = Hh * rk
    dur = (2 * np.pi / SPOKES) * (r / VSr) / abs(speed)  # tiempo en avanzar un rayo
    out = ""
    for i in range(SPIN_N):
        big = Image.new("RGBA", (int(L), int(Hh) + top_pad + VSr * 2), (0, 0, 0, 0)); d = ImageDraw.Draw(big)
        for wx, wy in wheels:                            # el sprite mira a la izquierda: avanza girando antihorario
            draw_rim(d, wx * L, wy * Hh + top_pad, r, -i / SPIN_N * 2 * np.pi / SPOKES)
        fr = _finish(big, im.width, im.height)
        if flip:
            fr = fr.transpose(Image.FLIP_LEFT_RIGHT)
        cells = "".join(image(fr.crop((a, 0, b, fr.height)), x + a / res, y) for a, b in
                        ((0, fr.width // 2), (fr.width // 2, fr.width)))      # una imagen chica por rueda
        out += f'<g opacity="{1 if i == 0 else 0}" style="animation:sp{i} {dur:.4f}s infinite steps(1)">{cells}</g>'
    return out


for i_ in range(SPIN_N):
    a0_, a1_ = i_ / SPIN_N * 100, (i_ + 1) / SPIN_N * 100
    WHEEL_CSS.append(f"@keyframes sp{i_}{{0%,100%{{opacity:0}}{a0_:.2f}%,{a1_ - .01:.2f}%{{opacity:1}}{min(a1_, 99.995):.3f}%{{opacity:0}}}}"
                     if i_ else f"@keyframes sp0{{0%,{a1_ - .01:.2f}%{{opacity:1}}{a1_:.2f}%,100%{{opacity:0}}}}")


def vehicle_side(length, body, kind="sedan", res=S):
    """Vehículo de perfil mirando a la izquierda. Altura con proporción real (auto ~1.45 m x 4.6 m)."""
    VSr = VS * res                                      # supermuestreo sobre la resolución final
    ratio = VEH_RATIO[kind]
    L, Hh = length * VSr, length * ratio * VSr
    top_pad = int(Hh * (.14 if kind in ("taxi", "police") else .02))
    size = (int(L), int(Hh) + top_pad + VSr * 2)
    im = Image.new("RGBA", size, (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    P = lambda pts: [(x * L, y * Hh + top_pad) for x, y in pts]
    box = lambda x0, y0, x1, y1, c: d.rectangle([x0 * L, y0 * Hh + top_pad, x1 * L, y1 * Hh + top_pad], fill=c)
    thin = max(1, int(VSr * .34))                       # ~1 px final (S x)
    ln = lambda pts, c, w=1: d.line(P(pts), fill=c, width=int(thin * w))

    def fill(pts, base, stops, y0, y1):
        """Polígono con bandas de luz verticales."""
        nonlocal im, d
        m = Image.new("L", size, 0); ImageDraw.Draw(m).polygon(P(pts), fill=255)
        col = _band(np.asarray(m), base, stops, y0 * Hh + top_pad, y1 * Hh + top_pad)
        lay = Image.fromarray(np.broadcast_to(col, (size[1], size[0], 3)).astype(np.uint8), "RGB")
        im.paste(lay, (0, 0), m); d = ImageDraw.Draw(im)

    GLASS = (58, 72, 78)
    GL = [(0, 1.55), (.3, 1.15), (.42, .62), (1, .42)]   # cielo reflejado arriba, interior oscuro abajo
    d.ellipse([L * .02, Hh + top_pad - Hh * .06, L * .98, Hh + top_pad + Hh * .05], fill=(0, 0, 0, 120))   # sombra en el piso
    if kind == "bus":                                   # colectivo urbano
        white, blue, tint = (222, 226, 222), (38, 66, 116), (30, 38, 42)
        d.rounded_rectangle([0, top_pad, L - 1, Hh * .88 + top_pad], radius=Hh * .1, fill=white)
        fill([(.004, .1), (.996, .1), (1, .86), (0, .86)], white, [(0, 1.04), (.55, .96), (.72, .84), (1, .62)], .1, .86)
        ln([(.03, .035), (.97, .035)], (246, 248, 244), 2)
        ln([(.01, .1), (.99, .1)], (150, 156, 154))
        d.rounded_rectangle(P([(.64, -.02), (.9, .04)])[0] + P([(.9, .04)])[0], radius=VSr, fill=(168, 174, 172))   # A/A
        for gx_ in np.arange(.66, .89, .012):
            ln([(gx_, -.005), (gx_, .03)], (112, 118, 118))
        fill([(.004, .2), (.05, .12), (.05, .56), (.004, .6)], GLASS, GL, .12, .6)                      # parabrisas
        box(.012, .045, .1, .098, (22, 22, 20))                                                          # cartel de destino
        for lx_ in np.arange(.016, .096, .008):
            box(lx_, .06, lx_ + .004, .085, (224, 150, 62))
        fill([(.12, .14), (.94, .14), (.94, .5), (.12, .5)], GLASS, GL, .14, .5)                        # ventanas corridas
        prs = random.Random(int(length))
        for wx_ in np.arange(.135, .93, .0285):                                                          # pasajeros a contraluz
            if prs.random() < .5 and not .49 < wx_ < .57:
                y_ = .3 + prs.uniform(-.02, .03)
                d.ellipse(P([(wx_, y_)])[0] + P([(wx_ + .0135, y_ + .085)])[0], fill=(16, 20, 22))
                d.polygon(P([(wx_ - .005, .5), (wx_ + .001, y_ + .1), (wx_ + .013, y_ + .1), (wx_ + .019, .5)]), fill=(16, 20, 22))
        for wx_ in np.arange(.2, .94, .085):
            box(wx_ - .0022, .14, wx_ + .0022, .5, (20, 24, 26))
            ln([(wx_ - .083, .225), (wx_ - .003, .225)], (74, 88, 92))                                   # ventilete
            ln([(wx_ - .05, .4), (wx_ - .03, .16)], (104, 122, 126))
        for dx0, dx1 in ((.055, .115), (.5, .56)):                                                       # puertas
            box(dx0, .13, dx1, .84, (52, 58, 60))
            for a_ in (dx0 + .004, (dx0 + dx1) / 2 + .002):
                fill([(a_, .16), (a_ + .024, .16), (a_ + .024, .78), (a_, .78)], GLASS, GL, .16, .78)
            ln([((dx0 + dx1) / 2, .13), ((dx0 + dx1) / 2, .84)], (150, 156, 156))
        for x0_, x1_ in ((0, .055), (.115, .5), (.56, 1)):                                               # franja, cortada en las puertas
            box(x0_, .565, x1_, .625, blue)
            box(x0_, .635, x1_, .647, (112, 130, 156))
        for sx_ in np.arange(.2, .95, .085):                                                             # paneles remachados
            if not .49 < sx_ < .57:
                ln([(sx_, .66), (sx_, .82)], (128, 134, 132))
        box(.905, .68, .985, .8, (70, 76, 76))                                                           # rejilla del motor
        for gy_ in np.arange(.69, .8, .02):
            ln([(.908, gy_), (.982, gy_)], (30, 34, 34))
        ln([(.0, .3), (-.01, .3)], (30, 30, 30), 2)
        box(0, .7, .024, .77, (240, 236, 206)); box(.978, .56, 1, .68, (150, 32, 34))
        box(0, .82, 1, .88, (40, 44, 44))
    else:
        van = kind == "van"
        if van:
            shell = [(0, .58), (.008, .47), (.03, .43), (.15, .35), (.255, .075), (.285, .03), (.96, .02), (.99, .05), (1, .12),
                     (1, .76), (.985, .84), (.015, .84), (0, .77)]
            glasses = [[(.215, .335), (.292, .085), (.375, .08), (.375, .335)], [(.39, .08), (.545, .08), (.545, .335), (.39, .335)],
                       [(.565, .08), (.745, .08), (.745, .335), (.565, .335)], [(.765, .08), (.945, .08), (.955, .1), (.96, .335), (.765, .335)]]
            shield = [(.165, .34), (.262, .085), (.28, .085), (.198, .34)]
            belt, sill, seams, handles = .36, .84, (.2, .382, .555, .755), (.345, .405)
        else:
            shell = [(0, .61), (.004, .51), (.02, .455), (.1, .42), (.27, .385), (.325, .355), (.425, .085), (.47, .04), (.56, .025),
                     (.65, .035), (.705, .075), (.795, .325), (.835, .36), (.95, .38), (.992, .42), (1, .5), (1, .7), (.985, .79),
                     (.015, .79), (0, .73)]
            glasses = [[(.37, .35), (.443, .115), (.472, .085), (.552, .075), (.552, .345)],
                       [(.57, .075), (.65, .085), (.668, .1), (.712, .34), (.57, .345)], [(.688, .12), (.7, .125), (.765, .335), (.73, .34)]]
            shield = [(.335, .35), (.428, .1), (.44, .105), (.36, .35)]
            belt, sill, seams, handles = .37, .79, (.335, .56, .725), (.515, .685)
        # chapa: techo claro, reflejo bajo la cintura, quiebre a media puerta y zócalo en sombra
        fill(shell, body, [(0, 1.3), (.08, 1.12), (.42, 1.0), (.47, 1.38), (.53, 1.12), (.66, .98), (.68, .74), (.84, .62), (1, .4)], .02, sill)
        up = [p for p in shell if p[1] < belt + .1 and p[0] not in (0, 1)]
        ln([(x, y + .012) for x, y in up], _shade(body, 1.55), 1.2)                                       # canto con luz de cielo
        fill(shield, GLASS, [(0, 1.7), (1, .8)], .08, belt)
        for g_ in glasses:
            d.polygon(P([(x + (.004 if x < np.mean([q[0] for q in g_]) else -.004) * -1, y + (.012 if y > .2 else -.012)) for x, y in g_]),
                      fill=(18, 21, 23))                                                                   # burlete
            fill(g_, GLASS, GL, .075, belt)
        for hx in ((.43, .62) if not van else (.31, .47, .65)):                                            # apoyacabezas y conductor
            d.rounded_rectangle(P([(hx + .06, .2)])[0] + P([(hx + .09, .34)])[0], radius=VSr, fill=(18, 22, 24))
        hx = .455 if not van else .325
        d.ellipse(P([(hx, .15)])[0] + P([(hx + .032, .27)])[0], fill=(14, 17, 19))
        d.polygon(P([(hx - .012, .345), (hx + .002, .265), (hx + .04, .265), (hx + .055, .345)]), fill=(14, 17, 19))
        for g_ in glasses[:3]:                                                                             # reflejo diagonal
            x_ = g_[-1][0] - .03
            ln([(x_ - .035, .315), (x_ - .01, .13)], (118, 138, 142), 1.3)
        ln([(.03 if not van else .02, .475), (.985, .43 if not van else .44)], _shade(body, 1.5))         # nervio lateral
        ln([(.03, .6), (.975, .6)], (30, 32, 34), 2.2); ln([(.03, .585), (.975, .585)], _shade(body, 1.3))   # bagueta
        for dx in seams:
            ln([(dx, belt), (dx, sill - .04)], _shade(body, .36)); ln([(dx + .004, belt + .02), (dx + .004, .57)], _shade(body, 1.25))
        for hx in handles:
            box(hx, .455, hx + .03, .485, _shade(body, .45)); box(hx, .45, hx + .03, .46, _shade(body, 1.6))
        d.polygon(P([(.335, .37), (.34, .3), (.365, .3), (.37, .37)] if not van else [(.19, .36), (.195, .25), (.222, .25), (.225, .36)]),
                  fill=_shade(body, .55))                                                                   # espejo
        if not van:
            ln([(.105, .435), (.32, .4)], _shade(body, .5)); ln([(.8, .385), (.95, .4)], _shade(body, .5))   # capó y baúl
            ln([(.9, .53), (.93, .53)], _shade(body, .6))
        # frente y cola: óptica, giro, paragolpes con goma, patente
        box(0, .645, .055, .76, (52, 56, 58)); box(.945, .645, 1, .76, (52, 56, 58))
        ln([(0, .66), (.055, .66)], (126, 132, 132)); ln([(.945, .66), (1, .66)], (126, 132, 132))
        box(.002, .49, .04, .56, (30, 32, 34)); box(.002, .5, .028, .55, (242, 238, 212)); box(.03, .5, .043, .55, (196, 124, 48))
        box(.962, .45, 1, .56, (40, 16, 18)); box(.968, .46, 1, .52, (168, 34, 38)); box(.968, .53, 1, .55, (196, 190, 178))
        if kind == "police":                                                                               # puertas blancas, barral, defensa
            fill([(.339, .385), (.722, .37), (.722, .74), (.339, .74)], (214, 218, 214),
                 [(0, 1.0), (.2, 1.08), (.5, .96), (.58, .8), (1, .6)], .37, .74)
            ln([(.56, .37), (.56, .74)], (84, 90, 92)); ln([(.339, .6), (.722, .6)], (92, 98, 100), 1.5)
            for hx in handles:
                box(hx, .455, hx + .03, .485, (70, 76, 78))
            box(-.0, .56, .012, .78, (22, 24, 26)); box(.012, .6, .03, .625, (22, 24, 26)); box(.012, .72, .03, .745, (22, 24, 26))
            ln([(.87, .37), (.885, -.1)], (40, 44, 46))                                                    # antena
            d.ellipse(P([(.345, .3)])[0] + P([(.365, .37)])[0], fill=(150, 158, 158))                    # busca
            d.rounded_rectangle([L * .465, top_pad - Hh * .085, L * .635, top_pad + Hh * .012], radius=VSr, fill=(26, 28, 32))
            d.rectangle([L * .472, top_pad - Hh * .07, L * .545, top_pad - Hh * .015], fill=(112, 30, 36))
            d.rectangle([L * .555, top_pad - Hh * .07, L * .628, top_pad - Hh * .015], fill=(34, 54, 116))
            for x_ in (.49, .6):
                d.rectangle([L * x_, top_pad + Hh * .0, L * (x_ + .012), top_pad + Hh * .035], fill=(26, 28, 32))
        if kind == "taxi":
            d.rounded_rectangle([L * .51, top_pad - Hh * .1, L * .59, top_pad + Hh * .03], radius=VSr, fill=(40, 40, 38))
            d.rectangle([L * .518, top_pad - Hh * .08, L * .582, top_pad + Hh * .0], fill=(236, 226, 180))
            for x_ in np.arange(.345, .72, .02):                                                           # damero
                box(x_, .5, x_ + .01, .525, (30, 30, 30)); box(x_ + .01, .525, x_ + .02, .55, (30, 30, 30))
    wheels, rk = VEH_WHEELS.get(kind, CAR_WHEELS)
    r = Hh * rk
    for wx, wy in wheels:                                                                                   # ruedas
        cx, cy = wx * L, wy * Hh + top_pad
        disc = lambda k, c: d.ellipse([cx - r * k, cy - r * k, cx + r * k, cy + r * k], fill=c)
        if kind != "bus":
            d.pieslice([cx - r * 1.28, cy - r * 1.28, cx + r * 1.28, cy + r * 1.28], 180, 360, fill=_shade(body, 1.2))   # labio
        d.pieslice([cx - r * 1.19, cy - r * 1.19, cx + r * 1.19, cy + r * 1.19], 178, 362, fill=(10, 11, 12))
        disc(1, (20, 21, 22)); disc(.9, (32, 34, 35)); disc(.7, (14, 15, 16))
        draw_rim(d, cx, cy, r)
    return _finish(im, int(im.width / VS), int(im.height / VS))


def vehicle_end(width, body, rear=False, res=S):
    """Auto visto de frente (faros) o de atrás (luces rojas). Alto/ancho reales (~1.45 m / 1.8 m)."""
    VSr = VS * res
    Wp, Hp = width * VSr, width * .82 * VSr
    im = Image.new("RGBA", (int(Wp), int(Hp)), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    P = lambda pts: [(x * Wp, y * Hp) for x, y in pts]
    hi, mid, lo = _shade(body, 1.2), body, _shade(body, .72)
    d.ellipse(P([(.0, .9), (1, 1.0)])[0] + P([(1, 1.0)])[0], fill=(0, 0, 0, 120))                        # sombra
    for tx in (.06, .76):                                                                                  # cubiertas
        d.rectangle(P([(tx, .78), (tx + .18, .99)])[0] + P([(tx + .18, .99)])[0], fill=(14, 14, 16))
    d.polygon(P([(.16, .02), (.84, .02), (.95, .44), (.05, .44)]), fill=lo)                               # cabina
    d.polygon(P([(.2, .07), (.8, .07), (.89, .41), (.11, .41)]), fill=(52, 66, 72) if not rear else (40, 50, 56))
    d.line(P([(.3, .1), (.42, .38)]), fill=(140, 160, 160), width=VSr)                                      # reflejo
    d.rounded_rectangle(P([(.01, .42), (.99, .86)])[0] + P([(.99, .86)])[0], radius=VSr * 2, fill=mid)    # carrocería
    d.line(P([(.03, .46), (.97, .46)]), fill=hi, width=VSr)
    d.rectangle(P([(-.03, .36), (.04, .44)])[0] + P([(.04, .44)])[0], fill=lo)                            # espejos
    d.rectangle(P([(.96, .36), (1.03, .44)])[0] + P([(1.03, .44)])[0], fill=lo)
    lamp = (220, 30, 40) if rear else (252, 246, 210)
    d.rectangle(P([(.05, .52), (.24, .62)])[0] + P([(.24, .62)])[0], fill=lamp)                            # faros / luces
    d.rectangle(P([(.76, .52), (.95, .62)])[0] + P([(.95, .62)])[0], fill=lamp)
    if not rear:
        d.rectangle(P([(.3, .52), (.7, .66)])[0] + P([(.7, .66)])[0], fill=(30, 34, 34))                  # parrilla
        for gx in (.36, .44, .52, .6):
            d.line(P([(gx, .54), (gx, .64)]), fill=(70, 74, 74), width=max(1, VSr // 2))
    else:
        d.rectangle(P([(.28, .5), (.72, .6)])[0] + P([(.72, .6)])[0], fill=lo)                            # baúl
    d.rectangle(P([(.38, .7), (.62, .78)])[0] + P([(.62, .78)])[0], fill=(226, 226, 210))                  # patente
    d.rectangle(P([(.0, .78), (1, .86)])[0] + P([(1, .86)])[0], fill=(40, 42, 44))                         # paragolpes
    return _finish(im, int(Wp / VS), int(Hp / VS))


VEH_COLS = [(150, 36, 40), (52, 72, 110), (196, 194, 184), (36, 40, 44), (80, 98, 72), (120, 120, 124), (96, 60, 44)]


# fachada cercana + vereda: un tile de 320 px que se repite y se desplaza (dibujado a S x)
near = np.zeros((H * S, TW * S, 4))
AVE_TOP = 74                                                          # base de los edificios (vereda de enfrente)


def sl(a, b):
    """Tramo lógico [a, b) como slice de píxeles dibujados."""
    return slice(int(round(a * S)), int(round(b * S)))


def centers(a, b):
    """Centros (en coordenadas lógicas) de los píxeles dibujados del tramo [a, b)."""
    return a + (np.arange(int(round((b - a) * S))) + .5) / S


class SDraw:
    """ImageDraw sobre un lienzo a S x con las coordenadas de píxel lógico de antes:
    rect/ellipse con extremos inclusivos (como PIL a 1x) y líneas de un píxel lógico de grueso."""

    def __init__(self, im):
        self.d = ImageDraw.Draw(im)

    def rect(self, xy, fill):
        x0, y0, x1, y1 = xy
        self.d.rectangle([x0 * S, y0 * S, (x1 + 1) * S - 1, (y1 + 1) * S - 1], fill=fill)

    def ellipse(self, xy, fill):
        x0, y0, x1, y1 = xy
        self.d.ellipse([x0 * S, y0 * S, (x1 + 1) * S - 1, (y1 + 1) * S - 1], fill=fill)

    def hline(self, x0, x1, y, fill):
        self.rect([x0, y, x1, y], fill)

    def point(self, xy, fill):
        self.rect([xy[0], xy[1], xy[0], xy[1]], fill)


JOINT = max(1, S * 2 // 3)                                            # grosor de las juntas entre edificios
x = 0
# piedra caliza clara, como los monumentos de Washington DC
KIND_OVERRIDE = {0: "grand", 1: "billboard_led", 5: "grand", 7: "billboard_rabbit"}   # índices de edificios de frente
FRONT_PAL = [(206, 204, 196), (196, 196, 190), (216, 213, 204), (188, 190, 184), (224, 221, 212), (200, 198, 188)]
AWN = [(52, 104, 74), (128, 120, 92), (70, 80, 76), (120, 60, 56)]
blds = []                                                             # (x, ancho, techo, color, toldo, tipo)
fi = 0


def front_building(x, bw, c, top, kind, aw, fi):
    xe = min(TW, x + bw)
    yy_, xx_ = np.meshgrid(centers(0, AVE_TOP), centers(x, xe), indexing="ij")
    u_f = xx_ - x if kind == "grand" or kind.startswith("billboard") else xx_ - x - (bw % 40) / 2
    face = facade(u_f, AVE_TOP - yy_, AVE_TOP - top, c, aw, 1.0, ("f", fi), kind, width=bw)
    near[sl(0, AVE_TOP), sl(x, xe), :3] = face
    near[sl(0, AVE_TOP), sl(x, xe), 3] = 255
    x0_ = int(round(x * S)); x1_ = int(round(xe * S))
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
            for o_, cc in ((1, (6, 14, 12)), (0, c)):
                d.rectangle([x + px_ * k + o_, y + py_ * k + o_, x + px_ * k + k - 1 + o_, y + py_ * k + k - 1 + o_], fill=cc)
    X = int(26 * uf)
    tx("FOLLOW", X, int(6 * uf), 2, (150, 196, 164)); tx("THE WHITE", X, int(12 * uf), 2, (240, 244, 234)); tx("RABBIT", X, int(18 * uf), 2, (240, 244, 234))
    return np.asarray(out, float)


_rb = blds[7]                                            # el cartel del conejo, dentro del marco de billboard()
_ra = rabbit_art(int(round((_rb[1] - 9) * S)), 26 * S)
near[sl(AVE_TOP - G_FLOOR - 4.6 - 26, AVE_TOP - G_FLOOR - 4.6), int(round((_rb[0] + 4.5) * S)):int(round((_rb[0] + 4.5) * S)) + _ra.shape[1], :3] = _ra

# ============================================================ locales a la calle
# Cada local es un volumen: pilastras, zócalo, vidriera hundida con interior en perspectiva, entrada
# retirada, toldo con caída y cartel. Se dibujan supersampleados y se pegan sobre la planta baja.
SK = 4                                                   # supermuestreo sobre S
SHOP_H = 32.0                                            # alto de la planta baja (unidades)


class Shop:
    """Lienzo de un local: x desde su borde izquierdo, v = altura sobre la vereda."""

    def __init__(self, w, seed):
        self.w, self.k, self.r = w, S * SK, random.Random(seed)
        self.im = Image.new("RGBA", (int(round(w * S)) * SK, int(SHOP_H * S) * SK), (0, 0, 0, 255))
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
        for s, xc, v, c, k, sh in self.texts:             # k = 1: letra chica de 3x5; k = 2: cartel de 5x7
            pts, tw_, th_ = (list(mini_px(s, 0, 0)), len(s) * 4 - 1, 5) if k == 1 else (*sign_px(s), 7)
            x0 = int(round(xc * S - tw_ * k / 2)); y0 = int(round((SHOP_H - v) * S)) - th_ * k
            for off, col in ((1, sh), (0, c)):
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
    # cabina telefónica
    s.glow(8.4, 12, 13, (120, 230, 160), 120)
    s.poly([(2.6, 0), (15.6, 0), (15.6, .7), (2.6, .7)], (30, 34, 34))
    s.box(3, .5, 14, 22.4, (32, 40, 40)); s.grad(4, 1.4, 13, 19, (196, 240, 204), (74, 124, 98))
    s.box(3, 19, 14, 22.4, (28, 52, 46)); s.box(3, 22, 14, 22.6, (130, 156, 144)); s.text("PHONE", 8.6, 19.9, (214, 246, 222), 1)
    s.box(7.4, 7.4, 11.6, 14.6, (26, 30, 32)); s.box(7.4, 7.4, 7.8, 14.6, (90, 100, 100)); s.box(9.6, 11.6, 11.1, 13.8, (150, 160, 156)); s.box(9.6, 8.2, 11.1, 9.2, (90, 96, 96))
    s.box(8, 8.8, 8.8, 13.9, (10, 12, 14)); s.oval(8.4, 13.8, .7, .5, (10, 12, 14)); s.oval(8.4, 9, .7, .5, (10, 12, 14))
    s.line([(8.4, 8.6), (7.6, 6.2), (9.4, 5.4), (10.4, 7.4)], (120, 128, 126), .26)
    for x in (3, 13.4):
        s.box(x, .5, x + .6, 19, (40, 50, 50)); s.box(x, .5, x + .2, 19, (150, 172, 162))
    s.box(3, 6, 14, 6.4, (46, 58, 56)); s.poly([(4.2, 1.6), (6, 1.6), (9.6, 18.8), (7.8, 18.8)], (236, 252, 242, 50))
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
cv = Image.new("RGBA", (TW * S, H * S), (0, 0, 0, 0)); cd = SDraw(cv)
cd.rect([0, AVE_TOP, TW, AVE_TOP + 3], fill=(150, 158, 140, 255))      # vereda de enfrente
cd.hline(0, TW, AVE_TOP + 3, fill=(190, 196, 180, 255))                # cordón
cd.d.rectangle([0, (AVE_TOP + 3) * S, TW * S, (AVE_TOP + 3) * S], fill=(222, 226, 212, 255))  # canto iluminado del cordón
cd.rect([0, AVE_TOP + 4, TW, GROUND - 1], fill=(64, 70, 68, 255))     # calzada
for lx in range(0, TW, 12):                                            # línea divisoria
    cd.d.rectangle([lx * S, (AVE_TOP + 11) * S, (lx + 7) * S - 1, (AVE_TOP + 12) * S - 2], fill=(210, 204, 150, 255))
cd.hline(0, TW, GROUND - 1, fill=(44, 50, 48, 255))
# semáforo en la esquina
sx_ = GX + GW + 2
cd.rect([sx_, 40, sx_ + 1, GROUND], fill=(30, 36, 32, 255))
cd.d.rectangle([sx_ * S, 40 * S, sx_ * S, GROUND * S], fill=(58, 66, 60, 255))                     # brillo del poste
cd.rect([sx_ - 2, 32, sx_ + 3, 42], fill=(24, 28, 26, 255))
for k_, (yl, on) in enumerate(((33, (255, 60, 60)), (36, (60, 50, 30)), (39, (30, 60, 40)))):     # luces redondas con visera
    cd.d.rectangle([(sx_ - 1) * S, yl * S, (sx_ + 3) * S - 1, yl * S], fill=(12, 14, 12, 255))
    cd.d.ellipse([(sx_ - 1) * S, yl * S + 1, (sx_ + 3) * S - 1, (yl + 3) * S - 1], fill=on + (255,))
    if k_ == 0:
        cd.d.point(((sx_ - 1) * S + 2, yl * S + 3), fill=(255, 190, 180, 255))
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
    R_, C_ = rows * S, cols * S
    py, px = np.meshgrid((np.arange(R_ * SS) + .5) / (S * SS), GX + (np.arange(C_ * SS) + .5) / (S * SS), indexing="ij")
    dx, dy = px - VPX, py - VPY
    adx = np.abs(dx)
    sgn = np.where(dx < 0, -1, 1)
    best = np.full(px.shape, np.inf)
    rgb = np.zeros(px.shape + (3,))
    hit = np.zeros(px.shape, bool)

    def put(mask, z, color):
        m = mask & (z < best)
        best[m] = z[m]
        rgb[m] = color[m] if color.ndim == 3 else color
        hit[m] = True

    with np.errstate(divide="ignore", invalid="ignore"):
        # piso: calzada, cordón, vereda
        zg = np.where(dy > 1e-6, F * HC / dy, np.inf)
        X = adx * zg / F
        g = np.zeros(px.shape + (3,)) + (64, 70, 68)
        g[X > WR] = (190, 196, 180)
        g[X > WR + 1.2] = (150, 158, 140)
        dash = (X < 1.4) & ((zg % 50) < 24) & (zg > Z0 + 8)
        g[dash] = (210, 204, 150)
        far_xw = (zg >= 86) & (zg < Z0 - .5) & zebra(sgn * X)                                    # senda de enfrente
        g[far_xw] = (226, 228, 214)
        stop_far = (zg >= 105.5) & (zg < 108.5) & (X < WR - .3)                              # línea de detención (ambos carriles)
        g[stop_far] = (236, 238, 228)
        g[(X <= WR) & (X > WR - 1.5)] -= 10                   # sombra del cordón
        put(np.isfinite(zg), zg, g)

        for side, x0, z0, z1, hb, col, bid, aw, kind in boxes:
            on = sgn == side
            light = 1.08 if side < 0 else .74                 # una vereda al sol, la otra a la sombra
            # fachada a la calle (plano X = x0)
            zf = F * x0 / adx
            hf = HC - dy * zf / F                             # altura sobre el piso
            mf = on & (zf >= z0) & (zf < z1) & (hf >= 0) & (hf <= hb)
            if mf.any():
                u, v = zf - z0, hf
                det = np.exp(-(zf - Z0) / 900)[..., None]     # el detalle se esfuma con la distancia
                c = facade(u, v, hb, col * light, aw, det, bid, kind, corner_edge=(z0 == Z0))
                put(mf, zf, c)
            # cara de frente (plano z = z0, mira a la cámara)
            xf = adx * z0 / F
            hz = HC - dy * z0 / F
            mz = on & (xf >= x0) & (xf <= x0 + 80) & (hz >= 0) & (hz <= hb)
            if mz.any():
                u, v = xf - x0, hz
                det = np.exp(-(z0 - Z0) / 900)
                c = facade(u, v, hb, col * (.9 if side < 0 else .84), aw, det, bid, kind, corner_edge=True)
                put(mz, np.full(px.shape, z0, float), c)
            # techo (visible solo en edificios más bajos que la cámara)
            if hb < HC:
                zr = np.where(dy > 1e-6, F * (HC - hb) / dy, np.inf)
                xr = adx * zr / F
                mr = on & (zr >= z0) & (zr < z1) & (xr >= x0) & (xr <= x0 + 80)
                if mr.any():
                    c = np.broadcast_to(col * 1.14, px.shape + (3,)).copy()
                    c = np.where(((xr - x0) < 1.6)[..., None], c + 22, c)                  # parapeto
                    c = np.where(((((zr - z0) % 40) < 6) & ((xr - x0) > 18) & ((xr - x0) < 30))[..., None], c * .7, c)  # tanques
                    put(mr, zr, c)

    t = 1 - np.exp(-np.clip(best - Z0, 0, None) / 1100)
    haze = np.array([196, 210, 186], float)
    fine = np.clip(rgb * (1 - t[..., None]) + haze * t[..., None], 0, 255)
    sky_bg = np.repeat(np.repeat(far_rgb[:R_, GX * S:(GX + GW) * S], SS, 0), SS, 1)   # lo que se ve detrás: el cielo
    fine = np.where(hit[..., None], fine, sky_bg)
    out = np.zeros((R_, C_, 4))
    out[..., :3] = fine.reshape(R_, SS, C_, SS, 3).mean((1, 3))
    out[..., 3] = (hit.reshape(R_, SS, C_, SS).mean((1, 3)) > 0) * 255
    return out, 0


corr, cy0 = street_corridor()
# fila de autos esperando el semáforo (carril de mano contraria, vistos de frente con los faros prendidos)
QW = 15                                                  # ancho de un auto a la distancia z0
for zq, colq in sorted([(112, VEH_COLS[2]), (150, VEH_COLS[1]), (198, VEH_COLS[0]), (262, VEH_COLS[5])], reverse=True):
    car = vehicle_end(max(4, QW * Z0 / zq), colq)
    ca = np.asarray(car, dtype=float).copy()
    qx = int(round((VPX + F * (-WR * .5) / zq - GX) * S - car.width / 2))
    qy = int(round((VPY + F * HC / zq - cy0) * S - car.height))
    t_h = 1 - np.exp(-(zq - Z0) / 1100)
    ca[..., :3] = ca[..., :3] * (1 - t_h) + np.array([196, 210, 186]) * t_h
    ys_q, xs_q = np.nonzero(ca[..., 3] > 0)
    ty_, tx_ = ys_q + qy, xs_q + qx
    ok_ = (ty_ >= 0) & (ty_ < corr.shape[0]) & (tx_ >= 0) & (tx_ < corr.shape[1])
    corr[ty_[ok_], tx_[ok_], :3] = ca[ys_q[ok_], xs_q[ok_], :3]; corr[ty_[ok_], tx_[ok_], 3] = 255
# alumbrado público en las veredas de la calle transversal, en perspectiva
LS = 3                                                   # postes dibujados a 3x y reducidos (sin escalones)
K_L = LS * S                                             # píxeles del lienzo de postes por píxel lógico
lamp_cv = Image.new("RGBA", (corr.shape[1] * LS, corr.shape[0] * LS), (0, 0, 0, 0)); ld = ImageDraw.Draw(lamp_cv)
for zl in sorted(np.arange(118, 2600, 95), reverse=True):
    t_h = 1 - np.exp(-(zl - Z0) / 1100)
    pole = tuple(int(v) for v in np.array([44, 50, 48]) * (1 - t_h) + np.array([196, 210, 186]) * t_h) + (255,)
    head = tuple(int(v) for v in np.array([226, 230, 210]) * (1 - t_h) + np.array([196, 210, 186]) * t_h) + (255,)
    wdt = max(1, round(1.4 * Z0 / zl * K_L))
    for sd in (-1, 1):
        Xl = sd * (WR + 4)
        xb = (VPX + F * Xl / zl - GX) * K_L
        yb, yt = (VPY + F * HC / zl - cy0) * K_L, (VPY + F * (HC - 34) / zl - cy0) * K_L
        xa = (VPX + F * (Xl - sd * 7) / zl - GX) * K_L
        hw, hh = 2.2 * Z0 / zl * K_L, max(LS, 1.2 * Z0 / zl * K_L)
        ld.line([(xb, yb), (xb, yt)], fill=pole, width=wdt)
        ld.line([(xb, yt), (xa, yt)], fill=pole, width=wdt)
        ld.rectangle([min(xa, xa + sd * hw), yt, max(xa, xa + sd * hw), yt + hh], fill=head)
la = np.asarray(lamp_cv.resize((corr.shape[1], corr.shape[0]), Image.BOX), dtype=float)
lam = la[..., 3:4] / 255
lrgb = np.where(lam > 0, la[..., :3] / np.maximum(lam, 1e-6), 0)
corr[..., :3] = corr[..., :3] * (1 - lam) + lrgb * lam
corr[..., 3] = np.maximum(corr[..., 3], (lam[..., 0] > .35) * 255)
cm = corr[..., 3] > 0
reg = near[cy0 * S:cy0 * S + corr.shape[0], GX * S:GX * S + corr.shape[1]]
reg[cm, :3] = corr[cm, :3]; reg[cm, 3] = 255

# vereda neoyorquina: losas grandes de hormigón, cordón de granito, puertas de sótano de chapa,
# tapas de servicio, chicles, grietas y un hidrante. Generador aparte para no alterar el resto.
srng = np.random.default_rng(1212)
sr = random.Random(1212)
near[sl(GROUND, H), :, 3] = 255
SW_ROWS = [GROUND + 3, H]                                               # una sola fila: losas de toda la profundidad
SLAB = 30                                                               # ancho de losa (~1.5 m)
grain = srng.normal(0, 1, (H, TW))
# grano del hormigón a S x: el de siempre (manchas de un píxel lógico) más uno fino
grainS = np.repeat(np.repeat(grain, S, 0), S, 1) * .65 + np.random.default_rng(1213).normal(0, 1, (H * S, TW * S)) * .7
SW_OFF = 7                                                              # juntas alineadas: grilla, no ladrillo
crack_cv = Image.new("L", (TW * S, H * S), 0); crack_d = ImageDraw.Draw(crack_cv)
for r0, r1 in zip(SW_ROWS, SW_ROWS[1:]):
    off_ = SW_OFF
    for sx0 in range(-off_, TW, SLAB):
        base_c = np.array([186, 186, 178]) + sr.uniform(-12, 10) + np.array([sr.uniform(-3, 3), 0, sr.uniform(-4, 2)])
        x0_, x1_ = max(0, sx0), min(TW, sx0 + SLAB)
        if x1_ <= x0_:
            continue
        rs, cs = sl(r0, r1), sl(x0_, x1_)
        nr, nc = rs.stop - rs.start, cs.stop - cs.start
        blk = np.broadcast_to(base_c, (nr, nc, 3)).copy()
        blk += grainS[rs, cs, None] * 3.0                               # grano del hormigón
        vy = np.linspace(0, 1, nr)[:, None, None]
        blk *= (1.02 - .05 * vy)                                         # leve desgaste hacia el borde
        near[rs, cs, :3] = blk
        if sx0 >= 0:                                                    # junta vertical: sombra + borde claro
            j0 = sx0 * S
            near[rs, j0:j0 + 2, :3] = (100, 104, 98)
            near[rs, j0 + 2:j0 + 3, :3] = np.minimum(near[rs, j0 + 2:j0 + 3, :3] + 16, 255)
        if sr.random() < .22:                                           # grieta
            cxk, cyk = sr.uniform(x0_ + 3, max(x0_ + 4, x1_ - 3)), r0 + 1
            prev = None
            for _ in range(int((r1 - r0) * 1.4)):
                cyk += sr.uniform(.4, 1); cxk += sr.uniform(-1.1, 1.1)
                if r0 <= int(cyk) < r1 and x0_ <= int(cxk) < x1_:
                    pt = (cxk * S, cyk * S)
                    if prev is not None:
                        crack_d.line([prev, pt], fill=255, width=1)
                    prev = pt
                else:
                    prev = None
crk = np.asarray(crack_cv) > 0
near[crk, :3] = (124, 126, 120)
# cordón de granito con el borde iluminado y la cuneta en sombra
near[sl(GROUND, GROUND + 1), :, :3] = (46, 50, 48)
near[sl(GROUND + 1, GROUND + 2), :, :3] = (214, 214, 206)
near[GROUND * S + S:GROUND * S + S + 1, :, :3] = (232, 232, 224)       # arista iluminada
near[sl(GROUND + 2, GROUND + 3), :, :3] = (168, 170, 164) + grainS[sl(GROUND + 2, GROUND + 3), :, None] * 5
near[(GROUND + 3) * S - 1, :, :3] = (150, 152, 146)                    # canto del cordón contra la vereda
for gx_ in range(0, TW, 47):
    near[sl(GROUND + 1, GROUND + 3), gx_ * S:gx_ * S + 1, :3] = (120, 122, 118)
# chicles y manchas
for _ in range(90):
    gx_, gy_ = sr.randrange(0, TW), sr.randrange(GROUND + 4, H)
    oy_, ox_ = gy_ * S + (gx_ + gy_) % 2, gx_ * S + (gx_ * 7 + gy_) % 2
    near[oy_:oy_ + 2, ox_:ox_ + 2, :3] = np.array(near[oy_:oy_ + 2, ox_:ox_ + 2, :3]) * .7
SWY = centers(GROUND + 3, H)[:, None]
SWX = centers(0, TW)[None, :]
for _ in range(5):
    ox_, oy_, rw = sr.randrange(0, TW), sr.randrange(GROUND + 4, GROUND + 12), sr.randrange(4, 9)
    m_o = ((SWX - ox_ - .5) / rw) ** 2 + ((SWY - oy_ - .5) / (rw * .35)) ** 2 < 1
    near[sl(GROUND + 3, H), :, :3][m_o] *= .86


def diamond_plate(x0, y0, w, h):
    """Puerta de sótano de chapa diamantada (dos hojas), dibujada a S x."""
    yy_d, xx_d = np.meshgrid(centers(0, h), centers(0, w), indexing="ij")
    plate = np.zeros(yy_d.shape + (3,)) + (120, 124, 126)
    row_ = np.floor(yy_d / 1.2)
    ph_ = (xx_d + (row_ % 2) * 1.0) % 2.0
    stud = (np.abs(ph_ - 1.0) + np.abs((yy_d % 1.2) - .6) * 1.6) < .55           # rombos en relieve
    plate[stud] = (176, 180, 182)
    plate[stud & (yy_d % 1.2 > .6)] = (90, 94, 96)                               # sombra del relieve
    e = 1.0 / S
    plate[np.abs(xx_d - w / 2) < e * 1.1] = (70, 74, 76)                         # junta entre hojas
    plate[yy_d < e * 2] = (200, 204, 204); plate[yy_d > h - e * 2] = (60, 62, 64)
    plate[xx_d < e * 2] = (190, 194, 194); plate[xx_d > w - e * 2] = (66, 68, 70)
    for hx_ in (1.6, w - 2.4):
        for hy_ in (h / 3, 2 * h / 3):
            plate[(np.abs(xx_d - hx_) < .7) & (np.abs(yy_d - hy_) < .45)] = (50, 52, 54)   # bisagras
    near[sl(y0, y0 + h), sl(x0, x0 + w), :3] = plate


def manhole(cx_, cy_, rx, ry):
    yy_m, xx_m = np.meshgrid(centers(0, H), centers(0, TW), indexing="ij")
    m_ = ((xx_m - cx_ - .5) / rx) ** 2 + ((yy_m - cy_ - .5) / ry) ** 2
    on_ = yy_m >= GROUND + 3
    near[(m_ < 1) & on_, :3] = (88, 90, 88)
    ring = (m_ >= .72) & (m_ < 1) & on_
    near[ring, :3] = (60, 62, 60)
    near[(m_ >= .72) & (m_ < .8) & (yy_m < cy_ + .5) & on_, :3] = (120, 122, 118)    # borde iluminado
    grid_ = (m_ < .66) & ((((xx_m * .9 + yy_m * 2.2) % 1.5) < .42) | (((xx_m * .9 - yy_m * 2.2) % 1.5) < .42)) & on_
    near[grid_, :3] = (112, 114, 110)


diamond_plate(22, H - 12, 22, 9)
diamond_plate(GX + GW + 22, H - 13, 24, 10)
manhole(120, GROUND + 7, 6, 2.4)

# Intersección con una sola perspectiva: la de la calle del fondo. Cada punto del piso se ubica en
# coordenadas reales de esa calle (X a lo ancho, z en profundidad) y se proyecta igual que allá:
#   x = GC + X * (y - VPY) / HC,   z = F * HC / (y - VPY)
#  - la calzada de la calle del fondo sigue cruzando la avenida y nuestra vereda (|X| <= WR);
#  - sendas para cruzarla en la vereda de enfrente y en la nuestra: rayas a lo largo de la calle;
#  - sendas para cruzar la avenida a cada lado de la bocacalle (WR < |X| < WC): rayas a lo largo
#    de la avenida, apiladas en profundidad; la línea divisoria se corta en el cruce.
xs_all = centers(0, TW)
XW_END = H + 50                                           # fin de las rayas de nuestra senda (antes de la franja negra)
for yr in range((AVE_TOP + 4) * S, H * S):
    y_ = (yr + .5) / S                                   # centro de la fila dibujada, en coordenadas lógicas
    yi = int(np.floor(y_))                               # fila lógica
    f_ = (y_ - VPY) / HC
    Xr = (xs_all - GC) / f_                              # posición real a lo ancho de la calle del fondo
    aX = np.abs(Xr)
    z_ = F * HC / (y_ - VPY)
    road = aX <= WR
    if yi < GROUND:                                      # sobre la avenida
        if yi == AVE_TOP + 11:
            near[yr, aX < WC + 2, :3] = (64, 70, 68)     # la línea divisoria se corta en el cruce
        cross = (aX > WR + 1) & (aX < WC - 1) & ((z_ % 6) < 2.6) & (yi > AVE_TOP + 5) & (yi < GROUND - 1)
        near[yr, cross, :3] = (220, 222, 210)
        # líneas de detención a ambos lados del cruce, separadas de la senda y a lo ancho de toda la avenida
        sw_ = max(2.2, 2.6 / f_)                          # ancho suficiente para que la diagonal no se corte
        if AVE_TOP + 5 <= yi < GROUND - 1:
            stop_av = (aX > WC + 5) & (aX <= WC + 5 + sw_)
            near[yr, stop_av, :3] = (236, 238, 228)
    else:                                                # nuestra vereda: en coordenadas de suelo (escala del cordón)
        f_ = (GROUND - VPY) / HC
        Xr = (xs_all - GC) / f_
        aX = np.abs(Xr)
        road = aX <= WR
        near[yr, road, :3] = (70, 76, 74) + grainS[yr, road, None] * 2.5
        if GROUND + 2 <= yi < XW_END:
            stripe = zebra(Xr)
            near[yr, stripe, :3] = (226, 228, 214) + grainS[yr, stripe, None] * 2.5
        elif XW_END + 4 <= yi < XW_END + 6:                # línea de detención, separada y a lo ancho de la calle
            near[yr, aX < WR - .5, :3] = (236, 238, 228)
        curb = (aX > WR) & (aX <= WR + 2.6)                # cordón de la calle del fondo (ancho: no se corta en diagonal)
        near[yr, curb, :3] = (200, 202, 196) + grainS[yr, curb, None] * 3
        near[yr, (aX > WR) & (aX <= WR + .7), :3] = (150, 152, 146)   # canto hacia la calzada


def hydrant(res=S):
    """Hidrante neoyorquino: tapa en cúpula con tuerca, collar, bocas laterales con cadena, base con brida."""
    K = 4 * res
    big = Image.new("RGBA", (9 * K, 14 * K), (0, 0, 0, 0)); d = ImageDraw.Draw(big)
    R = lambda x0, y0, x1, y1, c: d.rectangle([x0 * K, y0 * K, x1 * K - 1, y1 * K - 1], fill=c)
    red, hi, sh, dk = (178, 38, 40), (226, 104, 96), (134, 26, 30), (96, 18, 22)
    R(1.2, 12.6, 7.8, 14, dk)                                            # brida de la base
    R(1.6, 12.2, 7.4, 12.8, sh)
    R(2.2, 4.8, 6.8, 12.4, red)                                          # cuerpo
    R(2.2, 4.8, 3.2, 12.4, hi)                                           # brillo (luz de la izquierda)
    R(5.8, 4.8, 6.8, 12.4, sh)
    d.ellipse([2.2 * K, 1.4 * K, 6.8 * K, 6.2 * K], fill=red)            # cúpula
    d.ellipse([2.8 * K, 1.9 * K, 4.4 * K, 3.9 * K], fill=hi)
    R(3.8, .2, 5.2, 1.8, sh)                                             # tuerca de maniobra
    R(3.8, .2, 4.2, 1.8, red)
    R(1.8, 4.4, 7.2, 5.2, sh)                                            # collar
    R(1.8, 4.4, 7.2, 4.7, red)
    for x0_ in (0, 6.8):                                                 # bocas laterales con tapa
        R(x0_, 6.6, x0_ + 2.2, 8.2, red)
        R(x0_ + (0 if x0_ == 0 else 1.6), 6.4, x0_ + (.6 if x0_ == 0 else 2.2), 8.4, sh)
    d.ellipse([3.3 * K, 6.9 * K, 5.7 * K, 9.3 * K], fill=sh)             # boca de bomberos (de frente)
    d.ellipse([3.8 * K, 7.4 * K, 5.2 * K, 8.8 * K], fill=red)
    d.line([(1.2 * K, 8.2 * K), (2.4 * K, 9.6 * K), (3.4 * K, 9.0 * K)], fill=(70, 70, 74), width=max(1, K // 3))   # cadena
    return _finish(big, 9 * res, 14 * res)


# hidrante junto al cordón (después de las sendas: queda por delante)
HX, HB = GX - 30, GROUND + 3                             # pegado al cordón
hyd = hydrant()
# (va en su propia capa, ordenada por profundidad; ver más abajo)


def lamp_post(px):
    """Poste de alumbrado sobre la vereda de enfrente: caño con brillo y brazo."""
    near[sl(30, GROUND + 2), sl(px, px + 2), :3] = (40, 48, 44); near[sl(30, GROUND + 2), sl(px, px + 2), 3] = 255
    near[sl(30, GROUND + 2), px * S + 1:px * S + 2, :3] = (70, 80, 74)                 # brillo del caño
    near[sl(30, 32), sl(px - 4, px + 6), :3] = (40, 48, 44); near[sl(30, 32), sl(px - 4, px + 6), 3] = 255
    near[30 * S:30 * S + 1, sl(px - 4, px + 6), :3] = (70, 80, 74)
    near[sl(32, 33), sl(px - 4, px - 1), :3] = (214, 218, 200); near[sl(32, 33), sl(px - 4, px - 1), 3] = 255   # luminaria


for _ in range(3):                                                      # postes / farolas
    px = random.choice([random.randrange(10, GX - 12), random.randrange(GX + GW + 8, W - 10)])
    lamp_post(px)
for px in (372, 468, 566):                                              # postes de la cuadra nueva
    lamp_post(px)


# ---------- vegetación
TREE_PAL = [(168, 184, 104), (130, 154, 80), (98, 126, 66), (70, 98, 58), (46, 70, 52), (28, 44, 40)]
BARK = [(142, 132, 114), (108, 98, 84), (74, 68, 60), (46, 42, 40)]


def street_tree(height, seed, young=True, parts=False, res=S):
    """Árbol de vereda en pixel art (estilo de referencia): copa hecha de masas de follaje con bandas de
    sombreado planas (lima arriba, verde azulado casi negro abajo) y bordes dentados de hojas; tronco
    marrón rojizo retorcido que se abre en ramas entre las masas. Dibujado a resolución final
    (height en píxeles lógicos, el raster sale a `res` x)."""
    rt = random.Random(seed)
    Ht = int(height * res)
    Wt = int(Ht * .72) | 1
    cxt = Wt / 2
    mir = -1 if rt.random() < .5 else 1
    jit = lambda v, a=.02: v + rt.uniform(-a, a)
    # masas de follaje: (cx, cy, rx, ry) en fracciones de la altura; capa 0 = atrás
    back = [(0, .27, .25, .19), (-.13, .44, .2, .14), (.13, .45, .2, .14)]
    # copa llena de plátano: muchas matas chicas repartidas en un óvalo, de arriba hacia abajo
    front = []
    for row, (cy0, half, n_) in enumerate(((.1, .07, 2), (.19, .15, 3), (.3, .21, 4), (.41, .25, 5), (.52, .25, 5), (.61, .2, 4))):
        for j_ in range(n_):
            fx = (-half + 2 * half * j_ / (n_ - 1)) + rt.uniform(-.025, .025)
            front.append((fx, cy0 + rt.uniform(-.025, .025), rt.uniform(.065, .1), rt.uniform(.05, .072)))
    CY, CR = .7, .82                                          # la copa ocupa la parte de arriba: tronco libre largo
    def place(lst):
        return [(cxt + mir * jit(x) * CR * Ht, jit(y) * CY * Ht, jit(rx, .015) * CR * Ht, jit(ry, .012) * CY * Ht)
                for x, y, rx, ry in lst]
    back, front = place(back), place(front)
    yy_, xx_ = np.mgrid[0:Ht, 0:Wt].astype(float)
    nrg = np.random.default_rng(seed)
    # ruido de hojas: grumos de ~1 píxel lógico más un grano fino (hojitas sueltas a S x)
    coarse = nrg.random((Ht // res + 2, Wt // res + 2))
    nz = np.repeat(np.repeat(coarse, res, 0), res, 1)[:Ht, :Wt] * .62 + nrg.random((Ht, Wt)) * .38

    def render(clumps, darker=0.0):
        rgba = np.zeros((Ht, Wt, 4))
        for cx_, cy_, rx_, ry_ in clumps:
            dx_, dy_ = (xx_ + .5 - cx_) / rx_, (yy_ + .5 - cy_) / ry_
            dd = dx_ ** 2 + dy_ ** 2
            edge = 1 + (nz - .5) * .95 + .1 * np.sin(np.arctan2(dy_, dx_) * 5 + cx_)   # borde dentado de hojas
            m = dd < edge
            crown = (cy_ / Ht - .24) * .9 + (cx_ - cxt) / Wt * .5                        # volumen de la copa entera
            sh = dy_ * .5 - dx_ * .18 + crown + (nz - .5) * .95 + darker               # luz arriba a la izquierda
            band = np.digitize(sh, [-.55, -.18, .18, .52, .85])
            col = np.array(TREE_PAL)[band]
            col = np.where(((dd > edge - .16) & (dy_ > .35))[..., None], TREE_PAL[5], col)   # contorno oscuro abajo
            rgba[m, :3] = col[m]
            rgba[m, 3] = 255
        return rgba

    # tronco retorcido con ramas
    tr = np.zeros((Ht, Wt, 4))
    timg = Image.new("RGBA", (Wt, Ht), (0, 0, 0, 0)); td = ImageDraw.Draw(timg)
    base_x = cxt + mir * rt.uniform(-.02, .02) * Ht
    path = [(base_x, Ht - 1), (base_x + mir * .025 * Ht, .82 * Ht), (base_x - mir * .015 * Ht, .64 * Ht),
            (cxt + mir * .015 * Ht, .44 * Ht)]
    wid = [.07 * Ht, .058 * Ht, .05 * Ht, .044 * Ht]
    for (p0, p1), (w0, w1) in zip(zip(path, path[1:]), zip(wid, wid[1:])):
        limb(td, p0, p1, w0, w1, BARK[1])
    for ex, ey, w0 in ((-.14, .42, .034), (.14, .43, .03), (.02, .3, .034), (-.07, .22, .024), (.08, .23, .022)):
        limb(td, path[-1], (cxt + mir * ex * .82 * Ht, ey * Ht), w0 * Ht, w0 * .45 * Ht, BARK[1])
    td.polygon([(base_x - .055 * Ht, Ht - 1), (base_x + .055 * Ht, Ht - 1), (base_x + .035 * Ht, Ht - .04 * Ht),
                (base_x - .035 * Ht, Ht - .04 * Ht)], fill=BARK[1])                      # raíces
    ta = np.asarray(timg, dtype=float)
    tm = ta[..., 3] > 0
    ew = max(1, round(res * .67))                                                     # ancho de los cantos
    lit_e = tm & ~np.roll(tm, ew + 1, 1)                                             # franja junto al borde izquierdo
    sh_e = tm & ~np.roll(tm, -(ew + 1), 1)                                             # franja junto al borde derecho
    edge_l = tm & ~np.roll(tm, 1, 1)
    tr[tm, :3] = BARK[1]
    tr[lit_e & ~edge_l, :3] = BARK[0]                                                  # canto iluminado
    tr[edge_l, :3] = BARK[2]                                                           # contorno
    tr[sh_e, :3] = BARK[2]                                                             # lado en sombra
    bark_n = np.repeat(np.repeat(coarse, res, 0), res, 1)[:Ht, :Wt]
    streak = tm & (bark_n < .18) & ((xx_ + yy_ * .15) % (res * 1.6) < res)              # vetas de la corteza
    tr[streak, :3] = BARK[2]
    tr[tm & (nz > .93), :3] = BARK[3]
    tr[tm, 3] = 255
    back_l = render(back, darker=.45)                                                    # masas de atrás, más oscuras
    front_l = render(front)
    to_im = lambda a_: Image.fromarray(a_.astype(np.uint8), "RGBA")
    if parts:
        flick, flick2 = np.zeros((Ht, Wt, 4)), np.zeros((Ht, Wt, 4))
        lit = (front_l[..., 3] > 0) & np.isin(front_l[..., 1], [TREE_PAL[1][1], TREE_PAL[2][1]])
        ys_, xs_ = np.nonzero(lit)
        for fl_ in (flick, flick2):                                                      # hojas que se dan vuelta
            sel = rt.sample(range(len(ys_)), min(len(ys_), Ht // 2))
            for dy_ in range(max(1, res // 2) + 1):                                     # hojitas de ~2/3 de píxel lógico
                for dx_ in range(max(1, res // 2) + 1):
                    yq, xq = np.minimum(ys_[sel] + dy_, Ht - 1), np.minimum(xs_[sel] + dx_, Wt - 1)
                    ok_ = front_l[yq, xq, 3] > 0
                    fl_[yq[ok_], xq[ok_], :3] = TREE_PAL[0]
                    fl_[yq[ok_], xq[ok_], 3] = 255
        crown = back_l.copy()
        trunk = tr
        # el tronco va entre las masas de atrás y las de adelante; para que la copa se mezca entera,
        # se devuelven tronco, copa de atrás y copa de adelante por separado
        return to_im(trunk), (to_im(back_l), to_im(front_l)), to_im(flick), to_im(flick2), (path[-1][0], path[-1][1])
    out = back_l.copy()
    m_ = tr[..., 3] > 0; out[m_] = tr[m_]
    m_ = front_l[..., 3] > 0; out[m_] = front_l[m_]
    return to_im(out)


def planter(width, seed, res=S):
    """Macetón de piedra con un arbusto (para las entradas monumentales)."""
    S4 = 4 * res
    im = Image.new("RGBA", (width * S4, int(width * 1.3) * S4), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    W4, H4 = width * S4, im.height
    d.rectangle([W4 * .1, H4 * .55, W4 * .9, H4 - 1], fill=(196, 192, 182))
    d.rectangle([W4 * .05, H4 * .52, W4 * .95, H4 * .6], fill=(214, 210, 200))
    rp = random.Random(seed)
    for _ in range(18):
        x_, y_ = rp.uniform(.15, .85) * W4, rp.uniform(.12, .5) * H4
        r_ = rp.uniform(.12, .2) * W4
        d.ellipse([x_ - r_, y_ - r_, x_ + r_, y_ + r_], fill=rp.choice([(52, 96, 52), (70, 116, 60), (90, 136, 70)]))
    return _finish(im, width * res, int(H4 / 4))


def bake(im, x0, base_y):
    """Pega un sprite (a S x) en el tile: x0 y base_y lógicos; la última fila cae en la fila lógica base_y."""
    a_ = np.asarray(im, dtype=float)
    ys_, xs_ = np.nonzero(a_[..., 3] > 0)
    ty, tx = ys_ + int(round(base_y * S + S - im.height)), (xs_ + int(round(x0 * S))) % (TW * S)
    ok = (ty >= 0) & (ty < H * S)
    near[ty[ok], tx[ok], :3] = a_[ys_[ok], xs_[ok], :3]
    near[ty[ok], tx[ok], 3] = 255


FAR_TREE_H = 66                                              # ~5 m a la distancia de la vereda de enfrente
for i_, tx_ in enumerate((330, 402, 581)):                # entre local y local, para no tapar los carteles
    t_im = street_tree(FAR_TREE_H, 50 + i_)
    bake(t_im, tx_ - lw(t_im) / 2, AVE_TOP + 2)
for bi_ in (0, 5):                                           # macetones a los lados de las entradas monumentales
    bx_, bw_ = blds[bi_][0], blds[bi_][1]
    for side_ in (-1, 1):
        pl = planter(7, 70 + bi_ * 2 + side_)
        bake(pl, bx_ + bw_ / 2 + side_ * 23 - lw(pl) / 2, AVE_TOP + 1)
OUR_TREES = (24, 458, 612)                                  # (los canteros van en la capa del árbol)

# latas de gaseosa tiradas en la vereda de la cuadra larga (en el piso, toman la perspectiva)
CANS = [(20, 101, (200, 30, 40)), (62, 104, (40, 90, 190)), (118, 99, (200, 30, 40)), (330, 103, (210, 210, 214)),
        (402, 100, (40, 140, 70)), (455, 105, (200, 30, 40)), (512, 101, (210, 210, 214)), (602, 99, (40, 90, 190))]
for cx_c, cy_c, cc in CANS:                                             # lata acostada: cilindro con brillo y tapa
    cyy, cxx = np.meshgrid(centers(cy_c, cy_c + 3), centers(cx_c, cx_c + 5), indexing="ij")
    reg_ = near[sl(cy_c, cy_c + 3), sl(cx_c, cx_c + 5), :3]
    shadow = (cyy > cy_c + 1.7) & (cxx > cx_c + .3)
    reg_[shadow] *= .72                                                 # sombra
    bodyc = (cyy < cy_c + 2) & (cxx < cx_c + 4)
    tc = (cyy - cy_c) / 2                                               # 0 arriba .. 1 abajo
    shade_ = np.clip(1.25 - np.abs(tc - .3) * 1.1, .55, 1.25)
    reg_[bodyc] = (np.array(cc)[None] * shade_[bodyc][:, None]).clip(0, 255)
    reg_[bodyc & (np.abs(tc - .22) < .1)] = np.minimum(np.array(cc) + 80, 255)    # brillo
    reg_[bodyc & ((cxx - cx_c) % 4 > 3.55)] *= .8                       # borde del fondo
    lid = (cyy < cy_c + 2) & (cxx >= cx_c + 4) & (cxx < cx_c + 4.8)
    reg_[lid] = (210, 212, 216)
    reg_[lid & (cyy > cy_c + 1.1)] = (150, 152, 156)
near_rgb = posterize(np.clip(near[..., :3], 0, 255), 236, 4)
near_full = np.dstack([near_rgb, near[..., 3]]).astype(np.uint8)
near_im = Image.fromarray(near_full, "RGBA")           # (completo, para inspección)
top_arr = near_full.copy(); top_arr[GROUND * S:, :, 3] = 0
tile = image(Image.fromarray(top_arr, "RGBA")) + image(Image.fromarray(top_arr, "RGBA"), x=-TW)
# franja de nuestra vereda (en coordenadas de suelo), que se dibuja aparte con perspectiva
band_im = Image.fromarray(near_full[GROUND * S:], "RGBA")
# fase del tile: al congelar, la senda queda justo debajo de Claude y Lucas (x ≈ 93..185)
TILE0 = 93 - GX - NEAR_SPEED * F0
body.append(f'<g style="{track(TILE0, NEAR_SPEED, TW, 0, 0)}">{tile}</g>')

# Pantalla LED de Coca-Cola (como las de Times Square): contenido animado en su propia capa
COKE_RED, WHITE_ = (230, 16, 34), (250, 250, 246)
SCRIPT = {   # letras cursivas en píxeles (alto de mayúscula 9, minúsculas 5)
    "C": ["..xxxx.", ".x....x", "x......", "x......", "x......", "x......", "x......", ".x....x", "..xxxx."],
    "o": [".xxx.", "x...x", "x...x", "x...x", ".xxx."], "c": [".xxx", "x...", "x...", "x...", ".xxx"],
    "a": [".xxx.", "x...x", "x...x", "x..xx", ".xx.x"],
    "l": ["x.", "x.", "x.", "x.", "x.", "x.", "x.", "x.", ".x"], "-": ["xxx"],
}


def wordmark(im, x0, base, col):
    d_ = ImageDraw.Draw(im)
    x = x0
    for ch in "Coca-Cola":
        g = SCRIPT[ch]
        y0 = base - len(g) + 1 if ch != "-" else base - 2
        for yy_, row in enumerate(g):
            for xx_, b in enumerate(row):
                if b == "x":
                    d_.point((x + xx_, y0 + yy_), fill=col)
        x += len(g[0]) + 1
    d_.line([(x0 + 2, base + 2), (x - 6, base + 2)], fill=col)   # subrayado con floritura
    d_.point((x - 5, base + 1), fill=col)


def ribbon(d_, wid, y_mid, col, amp=2.5, ph=0.0, th=2):
    for x in range(wid):
        y = y_mid + amp * np.sin(x / wid * 2 * np.pi * .9 + ph)
        d_.line([(x, y - th / 2), (x, y + th / 2)], fill=col)


def coke_frame(k):
    w_, h_ = LED_U1 - LED_U0, LED_V1 - LED_V0
    im = Image.new("RGB", (w_, h_), COKE_RED); d_ = ImageDraw.Draw(im)
    if k == 0:                                            # marca + cinta blanca
        wordmark(im, 2, 10, WHITE_)
        ribbon(d_, w_, 16.5, WHITE_)
    elif k in (1, 2):                                     # botella contorneada, burbujas y hielo
        ribbon(d_, w_, 19, WHITE_, amp=1.5, ph=1.5)       # la cinta va detrás de la botella
        bxc = 11                                          # centro de la botella
        widths = [3, 3, 3, 3, 3, 4, 5, 6, 7, 7, 6, 5, 5, 5, 6, 7, 7, 7, 7, 6, 6]     # silueta contorneada, fila por fila
        for yy_, wd in enumerate(widths):
            x0_ = bxc - wd // 2
            d_.line([(x0_, yy_ + 1), (x0_ + wd - 1, yy_ + 1)], fill=(64, 28, 22))
            d_.point((x0_, yy_ + 1), fill=(150, 96, 76))                             # brillo del vidrio
        d_.rectangle([bxc - 1, 0, bxc + 1, 1], fill=(206, 206, 210))                 # tapita
        d_.line([(bxc + 1, 8), (bxc + 2, 10)], fill=(220, 180, 170))                 # reflejo del vidrio
        d_.line([(bxc + 2, 15), (bxc + 2, 18)], fill=(200, 150, 140))
        for ix, iy in [(22, 13), (28, 15), (25, 9)]:                                 # hielo
            d_.rectangle([ix, iy, ix + 4, iy + 4], fill=(196, 228, 240))
            d_.line([(ix, iy), (ix + 4, iy)], fill=(250, 255, 255))
            d_.point((ix + 1, iy + 2), fill=(250, 255, 255))
        rb = random.Random(3)
        for _ in range(12):                                                         # burbujas que suben
            bxx, byy = rb.randrange(18, 54), rb.randrange(0, 18)
            d_.point((bxx, (byy - (k - 1) * 4) % 18), fill=(255, 196, 200))
    else:                                                 # invertido: rojo sobre blanco
        d_.rectangle([0, 0, w_, h_], fill=WHITE_)
        wordmark(im, 2, 10, COKE_RED)
        ribbon(d_, w_, 16.5, COKE_RED)
    return im


def led(img):
    """Cada píxel como un LED: punto brillante con separación oscura (dibujado a 4x)."""
    a = np.asarray(img, dtype=float)
    big = np.repeat(np.repeat(a, 4, 0), 4, 1)
    mask = np.zeros((4, 4)); mask[:3, :3] = 1; mask[0, 0] = mask[0, 2] = mask[2, 0] = mask[2, 2] = .8
    m = np.tile(mask, (a.shape[0], a.shape[1]))[..., None]
    out = big * (.3 + .8 * m)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


led_b = next(b for i_, b in enumerate(blds) if i_ == 1)
lx0, ly0 = led_b[0] + LED_U0, AVE_TOP - LED_V1
led_w, led_h = LED_U1 - LED_U0, LED_V1 - LED_V0
frames_led = [led(coke_frame(k)) for k in range(4)]
uri = lambda im_: png_uri(im_)
LCYC = 7.5
sched = [(0, 0, 2.5), (1, 2.5, 3.75), (2, 3.75, 5.0), (3, 5.0, 7.5)]     # (cuadro, desde, hasta)
led_imgs = []
for k, t0, t1 in sched:
    kk = nid("led")
    a0, a1 = t0 / LCYC * 100, t1 / LCYC * 100
    css.append(f"@keyframes {kk}{{0%,{max(a0 - .01, 0):.2f}%{{opacity:{1 if k == 0 else 0}}}{a0:.2f}%{{opacity:1}}"
               f"{a0 + 1.2:.2f}%{{opacity:.55}}{a0 + 2.4:.2f}%,{a1 - .01:.2f}%{{opacity:1}}{a1:.2f}%,100%{{opacity:0}}}}"
               if k else f"@keyframes {kk}{{0%,{a1 - .01:.2f}%{{opacity:1}}{a1:.2f}%,100%{{opacity:0}}}}")
    led_imgs.append(f'<image x="{lx0}" y="{ly0}" width="{led_w}" height="{led_h}" preserveAspectRatio="none" '
                    f'href="{uri(frames_led[k])}" style="animation:{kk} {LCYC}s infinite steps(1)"/>')
css.append("@keyframes ledscan{0%{transform:translateY(0)}100%{transform:translateY(22px)}}")
scan = (f'<clipPath id="ledclip"><rect x="{lx0}" y="{ly0}" width="{led_w}" height="{led_h}"/></clipPath>')
defs.append(scan)
defs.append('<radialGradient id="ledg"><stop offset=".3" stop-color="#b8443c" stop-opacity=".3"/>'
            '<stop offset="1" stop-color="#b8443c" stop-opacity="0"/></radialGradient>')
glow = (f'<ellipse cx="{lx0 + led_w / 2}" cy="{ly0 + led_h / 2}" rx="{led_w * .8}" ry="{led_h * 1.2}" fill="url(#ledg)"/>')
led_layer = (f'<g style="animation:walkvis {T}s infinite linear">{glow}{"".join(led_imgs)}'
             f'<g clip-path="url(#ledclip)"><rect x="{lx0}" y="{ly0 - 3}" width="{led_w}" height="2" fill="#fff" opacity=".10" '
             f'style="animation:ledscan 2.2s infinite linear"/></g></g>'
             f'<g opacity="0" style="animation:frzvis {T}s infinite linear"><image x="{lx0}" y="{ly0}" width="{led_w}" height="{led_h}" preserveAspectRatio="none" '
             f'href="{uri(frames_led[0])}"/></g>')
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
body.append(f'<g style="{track(TILE0, NEAR_SPEED, TW, 0, 0)}">{led_layer}</g>')

# Vereda con perspectiva: cada fila del suelo se escala por f(y) = (y - horizonte) / (cordón - horizonte)
# alrededor del centro de la pantalla y se desplaza f(y) veces más rápido (paralaje). Así las juntas y
# la senda fugan hacia el centro y se abren hacia abajo, como si la vereda siguiera bajo el cuadro.
# El ciclo cierra igual: en cada fila el desplazamiento por vuelta es exactamente un tile escalado.
band_id = nid("band")
defs.append(f'<g id="{band_id}">{image(band_im, 0, 0)}{image(band_im, -TW, 0)}</g>')
band_rows = []
for r_ in range(H - GROUND):
    y_r = GROUND + r_
    f_r = (y_r + .5 - HORIZON) / (GROUND + .5 - HORIZON)
    cid = nid("br")
    defs.append(f'<clipPath id="{cid}"><rect x="-{TW}" y="{y_r}" width="{3 * TW}" height="1.02"/></clipPath>')
    band_rows.append(f'<g clip-path="url(#{cid})"><g transform="translate({W / 2 * (1 - f_r):.3f} 0) scale({f_r:.4f} 1)">'
                     f'<g style="{track(TILE0, NEAR_SPEED, TW, 0, GROUND)}"><use href="#{band_id}"/>'
                     f'<use href="#{band_id}" x="{TW}"/></g></g></g>')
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


def face_traits(look):
    """Rasgos que el look no trae (nariz, mentón, cejas, anteojos, bigote, peinado), fijos por persona.
    Salen de un hash del look: no consumen la secuencia aleatoria de la escena."""
    hsh = stable_hash(tuple(sorted((k, repr(v)) for k, v in look.items())))
    r = random.Random(hsh)
    fem = bool(look.get("female"))
    t = dict(nose=r.uniform(.8, 1.0) if fem else r.uniform(.95, 1.35), chin=r.uniform(-.06, .08),
             brow=1 if fem else r.choice([1, 2, 2]), glasses=None, style=look.get("hair_style"),
             mustache=False, iris=r.choice([(46, 30, 22), (34, 26, 22), (54, 74, 92), (64, 80, 52)]),
             lipstick=r.random() < .45)
    if not look.get("shades") and not look.get("cap") and r.random() < (.16 if fem else .22):
        t["glasses"] = r.choice([(26, 26, 30), (110, 64, 36), (168, 172, 176)])
    if not t["style"]:
        if fem:
            t["style"] = ("long" if look.get("long_hair") else "bun" if look.get("bun")
                          else "ponytail" if look.get("ponytail") else "bob")
        elif look.get("curly"):
            t["style"] = "curly"
        elif tuple(look["hair"]) == (150, 140, 130):                    # canoso
            t["style"] = r.choice(["bald", "bald", "short"])
        else:
            t["style"] = r.choice(["short", "short", "side", "side", "buzz", "curly"])
    if not fem and look.get("beard") and r.random() < .45:
        t["mustache"] = True
    return t


def head_patch(u, look, hx, hy, phase=0.0, facing=1, traits=None):
    """Cabeza de perfil con cara legible: ojo (párpado, iris, blanco), ceja, nariz, boca, oreja, mentón,
    peinado con brillo y sombra, barba, anteojos y gorras. Mira a la izquierda (facing=1) o a la derecha (-1).
    (hx, hy): centro del cráneo en el lienzo destino, u: unidad de la figura (alto / 24).
    Devuelve (parche RGBA, x0, y0) alineado a la grilla del lienzo."""
    tr = traits or face_traits(look)
    fem = bool(look.get("female"))
    skin, hair = tuple(look["skin"][:3]), tuple(look["hair"][:3])
    skin_sh, skin_dk, skin_hi = _sh(skin, .82), _sh(skin, .66), _sh(skin, 1.06, 8)
    hair_hi, hair_sh = _sh(hair, 1.4, 26), _sh(hair, .62)
    style = tr["style"]
    flow = .25 * np.sin(2 * np.pi * phase + 1)                     # vaivén del pelo largo / colita
    x0, y0 = int(np.floor(hx - 3.0 * u)), int(np.floor(hy - 2.9 * u))
    x1, y1 = int(np.ceil(hx + 3.0 * u)), int(np.ceil(hy + 4.0 * u))
    jj, ii = np.mgrid[0:y1 - y0, 0:x1 - x0]
    X = (ii + x0 + .5 - hx) / u * facing                            # + hacia la nuca, - hacia la cara
    Y = (jj + y0 + .5 - hy) / u
    out = np.zeros(X.shape + (4,))
    gx_, gy_ = ii + x0, jj + y0                                     # grilla absoluta: el grano no "camina" con la cara
    grain_ = ((gx_ * 73 + gy_ * 151 + (gx_ * gy_) % 7 * 31) % 97) / 97.0   # ruido fijo por píxel (0..1)

    def paint(mask, col):
        out[mask, :3] = col[:3]
        out[mask, 3] = 255

    def pix(xl, yl, col):                                           # un píxel en coordenadas locales (u)
        i_ = int(np.floor(hx + xl * u * facing - x0)); j_ = int(np.floor(hy + yl * u - y0))
        if 0 <= j_ < out.shape[0] and 0 <= i_ < out.shape[1]:
            out[j_, i_, :3] = col[:3]; out[j_, i_, 3] = 255

    def run(xa, xb, yl, col):                                       # tramo horizontal de un píxel de alto
        n_ = max(1, int(round(abs(xb - xa) * u)))
        for k_ in range(n_ + 1):
            pix(xa + (xb - xa) * k_ / max(1, n_), yl, col)

    # --- perfil: borde de la cara (x más adelantada) para cada altura
    n, ch = tr["nose"], tr["chin"]
    py_ = [-1.75, -1.2, -.62, -.42, -.18, .02, .40, .52, .60, .74, .86, .98, 1.18, 1.38, 1.6]
    px_ = [-1.1, -1.42, -1.52, -1.58, -1.46, -1.6, -1.6 - .3 * n, -1.55 - .27 * n, -1.56, -1.62, -1.5,
           -1.58 if fem else -1.55, -1.45, -1.5 - ch, -1.24 - ch]
    front = np.interp(Y, py_, px_)
    jaw = np.interp(X, [-1.7, -1.24 - ch, -.5, .25, .75, 1.05], [1.4, 1.6, 1.64, 1.3, .8, .45])
    if fem:
        jaw = np.interp(X, [-1.7, -1.2 - ch, -.5, .25, .75, 1.05], [1.35, 1.52, 1.52, 1.22, .8, .45])
    face = (Y >= -1.75) & (X >= front) & (X <= 1.0) & (Y <= jaw)
    skull = ((X - .05) / 1.5) ** 2 + ((Y + .12) / 1.82) ** 2 < 1
    neck = (X >= -.5) & (X <= .72) & (Y > .9) & (Y <= 1.6)
    headm = skull | face
    paint(neck, skin_sh)
    paint(neck & (X < 0), skin)
    paint(headm, skin)
    paint(neck & ~headm & (Y < np.interp(X, [-.5, .72], [1.85, 1.5])), skin_sh)   # sombra bajo la mandíbula
    paint(headm & (X < front + .3) & (Y > -1.55) & (Y < -.7), skin_hi)          # frente iluminada
    paint(headm & (X < front + .22) & (Y > .05) & (Y < .38), skin_hi)           # caballete de la nariz
    paint(headm & (Y > .5) & (Y < .64) & (X < -1.42), skin_sh)                  # sombra bajo la nariz
    paint(headm & (Y > jaw - .2) & (X > -1.0), skin_sh)                         # borde de la mandíbula
    if fem:
        paint(headm & (X > -1.2) & (X < -.75) & (Y > .22) & (Y < .55), _mix(skin, (232, 120, 120), .22))  # rubor
    # oreja
    ear = ((X - .4) / .3) ** 2 + ((Y - .12) / .44) ** 2 < 1
    paint(ear, skin_sh)
    paint(((X - .44) / .14) ** 2 + ((Y - .14) / .26) ** 2 < 1, skin_dk)
    paint(ear & (X < .22), skin)

    # --- pelo
    def hairline(pts_x, pts_y):
        return np.interp(X, pts_x, pts_y)

    HLX = [-1.8, -1.05, -.45, -.06, .12, .7, .95, 1.35]
    hair_m = np.zeros(X.shape, bool)
    tex = np.zeros(X.shape, bool)                                    # zonas de rulo (textura)
    if style in ("short", "side", "buzz", "slick", "bald"):
        rx_, ry_, cy_ = {"short": (1.62, 1.97, -.2), "side": (1.66, 2.05, -.28), "buzz": (1.55, 1.88, -.14),
                         "slick": (1.59, 1.93, -.17), "bald": (1.6, 1.94, -.16)}[style]
        E = ((X - .07) / rx_) ** 2 + ((Y - cy_) / ry_) ** 2 < 1
        top = -1.16 if style == "slick" else -1.02
        hl = hairline(HLX, [top, top - .04, -.95, -.6, -.34, -.34, .34, .95])
        hair_m = E & (Y < hl)
        hair_m |= (X > -.07) & (X < .16) & (Y >= -.45) & (Y < .28) & headm      # patilla
        if style == "bald":
            hair_m &= (X > .25) & (Y > -.95)
    elif style in ("curly", "curly_big"):
        big = style == "curly_big"
        rx_, ry_, cx_, cy_ = (2.0, 2.3, .16, -.45) if big else (1.78, 2.1, .1, -.32)
        ang = np.arctan2(Y - cy_, X - cx_)
        rr = np.sqrt(((X - cx_) / rx_) ** 2 + ((Y - cy_) / ry_) ** 2)
        E = rr < 1 + .075 * np.sin(ang * 11 + 1.3) + .04 * np.sin(ang * 23)
        hl = hairline(HLX, [-.9, -.98, -.9, -.58, -.3, -.3, .4, 1.0] if big else [-.98, -1.0, -.92, -.6, -.32, -.32, .36, .95])
        hair_m = E & (Y < hl)
        hair_m |= (X > -.07) & (X < .16) & (Y >= -.45) & (Y < .3) & headm
        if big:                                                     # mechón que cae sobre la frente
            hair_m |= (((X + 1.28) / .34) ** 2 + ((Y + .86) / .42) ** 2 < 1) & (X > front - .1)
        tex = hair_m & (np.sin((X * 1.0 + Y * .35) * 8.2) * np.sin((Y - X * .3) * 8.2) > .28)
    elif style in ("long", "bob", "ponytail", "bun"):
        E = ((X - .12) / 1.7) ** 2 + ((Y + .18) / 2.0) ** 2 < 1
        hl = hairline(HLX, [-.72, -.9, -1.02, -.66, -.36, -.36, .3, .9])   # flequillo de costado
        hair_m = E & (Y < hl)
        hair_m |= (X > -.07) & (X < .2) & (Y >= -.45) & (Y < .1) & headm
        if style == "long":
            back_x = 1.62 + .1 * np.clip(Y, 0, 3.4) + flow * np.clip(Y / 3, 0, 1)
            fall = (X > .32 + .06 * np.clip(Y, 0, 3)) & (X < back_x) & (Y > -.8) & (Y < 3.35 - .25 * (X - .3))
            hair_m |= fall
        elif style == "bob":
            hair_m |= (X > .25) & (X < 1.7) & (Y > -.8) & (Y < 1.35 - .1 * X)
        elif style == "ponytail":
            sw_ = .3 * np.sin(2 * np.pi * phase)
            p0, p1 = np.array([1.35, -1.05]), np.array([2.05 + sw_, 1.75])
            t_ = np.clip(((X - p0[0]) * (p1[0] - p0[0]) + (Y - p0[1]) * (p1[1] - p0[1])) / np.sum((p1 - p0) ** 2), 0, 1)
            dd = np.hypot(X - (p0[0] + t_ * (p1[0] - p0[0])), Y - (p0[1] + t_ * (p1[1] - p0[1])))
            tail = dd < .38 - .22 * t_
            hair_m |= tail
            tie = (dd < .42) & (t_ < .08)
        else:
            hair_m |= ((X - 1.42) / .62) ** 2 + ((Y + 1.42) / .6) ** 2 < 1
    paint(hair_m, hair)
    # brillo arriba y adelante, sombra en la nuca
    lit = hair_m & (X * .55 + Y > -2.05) & (X * .55 + Y < -1.72) & (X < .55)
    paint(lit, hair_hi)
    paint(hair_m & ((X > 1.05) | (Y > .35)) & ~lit, hair_sh)
    if style == "side":
        paint(hair_m & (np.abs(X + .25) < .09) & (Y < -1.45), hair_sh)                 # raya al costado
    if style == "slick":
        paint(hair_m & (np.abs(X * .5 + Y + 1.55) < .07), _sh(hair, 1.8, 40))          # gel
    if style == "buzz":
        paint(hair_m & (grain_ < .45), _mix(hair, skin, .3))
    if style == "bald":
        paint(headm & ~hair_m & (((X + .55) / .45) ** 2 + ((Y + 1.35) / .25) ** 2 < 1), _sh(skin, 1.12, 14))  # brillo
    if tex.any():
        paint(tex, hair_hi)
        paint(hair_m & (np.sin((X * 1.0 + Y * .35) * 8.2 + 1.6) * np.sin((Y - X * .3) * 8.2 + 1.6) > .55) & ~tex, hair_sh)
    if style == "ponytail":
        paint(tie, (200, 60, 80) if hair[0] < 150 else (60, 60, 140))
    if style == "bun":
        paint(hair_m & (((X - 1.42) / .62) ** 2 + ((Y + 1.42) / .6) ** 2 < 1) & (np.sin(X * 9 + Y * 6) > .4), hair_hi)

    # --- barba
    if look.get("beard"):
        bcol = look["beard"]
        bm = headm & (X < .62 - .5 * np.clip(Y - .75, 0, 1)) & (Y > .48) & ~((Y < .6) & (X < -1.4))
        bm |= headm & (X > -.12) & (X < .3) & (Y > -.1) & (Y <= .6)                  # une con la patilla
        if look.get("stubble"):                                                      # barba de días: sombra + puntitos
            paint(bm, _mix(skin, bcol, .34))
            paint(bm & (grain_ < .38), _mix(skin, bcol, .62))
            paint(bm & (Y > jaw - .22), _mix(skin, bcol, .55))
        else:
            paint(bm, bcol)
            paint(bm & (Y > jaw - .18), _sh(bcol, .75))
    elif tr["mustache"]:
        paint(headm & (Y > .6) & (Y < .78) & (X < -1.05), hair_sh)

    # --- rasgos (píxel a píxel: tienen que leerse a 1-2 px)
    ey = -.1
    big_face = u >= 3.6
    lash = (34, 24, 22)
    if big_face:
        pix(-1.2, ey, _mix(tr["iris"], (0, 0, 0), .35))                             # iris (de perfil, adelante)
        if u >= 4.4:
            pix(-1.2 + 1 / u, ey, (236, 232, 224))                                  # blanco del ojo
        run(-1.32, -1.2 + 1 / u, ey - 1 / u, lash)                                  # párpado / pestañas
        if fem:
            pix(-1.38, ey - 1.4 / u, lash)                                          # pestaña arqueada
        pix(-1.0, ey + 1 / u, skin_sh)                                              # ojera suave
    else:
        pix(-1.18, ey, (40, 30, 28))
    bcol_ = _mix(hair_sh, (40, 32, 28), .3) if sum(hair) > 360 else hair_sh
    run(-1.45, -.78, -.58, bcol_)                                                    # ceja
    if tr["brow"] == 2 and big_face:
        run(-1.35, -.85, -.58 - 1 / u, bcol_)
    if big_face:
        pix(-1.52, .5, skin_dk)                                                     # fosa nasal
    lip = ((176, 40, 58) if tr.get("lipstick", True) else _mix(skin, (150, 56, 64), .55)) if fem else _mix(skin, (108, 44, 44), .5)
    run(-1.52, -1.2, .86, lip)                                                       # boca
    if fem and big_face:
        run(-1.5, -1.3, .86 + 1 / u, _mix(lip, (240, 140, 150), .35))               # labio inferior
    # anteojos
    if look.get("shades"):
        fr_c = look.get("frame", (16, 16, 18))
        lens = look["shades"]
        L_ = (X > -1.66) & (X < -.74) & (Y > ey - .4) & (Y < ey + .3)
        paint(L_, lens)
        paint(L_ & (Y < ey - .22), _sh(lens, 1.6, 30) if sum(lens) > 60 else (70, 80, 90))   # reflejo arriba
        if look.get("frame_full"):                                                  # marco rectangular completo
            ring = (X > -1.74) & (X < -.66) & (Y > ey - .48) & (Y < ey + .38)
            paint(ring & ~L_, fr_c)
            paint(L_ & (X * .8 - Y > -1.05) & (X * .8 - Y < -.82), _sh(lens, 2.2, 40))  # reflejo en diagonal
        elif fr_c != lens:
            paint((X > -1.72) & (X < -.68) & (np.abs(Y - (ey - .42)) < .5 / u + .02), fr_c)  # marco superior
        run(-.68, .38, ey - .3, fr_c)                                                # patilla hasta la oreja
    elif tr["glasses"] is not None:
        gc = tr["glasses"]
        box = (X > -1.62) & (X < -.82) & (Y > ey - .36) & (Y < ey + .3)
        inner = (X > -1.62 + 1 / u) & (X < -.82 - 1 / u) & (Y > ey - .36 + 1 / u) & (Y < ey + .3 - 1 / u)
        paint(box & ~inner, gc)
        if look.get("lens_tint"):                                                   # cristales tintados
            paint(inner, _mix(skin, look["lens_tint"], .62))
            paint(inner & (Y < ey - .12), _mix(look["lens_tint"], (255, 236, 210), .45))   # reflejo arriba
        else:
            paint(inner & (Y < ey - .1), _mix(skin, (220, 236, 244), .45))
        run(-.82, .32, ey - .26, gc)
    # gorras
    if look.get("ballcap"):
        c_ = look["ballcap"]
        crown = (((X - .05) / 1.68) ** 2 + ((Y + .62) / 1.62) ** 2 < 1) & (Y < -.78)
        paint(crown, c_)
        paint(crown & (X * .5 + Y < -1.75), _sh(c_, 1.25, 10))
        paint((X < -1.05) & (X > -2.55) & (Y > -1.02) & (Y < -.74), _sh(c_, .7))       # visera
        pix(.05, -2.2, _sh(c_, .7))
    if look.get("cap"):                                                              # gorra de policía con visera
        c_ = look["cap"]
        paint((X > -1.6) & (X < 1.8) & (Y > -2.45) & (Y < -1.0), c_)
        paint((X > -1.6) & (X < 1.8) & (Y > -2.45) & (Y < -2.2), _sh(c_, 1.3, 10))
        paint((X > -1.6) & (X < 1.8) & (Y > -1.3) & (Y < -1.0), (10, 10, 12))
        paint((X < -1.2) & (X > -2.6) & (Y > -1.2) & (Y < -.85), (10, 10, 12))
        if look.get("badge"):
            paint((X > -1.0) & (X < -.4) & (Y > -2.1) & (Y < -1.5), (220, 180, 60))
    if look.get("earpiece"):                                                         # audífono con cable en rulo
        for k_ in range(int(2.3 * u) + 1):
            t_ = k_ / max(1, 2.3 * u)
            pix(.55 + .4 * t_ + .08 * np.sin(t_ * 18), .25 + 2.2 * t_, look["earpiece"])
    patch = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA")
    return patch, x0, y0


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



def figure(h, frame, look, pose="walk", phase=None, amp=None, res=S):
    """Persona de perfil mirando a la izquierda; ancla abajo-centro en (w/2, h).

    Marcha: con `phase` (0..1) dibuja un cuadro del ciclo: muslo y pantorrilla por pierna, la que avanza
    flexiona la rodilla y levanta el pie, la de apoyo queda recta y define la altura de la cadera (sube y
    baja con el paso); los brazos se balancean opuestos a las piernas. `amp` es el ángulo de cadera.
    `h` es el alto lógico: el raster sale a `res` x (alto h * res).
    """
    h = int(round(h * res))
    u = h / 24
    w = int(12 * u) + 4
    pad_ = int(2 * u) + 2                                    # margen abajo para el sube y baja
    im = Image.new("RGBA", (w, h + 1 + pad_), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    cx = w / 2
    coat, shirt, skin, hair = look["coat"], look.get("shirt", (200, 206, 196)), look["skin"], look["hair"]
    shoe = look.get("shoe", (18, 18, 18))
    pants = look.get("pants", tuple(max(0, c - 10) for c in coat))
    hip, foot = 12.5 * u, h - 1
    if phase is None:                                        # poses fijas heredadas
        phase = {0: .25, 1: 0.0}[frame] if pose == "walk" else 0.0
    A = (amp if amp is not None else .36) if pose == "walk" else .05
    legL = (foot - .6 * u) - hip
    th_l, sh_l = legL * .5, legL * .5
    legs = gait_legs(phase, legL, A)
    ext = [th_l * np.cos(t_) + sh_l * np.cos(t_ - k_) for t_, k_ in legs]
    drop = legL - max(ext)                                   # la cadera baja cuando las piernas se abren
    ankles = []
    # piernas
    fem = look.get("female")
    lgw = .75 if fem else 1.0                                            # ancho de pierna
    for i, shade in ((1, .8), (0, 1.0)):                                # pierna de atrás primero
        col = tuple(int(c * shade) for c in pants)
        t_, k_ = legs[i]
        kx, ky = cx - th_l * np.sin(t_), hip + th_l * np.cos(t_)
        ax_, ay_ = kx - sh_l * np.sin(t_ - k_), ky + sh_l * np.cos(t_ - k_)
        ankles.append(ax_)
        limb(d, (cx, hip), (kx, ky), 2.9 * lgw * u, 2.3 * lgw * u, col)          # muslo
        limb(d, (kx, ky), (ax_, ay_), 2.2 * lgw * u, 1.5 * lgw * u, col)         # pantorrilla
        fy_ = ay_ + .6 * u
        tilt = max(0.0, k_ - .3) * .8 * u                               # la punta baja al despegar
        if look.get("boots"):                                           # caña de la bota sobre la pantorrilla
            bt = tuple(int(c * shade) for c in shoe)
            bx_, by_ = kx + (ax_ - kx) * .45, ky + (ay_ - ky) * .45
            limb(d, (bx_, by_), (ax_, ay_), 2.0 * u, 1.9 * u, bt)
            d.line([(bx_ - .9 * u, by_), (bx_ + .9 * u, by_)], fill=tuple(min(255, c + 28) for c in bt), width=1)  # borde de la caña
            if look.get("laces"):
                for j_ in (.3, .6):
                    lx_, ly_ = bx_ + (ax_ - bx_) * j_, by_ + (ay_ - by_) * j_
                    d.point((lx_ - .7 * u, ly_), fill=look["laces"])
        if look.get("heels"):
            d.polygon([(ax_ - 1.3 * u, fy_ - .4 * u + tilt), (ax_ + .3 * u, fy_ - 1.1 * u), (ax_ + .5 * u, fy_ - .3 * u),
                       (ax_ - 1.3 * u, fy_ + tilt)], fill=shoe)
        else:
            d.polygon([(ax_ - 1.6 * u, fy_ - u + tilt), (ax_ + .8 * u, fy_ - u), (ax_ + .8 * u, fy_), (ax_ - 1.6 * u, fy_ + tilt)],
                      fill=shoe)
            if look.get("sole"):
                d.line([(ax_ - 1.6 * u, fy_ + tilt - .2 * u), (ax_ + .8 * u, fy_ - .2 * u)], fill=look["sole"], width=max(1, int(.4 * u)))
            if look.get("boots"):                                       # suela gruesa de bota
                d.line([(ax_ - 1.7 * u, fy_ + tilt), (ax_ + .9 * u, fy_)], fill=(70, 70, 72), width=max(1, int(.5 * u)))
    stride = abs(ankles[0] - ankles[1]) / 2
    d.rounded_rectangle([cx - 1.8 * u, hip - 1.6 * u, cx + 1.7 * u, hip + 1.3 * u], radius=max(1, int(.8 * u)),
                        fill=pants)                                     # pelvis
    # brazo lejano (detrás del torso)
    arm_far = tuple(int(c * .62) for c in coat)
    arm_pose(d, cx + .3 * u, u, legs[0][0] * ARM_GAIN, arm_far, tuple(int(c * .8) for c in skin),
             (1.6 if fem else 2.0) * u, look.get("short_sleeves"))
    # torso / abrigo
    coat_len = look.get("coat_len", 13.5) * u
    if look.get("backpack"):
        d.rounded_rectangle([cx + 1.1 * u, 4.8 * u, cx + 2.9 * u, 10.4 * u], radius=max(1, int(.6 * u)), fill=look["backpack"])
    long_coat = coat_len > 14 * u
    if fem:
        d.polygon([(cx - 1.5 * u, 4.3 * u), (cx + 1.3 * u, 4.3 * u), (cx + 1.0 * u, 8.4 * u),
                   (cx + 1.8 * u + (stride * .3 if long_coat else 0), max(11 * u, coat_len)),
                   (cx - 1.7 * u - (stride * .4 if long_coat else 0), max(11 * u, coat_len)),
                   (cx - 1.1 * u, 8.4 * u), (cx - 1.8 * u, 6.2 * u)], fill=coat)
        if coat_len < 11 * u:                                              # top corto: cadera del pantalón
            d.polygon([(cx - 1.1 * u, coat_len), (cx + 1.0 * u, coat_len), (cx + 1.6 * u, hip), (cx - 1.6 * u, hip)], fill=pants)
    else:
        d.polygon([(cx - 1.9 * u, 4.2 * u), (cx + 1.6 * u, 4.2 * u), (cx + 2.2 * u + (stride * .3 if long_coat else 0), coat_len),
                   (cx - 2.4 * u - (stride * .5 if long_coat else 0), coat_len)], fill=coat)
    if look.get("backpack"):
        d.line([(cx - .9 * u, 4.6 * u), (cx - .3 * u, 8.5 * u)], fill=tuple(int(c * .7) for c in look["backpack"]), width=1)
    if look.get("inner"):                                               # tapado abierto: se ve la prenda de abajo
        inn = look["inner"]
        d.polygon([(cx - 2.0 * u, 4.4 * u), (cx - .7 * u, 4.4 * u), (cx - .8 * u, 12.2 * u), (cx - 2.2 * u, 12.2 * u)], fill=inn)
        if look.get("ribbed"):                                          # tejido acanalado del buzo
            for yy_r in np.arange(5.2, 12, 1.1):
                d.line([(cx - 2.0 * u, yy_r * u), (cx - .8 * u, yy_r * u)], fill=tuple(int(c * .82) for c in inn), width=1)
        if look.get("vest_buttons"):
            for yy_r in (6.4, 8.2, 10.0):
                d.point((cx - 1.5 * u, yy_r * u), fill=look["vest_buttons"])
        d.line([(cx - .7 * u, 4.4 * u), (cx - .8 * u, coat_len - .5 * u)],
               fill=tuple(min(255, int(c * 1.6 + 20)) for c in coat), width=max(1, int(.5 * u)))   # solapa con brillo
    if look.get("coat_sheen"):                                          # reflejo a lo largo de la espalda
        d.line([(cx + 1.2 * u, 5.0 * u), (cx + 1.7 * u + stride * .2, coat_len - 1.5 * u)],
               fill=tuple(min(255, int(c * 1.5 + 18)) for c in coat), width=max(1, int(.5 * u)))
    if look.get("collar_up"):                                           # cuello alto del tapado
        d.polygon([(cx - .9 * u, 3.0 * u), (cx + 1.5 * u, 3.0 * u), (cx + 1.7 * u, 4.8 * u), (cx - .8 * u, 4.8 * u)], fill=coat)
        d.line([(cx - .9 * u, 3.0 * u), (cx - .8 * u, 4.8 * u)], fill=tuple(min(255, int(c * 1.6 + 20)) for c in coat), width=1)
    if look.get("turtleneck"):
        d.rectangle([cx - 1.0 * u, 3.8 * u, cx + .5 * u, 4.6 * u], fill=look["turtleneck"])
    if not look.get("inner"):
        d.polygon([(cx - 1.9 * u, 4.4 * u), (cx - 0.9 * u, 4.4 * u), (cx - 1.4 * u, 7.5 * u)], fill=shirt)   # cuello
    if look.get("tie"):
        d.line([(cx - 1.5 * u, 5 * u), (cx - 1.7 * u, 8 * u)], fill=look["tie"], width=max(1, int(u * .6)))
    # brazo cercano (opuesto a la pierna cercana); el lejano se dibujó detrás del torso
    arm = tuple(int(c * .8 + 34) for c in coat)            # un poco más claro que el abrigo: se lee el balanceo
    aw_ = (1.7 if fem else 2.1) * u
    hand_x, hand_y = arm_pose(d, cx, u, -legs[0][0] * ARM_GAIN, arm, skin, aw_, look.get("short_sleeves"))
    swing = hand_x - cx
    if look.get("bag"):
        d.line([(hand_x, hand_y), (hand_x, hand_y + 1.1 * u)], fill=tuple(int(c * .6) for c in look["bag"]), width=1)
        d.rectangle([hand_x - 1.0 * u, hand_y + 1.1 * u, hand_x + 1.0 * u, hand_y + 3.3 * u], fill=look["bag"])
    if look.get("skirt"):
        sl_ = look.get("skirt_len", 16) * u
        if look.get("pencil"):
            d.polygon([(cx - 1.6 * u, 9.6 * u), (cx + 1.7 * u, 9.6 * u), (cx + 1.5 * u, sl_), (cx - 1.4 * u, sl_)], fill=look["skirt"])
            d.line([(cx + .2 * u, 12.5 * u), (cx + .3 * u, sl_)], fill=tuple(int(c * .75) for c in look["skirt"]), width=1)  # tajo
        else:
            d.polygon([(cx - 2 * u, 9 * u), (cx + 1.8 * u, 9 * u), (cx + 2.8 * u + stride * .2, sl_), (cx - 3 * u - stride * .3, sl_)],
                      fill=look["skirt"])
    if look.get("badge"):
        d.rectangle([cx - 1.3 * u, 6 * u, cx - .6 * u, 6.8 * u], fill=look["badge"])
    if look.get("belt"):
        d.rectangle([cx - 2.1 * u, 11.6 * u, cx + 1.9 * u, 12.3 * u], fill=look["belt"])
        d.rectangle([cx - 2.1 * u, 11.6 * u, cx - 1.4 * u, 12.3 * u], fill=(200, 176, 110))   # hebilla
    # cabeza: cuello y cara de perfil (ojo, ceja, nariz, boca, oreja, peinado)
    hx, hy = cx - .3 * u, 2.2 * u
    d.rectangle([cx - .7 * u, 3.4 * u, cx + .3 * u, 4.4 * u], fill=skin)                                  # cuello
    if look.get("turtleneck"):
        d.rectangle([cx - 1.0 * u, 3.8 * u, cx + .5 * u, 4.6 * u], fill=look["turtleneck"])
    patch, px0, py0 = head_patch(u, look, hx, hy, phase=phase)
    paste_patch(im, patch, px0, py0)
    out_ = Image.new("RGBA", (w, h + 1), (0, 0, 0, 0))
    out_.paste(im.crop((0, 0, w, h + 1)), (0, int(round(drop))))
    return out_


ARM_GAIN = .55                                           # balanceo de brazos respecto de la cadera (contenido)


def arm_pose(d, sx, u, alpha, col, skin, width, short_sleeves=False):
    """Brazo desde el hombro con ángulo alpha (adelante = positivo) y codo levemente flexionado."""
    up_l, fo_l = 3.1 * u, 2.9 * u
    ex, ey = sx - up_l * np.sin(alpha), 5 * u + up_l * np.cos(alpha)
    beta = alpha + .25 + .35 * max(0.0, alpha)            # el antebrazo acompaña hacia adelante
    hx_, hy_ = ex - fo_l * np.sin(beta), ey + fo_l * np.cos(beta)
    if short_sleeves:
        limb(d, (sx, 5 * u), (ex, ey), width * 1.25, width * 1.05, col)
        limb(d, (ex, ey), (hx_, hy_), width * .95, width * .8, skin)
    else:
        limb(d, (sx, 5 * u), (ex, ey), width * 1.25, width * 1.05, col)       # brazo
        limb(d, (ex, ey), (hx_, hy_), width * 1.0, width * .85, col)          # antebrazo
    d.ellipse([hx_ - .5 * u, hy_ - .35 * u, hx_ + .45 * u, hy_ + .7 * u], fill=skin)    # mano
    d.line([(hx_ - .45 * u, hy_ + .1 * u), (hx_ - .5 * u, hy_ + .45 * u)], fill=tuple(int(c * .8) for c in skin[:3]), width=1)  # pulgar
    return hx_, hy_


def claude_figure(h, frame, pose="walk", facing_right=False, phase=None, amp=None):
    """Claude como Morpheus: abrigo largo, anteojos negros y cabeza de chispa naranja."""
    look = dict(coat=(34, 46, 38), shirt=(60, 74, 66), skin=(217, 119, 87), hair=(0, 0, 0, 0),
                pants=(40, 34, 30), coat_len=21, tie=None,
                inner=(92, 30, 40), vest_buttons=(200, 170, 90),                  # chaleco bordó
                coat_sheen=True, boots=True, shoe=(52, 34, 26))                   # tapado de cuero y botas marrones
    base = figure(h, frame, look, pose, phase=phase, amp=amp)
    u = h / 24
    pad = int(1.4 * u)                                   # espacio arriba para las puntas de la chispa
    im = Image.new("RGBA", (base.width, base.height + pad), (0, 0, 0, 0))
    im.paste(base, (0, pad))
    d = ImageDraw.Draw(im)
    w = im.width
    a_b = np.asarray(base)[..., 3] > 0
    top_row = int(np.argmax(a_b.any(1)))                 # la cabeza sube y baja con el paso
    hx, hy = w / 2 - .3 * u, 2.2 * u + pad - .3 * u + max(0, top_row - int(.2 * u))
    # borrar cabeza y dibujar chispa
    d.rectangle([hx - 3.4 * u, 0, hx + 3.4 * u, hy + 1.2 * u], fill=(0, 0, 0, 0))
    orange = (217, 119, 87, 255)
    for a in range(8):
        ang = a * np.pi / 4 + np.pi / 8
        r = 3.1 * u if a % 2 == 0 else 2.3 * u
        d.line([(hx, hy), (hx + np.cos(ang) * r, hy + np.sin(ang) * r)], fill=orange, width=max(1, int(.9 * u)))
    d.ellipse([hx - 1.2 * u, hy - 1.2 * u, hx + 1.2 * u, hy + 1.2 * u], fill=orange)
    d.ellipse([hx - 1.9 * u, hy - .75 * u, hx - .5 * u, hy + .55 * u], fill=(8, 10, 10, 255))     # lentes redondos
    d.ellipse([hx - 1.1 * u, hy - .55 * u, hx + .1 * u, hy + .45 * u], fill=(14, 16, 16, 255))
    d.point((hx - 1.5 * u, hy - .4 * u), fill=(150, 160, 160, 255))                               # reflejo
    d.line([(hx + .1 * u, hy - .2 * u), (hx + 1.4 * u, hy - .4 * u)], fill=(8, 10, 10, 255), width=1)
    if facing_right:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    return im


LUCAS = dict(coat=(30, 32, 38), shirt=(30, 34, 40), skin=(214, 168, 136), hair=(58, 40, 28), curly=True,
             shades=(40, 56, 64), frame=(178, 184, 188), beard=(150, 112, 92), pants=(12, 12, 14), coat_len=21,
             inner=(56, 58, 64), ribbed=True, turtleneck=(56, 58, 64),            # buzo gris oscuro de cuello alto
             collar_up=True, coat_sheen=True,                                       # tapado negro de cuello parado
             boots=True, shoe=(14, 14, 16), laces=(80, 80, 84))                     # borcegos negros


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
side = vehicle_side(76, TURN_COL, "taxi").transpose(Image.FLIP_LEFT_RIGHT)
rear = vehicle_end(24, TURN_COL, rear=True)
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
turn_svg = (f'<g style="animation:{ka} {T}s infinite linear">{image(side, -lw(side) / 2, -lh(side))}'
            f'{spinning_wheels(side, 76, "taxi", (x_turn - x_start) / (T_TURN - T_IN), -lw(side) / 2, -lh(side), flip=True)}</g>'
            f'<g style="animation:{kb} {T}s infinite linear">{image(rear, -lw(rear) / 2, -lh(rear))}</g>')
# va solo en la copia del tile que está en pantalla durante el giro (sin vuelta del tile en esa ventana)
assert int(tile_g(T_IN) // TW) == int(tile_g(T_GONE) // TW), "el tile da la vuelta durante el giro del taxi"
copy_off = round((scr_turn - (tile_g(T_TURN) % TW) - x_turn) / TW) * TW
turn_svg = f'<g transform="translate({copy_off} 0)">{turn_svg}</g>'
body.append(f'<g style="{track(TILE0, NEAR_SPEED, TW, 0, 0)}"><g style="{WALK_VIS}">{turn_svg}</g></g>')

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
LANES = [  # (base y, sentido, k: vueltas por ciclo, vehículos [(tipo, largo)])
    (AVE_TOP + 11, -1, -1, [("sedan", 64), ("bus", 150), ("van", 60), ("sedan", 66)]),
    (NEAR_LANE, 1, 3, [("sedan", 76), ("van", 72), ("sedan", 78), ("sedan", 74)]),
]


def taxi_screen_x(t):                          # posición en pantalla del taxi que dobla mientras se acerca
    return -40 + (scr_turn + 40) * (t - T_IN) / (T_TURN - T_IN)


def lane_phase(vehs, v):
    """Desfasaje del carril cercano que deja un hueco libre para el taxi que dobla."""
    gaps = CSPAN / len(vehs)
    for off in np.arange(0, gaps, 1.0):
        ok = True
        for t in np.arange(T_IN, T_TURN + .01, .1):
            tx = taxi_screen_x(t)
            for j in range(len(vehs)):
                cx = ((j * gaps + off + v * eff(t)) % CSPAN) - CMARG
                if abs(cx - tx) < 86:
                    ok = False; break
            if not ok:
                break
        if ok:
            return off
    return 0.0


for ly, dirn, k, vehs in LANES:
    v = k * CSPAN / WALK                       # mismo ritmo en cada carril: no se pisan entre sí
    gaps = CSPAN / len(vehs)
    phase = lane_phase(vehs, v) if dirn > 0 else 0.0
    for j, (kind, ln) in enumerate(vehs):
        col = {"bus": (234, 236, 232), "taxi": (214, 170, 40)}.get(kind) or random.choice(VEH_COLS)   # el bus usa la librea MTA
        im = vehicle_side(ln, col, kind)
        if dirn > 0:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        x0 = j * gaps + phase
        spr = (f'<g style="{WALK_VIS}">{image(im, 0, -lh(im) + 2)}'
               f'{spinning_wheels(im, ln, kind, v - NEAR_SPEED, 0, -lh(im) + 2, flip=dirn > 0)}</g>'
               f'<g opacity="0" style="{FRZ_VIS}">{image(frozen(im), 0, -lh(im) + 2)}</g>')
        body.append(f'<g style="{track(x0, v, CSPAN, CMARG, ly)}">{spr}</g>')

# ============================================================ escena de infracción junto a nuestro cordón
# En el carril de estacionamiento (más cerca que el tránsito, más lejos que la gente de la vereda), de
# izquierda a derecha: el patrullero con la sirena, el oficial y un auto estacionado frente a un cartel de
# prohibido estacionar. El oficial, a escala de los autos (~1.75 m contra ~1.45 m), apoya un pie en el
# paragolpe trasero del infractor y escribe la multa. La escena cruza la costura del tile (x > W).
def officer_writing(h, k, res=S):
    """Policía mirando a la derecha, pie sobre un paragolpe, escribiendo en la libreta (cuadro k de 4)."""
    h = int(round(h * res))
    u = h / 24
    w = int(12 * u) + 6
    im = Image.new("RGBA", (w, h + 1), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    cx = w * .38
    navy, navy_d, skin, shoe = (30, 40, 74), (22, 30, 56), (196, 150, 118), (12, 12, 14)
    foot = h - 1
    d.polygon([(cx - 1.0 * u, 12.5 * u), (cx + .9 * u, 12.5 * u), (cx + .7 * u, foot - u), (cx - .9 * u, foot - u)], fill=navy_d)
    d.rectangle([cx - .9 * u, foot - u, cx + 1.4 * u, foot], fill=shoe)
    kx, ky = cx + 3.4 * u, 12.6 * u                                     # rodilla
    fx, fy = cx + 4.6 * u, foot - 6.2 * u                               # pie sobre el paragolpe
    d.polygon([(cx - .6 * u, 12.0 * u), (cx + .8 * u, 13.4 * u), (kx + .6 * u, ky + .6 * u), (kx - .2 * u, ky - .7 * u)], fill=navy)
    d.polygon([(kx - .4 * u, ky), (kx + .8 * u, ky), (fx + .6 * u, fy - u), (fx - .6 * u, fy - u)], fill=navy)
    d.rectangle([fx - .8 * u, fy - u, fx + 1.6 * u, fy], fill=shoe)
    d.polygon([(cx - 1.4 * u, 4.6 * u), (cx + 1.5 * u, 4.4 * u), (cx + 1.8 * u, 12.6 * u), (cx - 1.6 * u, 12.8 * u)], fill=navy)
    d.rectangle([cx - 1.7 * u, 11.6 * u, cx + 1.9 * u, 12.4 * u], fill=(14, 14, 16))                   # cinturón
    d.rectangle([cx + .5 * u, 6.0 * u, cx + 1.2 * u, 6.8 * u], fill=(230, 190, 70))                     # placa
    # libreta en la mano izquierda, a la altura del pecho
    px0, py0 = cx + 2.0 * u, 6.6 * u
    d.line([(cx + .2 * u, 5.2 * u), (cx + 1.0 * u, 8.6 * u), (px0 + .4 * u, py0 + 2.2 * u)], fill=navy_d, width=max(2, int(1.3 * u)))
    d.rectangle([px0, py0, px0 + 2.0 * u, py0 + 2.4 * u], fill=(236, 236, 226))
    d.line([(px0 + .1 * u, py0 + .2 * u), (px0 + 1.9 * u, py0 + .2 * u)], fill=(200, 60, 60), width=1)
    for j in range(min(k + 1, 3)):                                      # renglones que se van escribiendo
        d.line([(px0 + .3 * u, py0 + (.8 + j * .5) * u), (px0 + (1.1 + .25 * ((j + k) % 3)) * u, py0 + (.8 + j * .5) * u)],
               fill=(60, 70, 90), width=1)
    # mano derecha con la birome, se mueve sobre la libreta
    hx_, hy_ = px0 + [0.5, 1.2, 0.8, 1.5][k] * u, py0 + [1.0, 1.1, 1.6, 1.4][k] * u
    d.line([(cx + .6 * u, 5.0 * u), (cx + 1.6 * u, 8.0 * u), (hx_, hy_ + .4 * u)], fill=navy, width=max(2, int(1.3 * u)))
    d.ellipse([hx_ - .5 * u, hy_, hx_ + .5 * u, hy_ + .9 * u], fill=skin)
    d.line([(hx_, hy_), (hx_ + .5 * u, hy_ - .9 * u)], fill=(30, 30, 40), width=1)                     # birome
    # cabeza mirando la libreta (de perfil hacia la derecha, gorra con visera)
    hx, hy = cx + .7 * u, 2.5 * u
    d.rectangle([cx - .1 * u, 3.5 * u, cx + .9 * u, 4.7 * u], fill=skin)
    look_o = dict(skin=skin, hair=(40, 30, 24), cap=(26, 34, 64), badge=True, hair_style="short")
    tr_o = dict(face_traits(look_o), glasses=None, mustache=True)
    patch, px0, py0 = head_patch(u, look_o, hx, hy, facing=-1, traits=tr_o)
    paste_patch(im, patch, px0, py0)
    return im


def no_parking_sign(h, res=S):
    """Cartel argentino de prohibido estacionar: círculo rojo con la E tachada, sobre un poste."""
    K = 4 * res
    w = int(h * .32)
    big = Image.new("RGBA", (w * K, (h + 1) * K), (0, 0, 0, 0)); d = ImageDraw.Draw(big)
    cxs, r = w * K / 2, w * K * .46
    d.rectangle([cxs - K * .6, r * 1.6, cxs + K * .6, (h + 1) * K], fill=(70, 76, 74))                  # poste
    cy_ = r + K
    d.ellipse([cxs - r, cy_ - r, cxs + r, cy_ + r], fill=(206, 30, 40))
    d.ellipse([cxs - r * .76, cy_ - r * .76, cxs + r * .76, cy_ + r * .76], fill=(244, 244, 238))
    ex, ey, eh = cxs - r * .28, cy_ - r * .42, r * .84                                                   # la E
    d.rectangle([ex, ey, ex + r * .14, ey + eh], fill=(20, 20, 20))
    for yy_e in (0, .43, .86):
        d.rectangle([ex, ey + eh * yy_e - r * .02, ex + r * .5, ey + eh * yy_e + r * .12], fill=(20, 20, 20))
    d.line([(cxs - r * .54, cy_ - r * .54), (cxs + r * .54, cy_ + r * .54)], fill=(206, 30, 40), width=int(r * .2))
    d.ellipse([cxs - r * .9, cy_ - r * .9, cxs - r * .3, cy_ - r * .3], outline=(236, 90, 96), width=max(1, K // 3))  # brillo del borde
    return _finish(big, w * res, (h + 1) * res)


PCL, VCL = 80, 76                                        # largo del patrullero y del infractor
PCX = GX + GW + 8                                        # pasada la esquina (cruza la costura del tile)
PBASE = GROUND                                           # ruedas contra el cordón
pcar = vehicle_side(PCL, (26, 28, 32), "police").transpose(Image.FLIP_LEFT_RIGHT)   # mira a la derecha
_pd = ImageDraw.Draw(pcar)                               # rótulo (después de espejar, para que se lea)
_px0, _py0 = round(pcar.width * .335), round(pcar.height * .535)
for _x, _y in mini_px("POLICE", 0, 0):
    _pd.rectangle([_px0 + _x * 2, _py0 + _y * 2, _px0 + _x * 2 + 1, _py0 + _y * 2 + 1], fill=(34, 40, 46))
car_h = PCL * .31
OH = round(car_h * 1.75 / 1.45)                          # alto del oficial a escala del auto
ofr = [officer_writing(OH, k) for k in range(4)]
p_y = PBASE - lh(pcar) + 2
o_x = PCX + PCL + 1                                      # entre el frente del patrullero y el infractor
o_y = PBASE - OH
foot_x = o_x + int(lw(ofr[0]) * .38 + 4.6 * OH / 24 + 1.6 * OH / 24)
VCX = foot_x - 1                                         # paragolpe trasero del infractor bajo su pie
vcar = vehicle_side(VCL, (122, 34, 40), "sedan").transpose(Image.FLIP_LEFT_RIGHT)
v_y = PBASE - lh(vcar) + 2
sign = no_parking_sign(40)
SX, SY = VCX + VCL - 16, GROUND + 4 - lh(sign)       # en la vereda, junto al cordón, frente al infractor
_hh = PCL * .31 * VS * S
_tp = int(_hh * .14)
bar_y0, bar_y1 = p_y + (_tp - _hh * .075) / (VS * S), p_y + (_tp + _hh * .0) / (VS * S)
bar_xb, bar_xm, bar_xr = PCX + PCL * (1 - .63), PCX + PCL * (1 - .55), PCX + PCL * (1 - .47)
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
         f'<rect x="{bar_xb:.1f}" y="{bar_y0:.1f}" width="{bar_xm - bar_xb:.1f}" height="{bh_:.1f}" fill="#d4e0ff"/></g>'
         f'<g style="animation:sirR .9s infinite steps(1)">'
         f'<ellipse cx="{(bar_xm + bar_xr) / 2:.1f}" cy="{bar_y0 + bh_ / 2:.1f}" rx="13" ry="8" fill="url(#sirR)"/>'
         f'<rect x="{bar_xm:.1f}" y="{bar_y0:.1f}" width="{bar_xr - bar_xm:.1f}" height="{bh_:.1f}" fill="#ffd0d4"/></g>')
writing = "".join(f'<g opacity="{1 if k == 0 else 0}" style="animation:wr{k} 1.6s infinite steps(1)">'
                  f'{image(ofr[k], o_x, o_y)}</g>' for k in range(4))
scene = (f'<g style="{WALK_VIS}">{image(pcar, PCX, p_y)}{image(vcar, VCX, v_y)}{writing}{siren}'
         f'{image(sign, SX, SY)}</g>'
         f'<g opacity="0" style="{FRZ_VIS}">{image(frozen(pcar), PCX, p_y)}{image(frozen(vcar), VCX, v_y)}'
         f'{image(frozen(ofr[0]), o_x, o_y)}{image(frozen(sign), SX, SY)}</g>')
patrol = "".join(f'<g transform="translate({off} 0)">{scene}</g>' for off in (0, -TW))
body.append(f'<g style="{track(TILE0, NEAR_SPEED, TW, 0, 0)}">{patrol}</g>')

# ============================================================ contenedor de basura desbordado (cuadra larga)
def dumpster(length, res=S):
    """Contenedor de carga frontal (de los que levanta el camión), con la tapa abierta y desbordado de bolsas."""
    S_ = 4 * res
    L_ = length * S_
    Hb_ = length * .55 * S_                                  # caja (~1.1 m de alto para ~1.9 m de largo)
    pad = int(Hb_ * .7)                                      # lugar para la montaña de bolsas
    im_ = Image.new("RGBA", (int(L_ + 14 * S_), int(Hb_ + pad + 2 * S_)), (0, 0, 0, 0)); d_ = ImageDraw.Draw(im_)
    ox, oy = 4 * S_, pad
    grn, grn_hi, grn_sh = (40, 78, 58), (66, 108, 82), (24, 48, 36)
    d_.ellipse([ox - 2 * S_, oy + Hb_ - S_, ox + L_ + 6 * S_, oy + Hb_ + 2.4 * S_], fill=(0, 0, 0, 110))      # sombra
    rng_b = random.Random(9)
    bags = [(70, 74, 78), (24, 26, 30), (214, 214, 206), (36, 38, 42), (150, 154, 156), (20, 22, 26)]
    for _ in range(26):                                      # bolsas que desbordan por arriba
        bx_ = ox + rng_b.uniform(-.05, 1.0) * L_
        by_ = oy + rng_b.uniform(-.62, .05) * Hb_
        rw_, rh_ = rng_b.uniform(.12, .22) * L_, rng_b.uniform(.22, .36) * Hb_
        col_b = rng_b.choice(bags)
        d_.ellipse([bx_ - rw_ / 2, by_ - rh_ / 2, bx_ + rw_ / 2, by_ + rh_ / 2], fill=col_b)
        d_.line([(bx_ - rw_ * .2, by_ - rh_ * .3), (bx_ + rw_ * .05, by_ - rh_ * .38)],
                fill=tuple(min(255, c_ + 60) for c_ in col_b), width=S_)                                     # brillo del plástico
        d_.polygon([(bx_ - S_, by_ - rh_ / 2), (bx_ + S_, by_ - rh_ / 2), (bx_, by_ - rh_ / 2 - 1.6 * S_)], fill=col_b)  # nudo
    # caja: algo más ancha arriba, con nervaduras y guías para las horquillas
    d_.polygon([(ox, oy), (ox + L_, oy), (ox + L_ - .04 * L_, oy + Hb_), (ox + .04 * L_, oy + Hb_)], fill=grn)
    d_.rectangle([ox - S_, oy - S_, ox + L_ + S_, oy + S_], fill=grn_hi)                                       # borde superior
    for rx_ in np.linspace(.12, .88, 5):
        d_.rectangle([ox + rx_ * L_ - S_ * .6, oy + 2 * S_, ox + rx_ * L_ + S_ * .6, oy + Hb_ - 2 * S_], fill=grn_sh)
    d_.rectangle([ox + .05 * L_, oy + .34 * Hb_, ox + .95 * L_, oy + .5 * Hb_], fill=grn_sh)                 # guías de las horquillas
    d_.rectangle([ox + .06 * L_, oy + .36 * Hb_, ox + .94 * L_, oy + .4 * Hb_], fill=(14, 22, 18))
    for ru in (.2, .8):                                                                                       # ruedas
        d_.ellipse([ox + ru * L_ - 2 * S_, oy + Hb_ - 1.5 * S_, ox + ru * L_ + 2 * S_, oy + Hb_ + 2.5 * S_], fill=(16, 16, 18))
    # tapas abiertas hacia atrás
    d_.polygon([(ox + .02 * L_, oy - S_), (ox + .5 * L_, oy - S_), (ox + .46 * L_, oy - .5 * Hb_), (ox + .05 * L_, oy - .42 * Hb_)],
               fill=(30, 34, 36))
    d_.polygon([(ox + .5 * L_, oy - S_), (ox + .98 * L_, oy - S_), (ox + .9 * L_, oy - .36 * Hb_), (ox + .54 * L_, oy - .44 * Hb_)],
               fill=(36, 40, 42))
    for bx_, sc_ in ((ox + L_ + 5 * S_, 1.0), (ox - 2 * S_, .8)):                                            # bolsas en el piso
        d_.ellipse([bx_ - 3.4 * S_ * sc_, oy + Hb_ - 6 * S_ * sc_, bx_ + 3.4 * S_ * sc_, oy + Hb_ + .6 * S_], fill=(26, 28, 32))
        d_.line([(bx_ - S_, oy + Hb_ - 4.6 * S_ * sc_), (bx_ + .6 * S_, oy + Hb_ - 5 * S_ * sc_)], fill=(90, 94, 100), width=S_)
    return _finish(im_, int(im_.width / 4), int(im_.height / 4))


dump = dumpster(38)
DX = 506                                                 # en la cuadra larga, contra el cordón
DY = GROUND + 2 - lh(dump)
dump_svg = (f'<g style="{WALK_VIS}">{image(dump, DX, DY)}</g>'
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


def tree_pit_sprites(seed, res=S):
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
    fin = lambda im_: _finish(im_, int(Wc / 4), int(Hc / 4))
    return fin(back), fin(front)


css.append("@keyframes sway{0%,100%{transform:rotate(-.9deg)}50%{transform:rotate(1.1deg)}}"
           "@keyframes rustle{0%,100%{transform:translate(0,0)}33%{transform:translate(.6px,-.3px)}66%{transform:translate(-.4px,.2px)}}"
           "@keyframes flA{0%,49.9%{opacity:1}50%,100%{opacity:0}}@keyframes flB{0%,49.9%{opacity:0}50%,100%{opacity:1}}")
trees_svg = ""
for i_, tx_ in enumerate(OUR_TREES):
    trunk_i, (cb_i, cf_i), fl1, fl2, (px_c, py_c) = street_tree(OUR_TREE_H, 90 + i_, parts=True)
    pit_b, pit_f = tree_pit_sprites(300 + i_)
    x0_t, y0_t = tx_ - lw(trunk_i) / 2, (PIT_FAR + PIT_NEAR) / 2 + .4 - lh(trunk_i)   # el tronco nace en el medio del cantero
    ox_, oy_ = x0_t + px_c / S, y0_t + py_c / S             # pivote: donde el tronco se abre en ramas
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

# ============================================================ hidrante (capa propia)
# Por delante de los autos y sus sombras, por detrás de la gente de la vereda (pies más abajo).
hyd_svg = (f'<g style="{WALK_VIS}">{image(hyd, HX, HB - lh(hyd))}</g>'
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
def woman_in_red(h, frame, phase=None, amp=.4, res=S):
    """Silueta de reloj de arena: vestido rojo ajustado a la rodilla, pelo rubio largo, tacos."""
    h = int(round(h * res))
    u = h / 24
    w = int(12 * u) + 6
    im = Image.new("RGBA", (w, h + 1), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    cx = w / 2
    skin, skin_sh = (238, 204, 176), (214, 172, 146)
    red, red_hi, red_sh = (212, 22, 44), (244, 70, 84), (150, 10, 30)
    hair, hair_hi = (232, 192, 104), (250, 226, 150)
    if phase is None:
        phase = {0: .25, 1: 0.0}[frame]
    sway = .35 * np.sin(2 * np.pi * phase) * u            # balanceo de cadera
    foot = h - 1
    knee = 15.6 * u
    hip_w = 11.5 * u
    legL = (foot - 1.0 * u) - hip_w
    legs = gait_legs(phase, legL, amp)
    ext = [legL * .5 * np.cos(t_) + legL * .5 * np.cos(t_ - k_) for t_, k_ in legs]
    drop = legL - max(ext)
    # piernas (de atrás primero), largas y finas, con tacos y rodilla
    for i_, col in ((1, skin_sh), (0, skin)):
        t_, k_ = legs[i_]
        hxp = cx + sway
        kx, ky = hxp - legL * .5 * np.sin(t_), hip_w + legL * .5 * np.cos(t_)
        fx, fy = kx - legL * .5 * np.sin(t_ - k_), ky + legL * .5 * np.cos(t_ - k_) + 1.0 * u
        limb(d, (hxp, hip_w), (kx, ky), 2.1 * u, 1.6 * u, col)
        limb(d, (kx, ky), (fx, fy - 1.0 * u), 1.5 * u, 1.0 * u, col)
        d.polygon([(fx - 1.2 * u, fy - .6 * u), (fx + .3 * u, fy - 1.2 * u), (fx + .5 * u, fy - .4 * u),
                   (fx - 1.2 * u, fy)], fill=(176, 12, 34))                                     # zapato
        d.line([(fx + .45 * u, fy - .5 * u), (fx + .5 * u, fy)], fill=(120, 6, 24), width=1)    # taco
    # pelo largo por detrás (cae hasta media espalda y se mueve)
    hx, hy = cx - .2 * u, 2.3 * u
    flow = .35 * np.sin(2 * np.pi * phase + 1) * u
    d.polygon([(hx - .2 * u, hy - 1.6 * u), (hx + 1.6 * u, hy - 1.2 * u), (hx + 2.3 * u + flow, hy + 3.5 * u),
               (hx + 2.0 * u + flow, hy + 6.8 * u), (hx + .9 * u + flow, hy + 6.2 * u), (hx + .3 * u, hy + 2.6 * u)], fill=hair)
    for k_, (a0_, a1_) in enumerate(((.9, 1.7), (1.4, 2.0))):                                    # mechones con brillo
        d.line([(hx + a0_ * u, hy + .4 * u), (hx + a1_ * u + flow, hy + (5.2 + k_ * .8) * u)], fill=hair_hi, width=1)
    # vestido: hombros, busto, cintura marcada, cadera, falda a la rodilla
    body_pts = [(cx - 1.5 * u, 4.3 * u), (cx + 1.2 * u, 4.3 * u),               # hombros
                (cx + 1.0 * u, 6.2 * u), (cx + .9 * u + sway * .3, 8.6 * u),       # espalda y cintura
                (cx + 1.7 * u + sway, 10.8 * u), (cx + 1.4 * u + sway, knee),      # cadera y falda
                (cx - 1.3 * u + sway, knee), (cx - 1.5 * u + sway, 10.8 * u),
                (cx - .8 * u + sway * .3, 8.6 * u), (cx - 1.9 * u, 6.4 * u)]      # cintura y busto
    d.polygon(body_pts, fill=red)
    d.line([(cx - 1.6 * u, 5.0 * u), (cx - 1.8 * u, 6.3 * u)], fill=red_hi, width=1)           # brillo del busto
    d.line([(cx - .9 * u + sway * .3, 8.8 * u), (cx - 1.4 * u + sway, 10.8 * u)], fill=red_hi, width=1)
    d.line([(cx + .8 * u + sway * .3, 8.8 * u), (cx + 1.5 * u + sway, 10.8 * u)], fill=red_sh, width=1)
    d.line([(cx - .4 * u + sway, 12 * u), (cx - .2 * u + sway, knee)], fill=red_sh, width=1)  # pliegue
    # escote y hombros descubiertos
    d.polygon([(cx - 1.4 * u, 4.2 * u), (cx + 1.1 * u, 4.2 * u), (cx + .6 * u, 4.9 * u), (cx - 1.2 * u, 5.0 * u)], fill=skin)
    # brazo con balanceo y cartera chica
    sw = .7 * np.sin(2 * np.pi * phase) * u               # opuesto a la pierna cercana (contenido)
    limb(d, (cx + .1 * u, 4.8 * u), (cx + sw * .5, 7.6 * u), 1.4 * u, 1.2 * u, skin)
    limb(d, (cx + sw * .5, 7.6 * u), (cx + sw, 10.2 * u), 1.2 * u, 1.0 * u, skin)
    d.rectangle([cx + sw - .7 * u, 10.0 * u, cx + sw + .6 * u, 10.9 * u], fill=(30, 20, 24))
    # cabeza: misma cara de perfil que el resto (pestañas, labios rojos), pelo rubio con brillo
    d.rectangle([cx - .55 * u, 3.4 * u, cx + .25 * u, 4.4 * u], fill=skin)                         # cuello fino
    look_w = dict(skin=skin, hair=hair, female=True, hair_style="long")
    tr_w = dict(face_traits(look_w), nose=.82, chin=.02, glasses=None, lipstick=True)
    patch, px0, py0 = head_patch(u, look_w, hx, hy, phase=phase, traits=tr_w)
    paste_patch(im, patch, px0, py0)
    out_ = Image.new("RGBA", im.size, (0, 0, 0, 0))
    out_.paste(im, (0, int(round(drop))))                 # el pie de apoyo toca el piso
    return out_


AGENT = dict(coat=(36, 40, 40), shirt=(226, 230, 222), skin=(214, 172, 140), hair=(28, 24, 20), tie=(8, 8, 8),
             shades=(6, 6, 8), earpiece=(200, 200, 190), pants=(30, 32, 34), coat_len=13.5, hair_style="slick")
WY = LANE_FAR
WH, APPEAR, TURN = round(PERSP_K * (WY - HORIZON)), 14.3 + SHIFT, 18.6 + SHIFT                                            # carril medio: entre la multitud y los protagonistas
W_WORLD = 47 - NEAR_SPEED                                # su velocidad propia (WV relativo menos la cámara)
A_w, cyc_w = gait_params(WH, W_WORLD)
wred = walk_frames(lambda ph, a: woman_in_red(WH, 0, phase=ph, amp=a), A_w)
wagt = walk_frames(lambda ph, a: figure(WH, 0, AGENT, phase=ph, amp=a), A_w)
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


# Cabezas de los protagonistas: dibujo propio a HR x, con planos de luz (no usan head_patch, pensada para la multitud).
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

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{OUT_W}" height="{OUT_H}" '
       f'shape-rendering="crispEdges"><defs>{"".join(defs)}</defs><style>{"".join(css + WHEEL_CSS)}</style>'
       f'{rect(0, 0, W, H, "#05060c")}{"".join(body)}</svg>')
out = ROOT / "assets" / "lucas-himelfarb-construct.svg"
out.write_text(svg)
print(f"{out} ({len(svg) // 1024} KB)")
