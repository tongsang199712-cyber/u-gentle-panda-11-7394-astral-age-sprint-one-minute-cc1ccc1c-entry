#!/usr/bin/env python3
"""Astral Age Sprint — procedural renderer for the 60 s vertical pilot.

Everything in the video is generated here from scratch (numpy + PIL):
original 80s New Age space-magic fantasy — nebula skies, chrome geometry,
glowing sigils, and one recurring original character: a hooded traveller
with a glowing staff (drawn silhouette, never a real person, nothing
borrowed from any property, no logos or brands).

8 shots x 7.5 s, 720x1280 @ 24 fps (1440 frames), piped raw to ffmpeg
which upscales to 1080x1920 (lanczos) and encodes H.264 + AAC.

Audio is synthesized in numpy too: ambient pad chord progression
(Am9 - Fmaj7 - Cmaj9 - Gadd9), a gentle pentatonic arpeggio sparkle
and a low sine drone. No borrowed music.

Usage:  python3 render_video.py   (writes video.mp4 + audio.wav here)
"""
import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 720, 1280
FPS = 24
DUR = 60.0
NFRAMES = int(DUR * FPS)          # 1440
SHOT_LEN = 7.5
N_SHOTS = 8
SR = 44100

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

rng = np.random.default_rng(20261207)


# ---------------------------------------------------------------- helpers
def value_noise(h, w, ch, cw, seed):
    """Smooth value noise in [0, 1] via a random grid upsampled bilinearly."""
    r = np.random.default_rng(seed)
    grid = r.random((ch + 1, cw + 1)).astype(np.float32)
    img = Image.fromarray((grid * 255).astype(np.uint8), "L")
    img = img.resize((w, h), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


_NEB_CACHE = {}
_GRAD_CACHE = {}


def nebula(palette, seed, ch=6, cw=4, octaves=2):
    """Colour-mapped nebula field, returns float32 RGB in [0, 1]."""
    key = (tuple(tuple(p) for p in palette), seed, ch, cw, octaves)
    if key in _NEB_CACHE:
        return _NEB_CACHE[key]
    n = value_noise(H, W, ch, cw, seed)
    if octaves > 1:
        n = 0.65 * n + 0.35 * value_noise(H, W, ch * 3, cw * 3, seed + 7)
    n = np.clip(n, 0, 1)
    # palette: list of (pos, (r, g, b)) stops in 0..1
    stops = np.array([p[0] for p in palette], dtype=np.float32)
    cols = np.array([p[1] for p in palette], dtype=np.float32) / 255.0
    out = np.zeros((H, W, 3), dtype=np.float32)
    for c in range(3):
        out[:, :, c] = np.interp(n, stops, cols[:, c])
    _NEB_CACHE[key] = out
    return out


def vgrad(top, mid, bot):
    """Vertical gradient, colours as 0..255 tuples."""
    key = (top, mid, bot)
    if key in _GRAD_CACHE:
        return _GRAD_CACHE[key]
    top = np.array(top, dtype=np.float32) / 255.0
    mid = np.array(mid, dtype=np.float32) / 255.0
    bot = np.array(bot, dtype=np.float32) / 255.0
    t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    upper = top[None, None, :] * (1 - t * 2).clip(0, 1) + mid[None, None, :] * (t * 2).clip(0, 1)
    lower = mid[None, None, :] * (1 - (t - 0.5) * 2).clip(0, 1) + bot[None, None, :] * ((t - 0.5) * 2).clip(0, 1)
    grad = np.where(t < 0.5, upper, lower)
    out = np.repeat(grad, W, axis=1)
    _GRAD_CACHE[key] = out
    return out


def radial_glow(cx, cy, radius, color, strength=1.0):
    """Radial falloff glow field, returns float32 RGB."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / radius
    g = np.exp(-(d ** 2) * 2.2) * strength
    col = np.array(color, dtype=np.float32) / 255.0
    return g[:, :, None] * col[None, None, :]


def make_stars(n, seed, ymax=None, ymin=0, bright=1.0):
    r = np.random.default_rng(seed)
    xs = r.integers(4, W - 4, size=n)
    ys = r.integers(ymin, (ymax or H) - 4, size=n)
    base = (r.random(n) ** 2 * 0.85 + 0.15) * bright
    phase = r.random(n) * 2 * math.pi
    speed = 0.4 + r.random(n) * 1.6
    big = r.random(n) < 0.06
    return xs, ys, base, phase, speed, big


def draw_stars(arr, stars, t):
    xs, ys, base, phase, speed, big = stars
    b = base * (0.55 + 0.45 * np.sin(2 * math.pi * speed * t + phase))
    idx = np.where(b > 0.08)[0]
    arr[ys[idx], xs[idx]] += b[idx, None] * np.array([1.0, 1.0, 1.0], dtype=np.float32)
    return arr


def to_pil(arr):
    return Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8), "RGB")


def apply_zoom(img, z):
    """Slow push-in: crop centre by z and resize back."""
    if z <= 1.001:
        return img
    cw, ch = int(W / z), int(H / z)
    x0, y0 = (W - cw) // 2, (H - ch) // 2
    return img.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.LANCZOS)


def chrome_text(img, text, cx, y, size, glow=(120, 220, 255)):
    """Chrome-gradient title with glow and dark outline (auto-fits width)."""
    while size > 24:
        font = ImageFont.truetype(FONT_BOLD, size)
        tmp = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(tmp)
        if d.textlength(text, font=font) <= W - 36:
            break
        size -= 6
    font = ImageFont.truetype(FONT_BOLD, size)
    tmp = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(tmp)
    tw = d.textlength(text, font=font)
    x = cx - tw / 2
    d.text((x, y), text, font=font, fill=255)
    mask = np.asarray(tmp, dtype=np.float32) / 255.0
    # vertical chrome gradient: white -> cyan -> gold -> magenta
    yy = np.linspace(0, 1, H, dtype=np.float32)
    grad = np.zeros((H, W, 3), dtype=np.float32)
    grad[:, :, 0] = np.interp(yy, [0, 0.35, 0.65, 1], [1.0, 0.65, 1.0, 0.95])[:, None]
    grad[:, :, 1] = np.interp(yy, [0, 0.35, 0.65, 1], [1.0, 0.95, 0.75, 0.45])[:, None]
    grad[:, :, 2] = np.interp(yy, [0, 0.35, 0.65, 1], [1.0, 1.0, 0.55, 0.85])[:, None]
    arr = np.asarray(img, dtype=np.float32) / 255.0
    # soft glow behind the letters
    glow_arr = radial_glow(cx, y + size * 0.5, size * 2.2, glow, 0.55)
    arr = np.clip(arr + glow_arr * mask[:, :, None], 0, 1)
    # dark outline: dilate mask by drawing text offset in 8 directions
    out = Image.new("RGB", (W, H), (0, 0, 0))
    od = ImageDraw.Draw(out)
    for dx, dy in [(-3, 0), (3, 0), (0, -3), (0, 3), (-2, -2), (2, 2), (-2, 2), (2, -2)]:
        od.text((x + dx, y + dy), text, font=font, fill=(20, 8, 40))
    oarr = np.asarray(out, dtype=np.float32) / 255.0
    arr = np.clip(arr * (1 - mask[:, :, None]) + oarr * mask[:, :, None], 0, 1)
    arr = np.clip(arr * (1 - mask[:, :, None]) + grad * mask[:, :, None], 0, 1)
    return Image.fromarray((arr * 255).astype(np.uint8), "RGB")


def draw_traveller(draw, x, y, s, staff=True, arm_up=False,
                   cloak=(8, 4, 22), staff_col=(90, 240, 255)):
    """Original hooded traveller silhouette. (x, y) = ground point, s = height."""
    # cloak: tapered robe, wider at the hem
    pts = [(x - 0.13 * s, y - 0.72 * s), (x + 0.13 * s, y - 0.72 * s),
           (x + 0.11 * s, y - 0.34 * s), (x + 0.30 * s, y - 0.02 * s),
           (x + 0.26 * s, y + 0.02 * s), (x - 0.26 * s, y + 0.02 * s),
           (x - 0.30 * s, y - 0.02 * s), (x - 0.11 * s, y - 0.34 * s)]
    draw.polygon(pts, fill=cloak)
    # hood: rounded peak
    hx, hy, hr = x, y - 0.86 * s, 0.155 * s
    draw.ellipse([hx - hr, hy - hr * 1.15, hx + hr, hy + hr * 0.9], fill=cloak)
    draw.polygon([(hx - hr * 0.9, hy - hr * 0.2), (hx + hr * 0.9, hy - hr * 0.2),
                  (hx, hy - hr * 1.75)], fill=cloak)
    # face shadow with two glowing eyes
    draw.ellipse([hx - hr * 0.62, hy - hr * 0.55, hx + hr * 0.62, hy + hr * 0.55],
                 fill=(2, 0, 8))
    er = max(2.5, 0.022 * s)
    for ex in (-0.28, 0.28):
        draw.ellipse([hx + ex * hr - er, hy - hr * 0.05 - er,
                      hx + ex * hr + er, hy - hr * 0.05 + er], fill=(150, 250, 255))
    # arm
    if arm_up:
        draw.line([(x + 0.10 * s, y - 0.62 * s), (x + 0.34 * s, y - 1.02 * s)],
                  fill=cloak, width=max(3, int(0.05 * s)))
    else:
        draw.line([(x + 0.12 * s, y - 0.60 * s), (x + 0.26 * s, y - 0.42 * s)],
                  fill=cloak, width=max(3, int(0.045 * s)))
    if staff:
        sx = x + 0.30 * s
        draw.line([(sx, y + 0.02 * s), (sx, y - 0.98 * s)], fill=(30, 26, 60),
                  width=max(3, int(0.022 * s)))
        # glowing orb on the staff tip
        for rr, a in [(0.075 * s, 60), (0.05 * s, 110), (0.032 * s, 200)]:
            draw.ellipse([sx - rr, y - 0.98 * s - rr, sx + rr, y - 0.98 * s + rr],
                         fill=staff_col + (a,) if False else staff_col)
        draw.ellipse([sx - 0.02 * s, y - s - 0.02 * s, sx + 0.02 * s, y - s + 0.02 * s],
                     fill=(255, 255, 255))
    return (x, y - s)


def sigil_ring(draw, cx, cy, r, t, color=(255, 210, 110), n_glyphs=12, rot=0.0):
    """Rotating golden sigil ring: concentric circles, spokes, rune ticks."""
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=4)
    draw.ellipse([cx - r * 0.82, cy - r * 0.82, cx + r * 0.82, cy + r * 0.82],
                 outline=color, width=2)
    for k in range(n_glyphs):
        a = rot + 2 * math.pi * k / n_glyphs
        x1, y1 = cx + math.cos(a) * r * 0.86, cy + math.sin(a) * r * 0.86
        x2, y2 = cx + math.cos(a) * r * 0.98, cy + math.sin(a) * r * 0.98
        draw.line([(x1, y1), (x2, y2)], fill=color, width=3)
        # little rune tick: a short perpendicular dash
        px, py = -math.sin(a), math.cos(a)
        draw.line([(x1 - px * 7, y1 - py * 7), (x1 + px * 7, y1 + py * 7)],
                  fill=color, width=2)
    for k in range(6):
        a = rot * 1.7 + 2 * math.pi * k / 6
        x1, y1 = cx + math.cos(a) * r * 0.55, cy + math.sin(a) * r * 0.55
        x2, y2 = cx + math.cos(a) * r * 0.72, cy + math.sin(a) * r * 0.72
        draw.line([(x1, y1), (x2, y2)], fill=color, width=2)


# ---------------------------------------------------------------- shots
# Each shot function takes local time t (0..7.5) and returns an RGB PIL Image.

def shot_sun(t):
    """Shot 1 (0-7.5s): chrome synthwave sun rising over a glowing grid."""
    sky = vgrad((26, 8, 52), (88, 20, 110), (190, 40, 110))
    neb = nebula([(0.0, (26, 8, 52)), (0.45, (90, 30, 130)),
                  (0.75, (200, 60, 140)), (1.0, (255, 120, 160))], seed=11)
    arr = np.clip(sky * 0.55 + neb * 0.75, 0, 1)
    arr = draw_stars(arr, make_stars(220, 21, ymax=760), t)
    # sun: rises slowly, centre y from 640 -> 560
    cy = 640 - 80 * (t / SHOT_LEN)
    cx, r = W // 2, 300
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    inside = (d <= 1.0).astype(np.float32)
    # vertical gradient inside the sun: gold top -> hot pink bottom
    gy = np.clip((yy - (cy - r)) / (2 * r), 0, 1)
    sun = np.zeros((H, W, 3), dtype=np.float32)
    sun[:, :, 0] = np.interp(gy, [0, 0.5, 1], [1.0, 1.0, 0.95])
    sun[:, :, 1] = np.interp(gy, [0, 0.5, 1], [0.85, 0.45, 0.15])
    sun[:, :, 2] = np.interp(gy, [0, 0.5, 1], [0.35, 0.35, 0.55])
    # synthwave slats: black bars across the lower half, widening downward
    bars = np.zeros((H, W), dtype=np.float32)
    for k, (y0, th) in enumerate([(cy + 10, 5), (cy + 55, 8), (cy + 110, 12),
                                  (cy + 175, 17), (cy + 245, 24)]):
        bars[int(y0):int(y0 + th), :] = 1.0
    sun *= (1 - bars[:, :, None])
    arr = np.clip(arr + radial_glow(cx, cy, 560, (255, 90, 150), 0.85), 0, 1)
    arr = arr * (1 - inside[:, :, None]) + sun * inside[:, :, None]
    img = to_pil(arr)
    d = ImageDraw.Draw(img, "RGBA")
    horizon = 860
    # glowing horizon line
    d.line([(0, horizon), (W, horizon)], fill=(255, 120, 200, 255), width=4)
    # perspective grid floor, scrolling toward the viewer
    vx, vy = W // 2, horizon
    for k in range(-9, 10):
        d.line([(vx + k * 46, vy), (vx + k * 260, H)], fill=(255, 80, 180, 160), width=2)
    off = (t * 90) % 90
    y = horizon + 14
    while y < H:
        d.line([(0, y), (W, y)], fill=(255, 80, 180, 150), width=2)
        y += int(26 + (y - horizon) * 0.16) + int(off * 0.12)
    # title
    img = chrome_text(img, "ASTRAL AGE", W // 2, 150, 118)
    d = ImageDraw.Draw(img, "RGBA")
    f = ImageFont.truetype(FONT_BOLD, 34)
    sub = "A  P I L O T  I N  S T A R  M A G I C"
    tw = d.textlength(sub, font=f)
    d.text(((W - tw) / 2, 300), sub, font=f, fill=(200, 240, 255, 255))
    return apply_zoom(img, 1.0 + 0.05 * (t / SHOT_LEN))


def shot_ridge(t):
    """Shot 2 (7.5-15s): traveller on a crystal ridge under twin moons."""
    sky = vgrad((10, 8, 40), (40, 20, 90), (110, 50, 130))
    neb = nebula([(0.0, (10, 8, 40)), (0.5, (60, 40, 130)),
                  (0.8, (170, 80, 170)), (1.0, (255, 140, 190))], seed=23)
    arr = np.clip(sky * 0.5 + neb * 0.8, 0, 1)
    arr = draw_stars(arr, make_stars(260, 31, ymax=900), t)
    # twin moons
    arr = np.clip(arr + radial_glow(200, 300, 190, (190, 230, 255), 0.9), 0, 1)
    arr = np.clip(arr + radial_glow(520, 210, 130, (255, 220, 190), 0.8), 0, 1)
    img = to_pil(arr)
    d = ImageDraw.Draw(img, "RGBA")
    for (mx, my, mr, col) in [(200, 300, 62, (235, 245, 255)),
                              (520, 210, 44, (255, 235, 205))]:
        d.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=col + (255,))
        d.ellipse([mx - mr * 0.55, my - mr * 0.3, mx - mr * 0.1, my + mr * 0.15],
                  fill=(190, 210, 235, 255))
    # crystal ridge silhouette
    ridge = [(0, 1280), (0, 1010), (120, 960), (250, 1000), (360, 905),
             (470, 985), (600, 940), (720, 990), (720, 1280)]
    d.polygon(ridge, fill=(12, 8, 34, 255))
    # crystal shards catching light along the ridge
    for (sx, sy, s, col) in [(150, 968, 26, (90, 220, 255)), (330, 925, 20, (140, 200, 255)),
                             (520, 958, 30, (255, 150, 220)), (640, 962, 18, (120, 230, 255))]:
        d.polygon([(sx, sy - s), (sx + s * 0.45, sy), (sx, sy + s * 0.4),
                   (sx - s * 0.45, sy)], fill=col + (220,))
    # traveller standing on the ridge peak, staff glowing cyan
    pulse = 0.75 + 0.25 * math.sin(2 * math.pi * t / 2.2)
    arr2 = np.asarray(img, dtype=np.float32) / 255.0
    arr2 = np.clip(arr2 + radial_glow(360 + 90, 905 - 300, 260, (80, 230, 255),
                                      0.55 * pulse), 0, 1)
    img = to_pil(arr2)
    d = ImageDraw.Draw(img, "RGBA")
    draw_traveller(d, 360, 912, 330)
    return apply_zoom(img, 1.0 + 0.04 * (t / SHOT_LEN))


def shot_closeup(t):
    """Shot 3 (15-22.5s): hooded face close-up, golden sigil ring on the staff."""
    sky = vgrad((16, 6, 40), (52, 18, 96), (120, 40, 110))
    neb = nebula([(0.0, (16, 6, 40)), (0.5, (80, 30, 130)),
                  (1.0, (230, 90, 150))], seed=37)
    arr = np.clip(sky * 0.5 + neb * 0.7, 0, 1)
    arr = draw_stars(arr, make_stars(160, 41, ymax=700), t)
    arr = np.clip(arr + radial_glow(W // 2, 640, 700, (120, 60, 180), 0.5), 0, 1)
    img = to_pil(arr)
    d = ImageDraw.Draw(img, "RGBA")
    cx, cy = W // 2, 660
    # giant hood: dark cloak mass filling the lower frame
    d.polygon([(cx - 430, 1280), (cx - 300, 620), (cx - 190, 330), (cx, 250),
               (cx + 190, 330), (cx + 300, 620), (cx + 430, 1280)], fill=(10, 5, 26, 255))
    # hood opening: deep shadow face
    d.ellipse([cx - 165, 330, cx + 165, 640], fill=(3, 1, 10, 255))
    # two glowing cyan eyes
    pulse = 0.8 + 0.2 * math.sin(2 * math.pi * t / 1.8)
    for ex in (-62, 62):
        exx, eyy = cx + ex, 470
        for rr, a in [(46, 70), (30, 140), (18, 255)]:
            d.ellipse([exx - rr, eyy - rr * 0.6, exx + rr, eyy + rr * 0.6],
                      fill=(120, 240, 255, a))
        d.ellipse([exx - 9, eyy - 6, exx + 9, eyy + 6], fill=(255, 255, 255, 255))
    arr2 = np.asarray(img, dtype=np.float32) / 255.0
    arr2 = np.clip(arr2 + radial_glow(cx, 470, 420, (90, 220, 255), 0.35 * pulse), 0, 1)
    img = to_pil(arr2)
    d = ImageDraw.Draw(img, "RGBA")
    # staff at the right edge with rotating golden sigil ring at its tip
    sx = 545
    d.line([(sx, 1280), (sx, 260)], fill=(40, 34, 80, 255), width=10)
    sigil_ring(d, sx, 260, 105 + 12 * math.sin(2 * math.pi * t / 3.0),
               t, color=(255, 210, 110), rot=t * 0.45)
    for rr, a in [(52, 70), (34, 140), (20, 255)]:
        d.ellipse([sx - rr, 260 - rr, sx + rr, 260 + rr], fill=(255, 215, 120, a))
    d.ellipse([sx - 12, 248, sx + 12, 272], fill=(255, 255, 255, 255))
    # caption line
    f = ImageFont.truetype(FONT_BOLD, 40)
    txt = "THE TRAVELLER WAKES"
    tw = d.textlength(txt, font=f)
    d.text(((W - tw) / 2, 1120), txt, font=f, fill=(220, 245, 255, 255))
    return apply_zoom(img, 1.0 + 0.03 * (t / SHOT_LEN))


def shot_pyramid(t):
    """Shot 4 (22.5-30s): chrome pyramid above a mirror plain, orbiting shards."""
    sky = vgrad((14, 10, 46), (60, 30, 120), (150, 60, 140))
    neb = nebula([(0.0, (14, 10, 46)), (0.5, (70, 40, 140)),
                  (0.8, (200, 90, 170)), (1.0, (255, 150, 180))], seed=53)
    arr = np.clip(sky * 0.5 + neb * 0.8, 0, 1)
    arr = draw_stars(arr, make_stars(240, 59, ymax=820), t)
    arr = np.clip(arr + radial_glow(W // 2, 620, 520, (200, 120, 220), 0.55), 0, 1)
    img = to_pil(arr)
    d = ImageDraw.Draw(img, "RGBA")
    cx, apex_y, base_y = W // 2, 420, 760
    half = 300
    # mirror plain: reflective floor
    d.rectangle([0, base_y + 40, W, H], fill=(26, 14, 52, 255))
    d.line([(0, base_y + 40), (W, base_y + 40)], fill=(255, 140, 210, 200), width=3)
    # pyramid reflection (flipped, squashed, faint — a shimmer, not a second pyramid)
    refl_h = int((base_y - apex_y) * 0.45)
    d.polygon([(cx - half * 0.7, base_y + 40), (cx + half * 0.7, base_y + 40),
               (cx, base_y + 40 + refl_h)], fill=(110, 80, 160, 55))
    for ry in (base_y + 90, base_y + 150, base_y + 210):
        d.line([(cx - 200, ry), (cx + 200, ry)], fill=(255, 160, 220, 70), width=2)
    # pyramid faces: left violet, right bright chrome
    d.polygon([(cx, apex_y), (cx - half, base_y), (cx, base_y)], fill=(150, 110, 220, 255))
    d.polygon([(cx, apex_y), (cx, base_y), (cx + half, base_y)], fill=(235, 225, 255, 255))
    d.polygon([(cx, apex_y), (cx - half, base_y), (cx, base_y)], outline=(255, 255, 255, 255), width=3)
    d.polygon([(cx, apex_y), (cx, base_y), (cx + half, base_y)], outline=(255, 255, 255, 255), width=3)
    # capstone glow
    for rr, a in [(60, 60), (36, 130), (18, 255)]:
        d.ellipse([cx - rr, apex_y - rr, cx + rr, apex_y + rr], fill=(255, 220, 160, a))
    # orbiting chrome shards
    for k in range(7):
        a = t * 0.55 + 2 * math.pi * k / 7
        ox = cx + math.cos(a) * 380
        oy = 600 + math.sin(a) * 130
        s = 16 + 8 * math.sin(a * 2)
        d.polygon([(ox, oy - s), (ox + s * 0.6, oy), (ox, oy + s), (ox - s * 0.6, oy)],
                  fill=(220, 225, 255, 230))
    # faint stars reflected on the plain
    for (rx, ry) in [(140, 900), (300, 980), (520, 920), (620, 1050), (220, 1120)]:
        d.ellipse([rx - 3, ry - 3, rx + 3, ry + 3], fill=(255, 180, 220, 200))
    return apply_zoom(img, 1.0 + 0.04 * (t / SHOT_LEN))


def shot_portal(t):
    """Shot 5 (30-37.5s): traveller stepping through a glowing rune portal."""
    sky = vgrad((12, 8, 44), (70, 26, 120), (140, 60, 130))
    neb = nebula([(0.0, (12, 8, 44)), (0.5, (80, 40, 140)),
                  (1.0, (240, 110, 170))], seed=67)
    arr = np.clip(sky * 0.5 + neb * 0.75, 0, 1)
    arr = draw_stars(arr, make_stars(200, 71, ymax=800), t)
    cx, cy, r = W // 2, 620, 330
    arr = np.clip(arr + radial_glow(cx, cy, 640, (255, 200, 120), 0.85), 0, 1)
    arr = np.clip(arr + radial_glow(cx, cy, 300, (255, 240, 200), 0.9), 0, 1)
    img = to_pil(arr)
    d = ImageDraw.Draw(img, "RGBA")
    # portal: bright disc + rotating rune ring
    d.ellipse([cx - r * 0.88, cy - r * 0.88, cx + r * 0.88, cy + r * 0.88],
              fill=(255, 236, 190, 255))
    d.ellipse([cx - r * 0.7, cy - r * 0.7, cx + r * 0.7, cy + r * 0.7],
              fill=(255, 200, 110, 255))
    sigil_ring(d, cx, cy, r, t, color=(120, 40, 120), n_glyphs=16, rot=-t * 0.35)
    sigil_ring(d, cx, cy, r * 1.12, t, color=(255, 220, 140), n_glyphs=20, rot=t * 0.22)
    # light spill onto the ground
    d.polygon([(cx - 260, 1280), (cx - 90, cy + 200), (cx + 90, cy + 200),
               (cx + 260, 1280)], fill=(255, 220, 150, 90))
    # traveller mid-step through the ring, half-lit by the portal
    draw_traveller(d, cx - 30, 1000, 300, cloak=(24, 10, 46))
    # rising sparks
    for k in range(14):
        px = cx + ((k * 97) % 500) - 250
        py = 1050 - ((t * 120 + k * 83) % 700)
        rr = 3 + (k % 3)
        d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(255, 230, 160, 220))
    return apply_zoom(img, 1.0 + 0.04 * (t / SHOT_LEN))


def shot_vortex(t):
    """Shot 6 (37.5-45s): nebula vortex close-up, tumbling chrome dodecahedron."""
    neb = nebula([(0.0, (20, 6, 60)), (0.35, (140, 30, 140)),
                  (0.65, (255, 60, 150)), (0.85, (60, 220, 220)),
                  (1.0, (255, 160, 120))], seed=83, ch=8, cw=5)
    arr = neb * 1.05
    arr = draw_stars(arr, make_stars(180, 89), t)
    cx, cy = W // 2, 640
    # vortex swirl: rotating spiral arms drawn as concentric arc bands
    img = to_pil(np.clip(arr, 0, 1))
    d = ImageDraw.Draw(img, "RGBA")
    for k in range(5):
        a0 = t * 0.9 + k * math.pi * 2 / 5
        rr = 120 + k * 95
        # spiral arm: arc segment sweeping with radius
        d.arc([cx - rr, cy - rr, cx + rr, cy + rr],
              start=math.degrees(a0), end=math.degrees(a0 + 2.4),
              fill=(255, 120, 200, 170), width=26)
        d.arc([cx - rr - 40, cy - rr - 40, cx + rr + 40, cy + rr + 40],
              start=math.degrees(a0 + 1.2), end=math.degrees(a0 + 2.9),
              fill=(80, 230, 230, 130), width=18)
    arr2 = np.asarray(img, dtype=np.float32) / 255.0
    arr2 = np.clip(arr2 + radial_glow(cx, cy, 500, (255, 120, 190), 0.5), 0, 1)
    img = to_pil(arr2)
    d = ImageDraw.Draw(img, "RGBA")
    # tumbling chrome dodecahedron (wireframe, rotating in 3D)
    phi = (1 + math.sqrt(5)) / 2
    verts = []
    for a, b, c in [(1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
                    (-1, 1, 1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1)]:
        verts.append((a, b, c))
    for a, b, c in [(0, 1 / phi, phi), (0, 1 / phi, -phi), (0, -1 / phi, phi),
                    (0, -1 / phi, -phi), (1 / phi, phi, 0), (1 / phi, -phi, 0),
                    (-1 / phi, phi, 0), (-1 / phi, -phi, 0),
                    (phi, 0, 1 / phi), (phi, 0, -1 / phi),
                    (-phi, 0, 1 / phi), (-phi, 0, -1 / phi)]:
        verts.append((a, b, c))
    # edges: connect vertices closer than 1.3 units
    edges = []
    for i in range(len(verts)):
        for j in range(i + 1, len(verts)):
            dist = math.dist(verts[i], verts[j])
            if dist < 1.35:
                edges.append((i, j))
    ax, ay = t * 0.7, t * 0.5
    pts = []
    for (vx, vy, vz) in verts:
        # rotate about X then Y
        y1 = vy * math.cos(ax) - vz * math.sin(ax)
        z1 = vy * math.sin(ax) + vz * math.cos(ax)
        x2 = vx * math.cos(ay) + z1 * math.sin(ay)
        z2 = -vx * math.sin(ay) + z1 * math.cos(ay)
        s = 240 / (3.4 + z2 * 0.55)
        pts.append((cx + x2 * s, cy + y1 * s))
    # soft halo so the chrome frame reads against the bright vortex
    d.ellipse([cx - 130, cy - 130, cx + 130, cy + 130], fill=(255, 210, 235, 45))
    for (i, j) in edges:
        d.line([pts[i], pts[j]], fill=(240, 248, 255, 255), width=4)
    for (px, py) in pts:
        d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 255, 255, 255))
    return apply_zoom(img, 1.0 + 0.05 * (t / SHOT_LEN))


def shot_starreach(t):
    """Shot 7 (45-52.5s): traveller reaching up toward a bright star, beam of light."""
    sky = vgrad((8, 10, 48), (44, 26, 110), (120, 50, 130))
    neb = nebula([(0.0, (8, 10, 48)), (0.5, (70, 40, 140)),
                  (0.8, (180, 80, 170)), (1.0, (255, 150, 190))], seed=97)
    arr = np.clip(sky * 0.5 + neb * 0.75, 0, 1)
    arr = draw_stars(arr, make_stars(280, 101, ymax=950), t)
    sx, sy = W // 2 + 40, 300
    arr = np.clip(arr + radial_glow(sx, sy, 620, (255, 240, 190), 1.0), 0, 1)
    img = to_pil(arr)
    d = ImageDraw.Draw(img, "RGBA")
    # beam of light from the star down to the traveller's hand
    d.polygon([(sx - 26, sy), (sx + 26, sy), (sx + 90, 1010), (sx - 90, 1010)],
              fill=(255, 240, 190, 70))
    # the bright star: 8-point sparkle
    for k in range(8):
        a = math.pi * k / 4 + 0.2
        L = 150 if k % 2 == 0 else 60
        d.line([(sx, sy), (sx + math.cos(a) * L, sy + math.sin(a) * L)],
               fill=(255, 250, 220, 255), width=6)
    for rr, a in [(90, 70), (55, 140), (30, 255)]:
        d.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], fill=(255, 245, 210, a))
    d.ellipse([sx - 14, sy - 14, sx + 14, sy + 14], fill=(255, 255, 255, 255))
    # ridge silhouette at the bottom
    d.polygon([(0, 1280), (0, 1080), (200, 1030), (420, 1075), (720, 1020),
               (720, 1280)], fill=(10, 6, 30, 255))
    # traveller reaching up
    draw_traveller(d, 400, 1075, 320, arm_up=True)
    # rising particles along the beam
    for k in range(18):
        px = sx + ((k * 113) % 260) - 130
        py = 1000 - ((t * 160 + k * 97) % 720)
        rr = 3 + (k % 3)
        d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(255, 240, 180, 220))
    f = ImageFont.truetype(FONT_BOLD, 40)
    txt = "REACH FOR THE STAR"
    tw = d.textlength(txt, font=f)
    d.text(((W - tw) / 2, 1140), txt, font=f, fill=(235, 245, 255, 255))
    return apply_zoom(img, 1.0 + 0.04 * (t / SHOT_LEN))


def shot_finale(t):
    """Shot 8 (52.5-60s): traveller small before the great sun + full mandala sigil."""
    sky = vgrad((20, 8, 54), (90, 30, 120), (200, 70, 120))
    neb = nebula([(0.0, (20, 8, 54)), (0.45, (100, 40, 140)),
                  (0.75, (220, 80, 150)), (1.0, (255, 150, 140))], seed=113)
    arr = np.clip(sky * 0.5 + neb * 0.8, 0, 1)
    arr = draw_stars(arr, make_stars(220, 127, ymax=700), t)
    cx, cy, r = W // 2, 560, 330
    arr = np.clip(arr + radial_glow(cx, cy, 700, (255, 170, 110), 1.0), 0, 1)
    img = to_pil(arr)
    d = ImageDraw.Draw(img, "RGBA")
    # great sun: golden disc with warm halo rings
    for rr, a in [(r + 120, 40), (r + 70, 70), (r + 30, 110)]:
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(255, 190, 110, a))
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 224, 150, 255))
    d.ellipse([cx - r * 0.8, cy - r * 0.8, cx + r * 0.8, cy + r * 0.8],
              fill=(255, 222, 140, 255))
    # full mandala sigil across the sky, rotating slowly — drawn in deep
    # amber so it reads against the bright disc instead of washing out
    d.ellipse([cx - r * 0.62, cy - r * 0.62, cx + r * 0.62, cy + r * 0.62],
              outline=(200, 120, 30, 255), width=6)
    sigil_ring(d, cx, cy, r * 0.62, t, color=(255, 175, 60), n_glyphs=24, rot=t * 0.12)
    sigil_ring(d, cx, cy, r * 0.42, t, color=(255, 200, 90), n_glyphs=12, rot=-t * 0.2)
    for k in range(12):
        a = t * 0.12 + 2 * math.pi * k / 12
        x1, y1 = cx + math.cos(a) * r * 0.30, cy + math.sin(a) * r * 0.30
        x2, y2 = cx + math.cos(a) * r * 0.62, cy + math.sin(a) * r * 0.62
        d.line([(x1, y1), (x2, y2)], fill=(255, 220, 140, 220), width=3)
    # horizon ridge + tiny traveller before the sun
    d.polygon([(0, 1280), (0, 1000), (180, 950), (380, 1005), (560, 955),
               (720, 1000), (720, 1280)], fill=(12, 7, 32, 255))
    draw_traveller(d, 360, 1000, 210)
    img = chrome_text(img, "ASTRAL AGE", W // 2, 1080, 96)
    return apply_zoom(img, 1.0 + 0.05 * (t / SHOT_LEN))


SHOTS = [shot_sun, shot_ridge, shot_closeup, shot_pyramid,
         shot_portal, shot_vortex, shot_starreach, shot_finale]


# ---------------------------------------------------------------- audio
# Original ambient synth: pad chords Am9 - Fmaj7 - Cmaj9 - Gadd9 (15 s each),
# gentle pentatonic arpeggio sparkle, low sine drone. Synthesized in numpy.
CHORDS = [
    [110.00, 130.81, 164.81, 196.00, 246.94],   # Am9
    [87.31, 110.00, 130.81, 164.81],           # Fmaj7
    [130.81, 164.81, 196.00, 246.94, 293.66],  # Cmaj9
    [98.00, 123.47, 146.83, 220.00],           # Gadd9
]
PENTA = [440.00, 523.25, 587.33, 659.25, 783.99, 880.00]


def synth_audio(path="audio.wav"):
    n = int(SR * DUR)
    t = np.arange(n, dtype=np.float32) / SR
    out = np.zeros(n, dtype=np.float32)
    # pad: one chord per 15 s, 2 s crossfades
    for ci, freqs in enumerate(CHORDS):
        start, end = ci * 15.0, (ci + 1) * 15.0
        seg = np.zeros(n, dtype=np.float32)
        for f in freqs:
            seg += np.sin(2 * np.pi * f * t)
            seg += 0.35 * np.sin(2 * np.pi * f * 2.0 * t + 0.4)
            seg += 0.12 * np.sin(2 * np.pi * f * 3.0 * t + 1.1)
        seg /= len(freqs)
        # envelope: 3 s attack, 3 s release, with 2 s crossfade edges
        env = np.ones(n, dtype=np.float32)
        env *= np.clip((t - start) / 3.0, 0, 1)
        env *= np.clip((end - t) / 3.0, 0, 1)
        out += seg * env * 0.30
    # arpeggio sparkle: seeded walk up the pentatonic scale, one pluck / 0.45 s
    r = np.random.default_rng(7)
    idx = 2
    tt = 0.5
    while tt < DUR - 1:
        idx = int(np.clip(idx + r.choice([-2, -1, -1, 1, 1, 2]), 0, len(PENTA) - 1))
        f = PENTA[idx]
        i0 = int(tt * SR)
        L = int(0.9 * SR)
        lt = np.arange(L, dtype=np.float32) / SR
        pluck = (np.sin(2 * np.pi * f * lt)
                 + 0.4 * np.sin(2 * np.pi * f * 2 * lt)) * np.exp(-lt * 4.5)
        out[i0:i0 + L] += pluck * 0.10
        tt += 0.45
    # low drone
    out += 0.05 * np.sin(2 * np.pi * 55.0 * t)
    out += 0.02 * np.sin(2 * np.pi * 110.0 * t)
    # master: fade in/out, soft-clip, normalize
    out *= np.clip(t / 1.0, 0, 1) * np.clip((DUR - t) / 1.5, 0, 1)
    out = np.tanh(out * 1.6)
    out /= np.max(np.abs(out)) / 0.85
    stereo = np.stack([out, out], axis=1)
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return path


# ---------------------------------------------------------------- main
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    audio = os.path.join(here, "audio.wav")
    video = os.path.join(here, "video.mp4")
    print("synthesizing audio ...", flush=True)
    synth_audio(audio)
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "pipe:0",
           "-i", audio,
           "-vf", "scale=1080:1920:flags=lanczos",
           "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "160k",
           "-movflags", "+faststart", "-shortest", video]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for fi in range(NFRAMES):
            shot_i = min(fi // int(FPS * SHOT_LEN), N_SHOTS - 1)
            t = (fi % int(FPS * SHOT_LEN)) / FPS
            img = SHOTS[shot_i](t)
            proc.stdin.write(img.tobytes())
            if fi % 240 == 0:
                print(f"frame {fi}/{NFRAMES} (shot {shot_i + 1})", flush=True)
    finally:
        proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        print(f"ffmpeg failed with code {rc}", file=sys.stderr)
        sys.exit(1)
    print(f"wrote {video}", flush=True)


if __name__ == "__main__":
    main()
