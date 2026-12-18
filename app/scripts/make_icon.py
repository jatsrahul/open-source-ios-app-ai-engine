#!/usr/bin/env python3
"""Draws the AI Engine app icon (1024 px, no transparency) and a small copy for the web UI.

    python3 app/scripts/make_icon.py <ios-appicon-png> <web-png>
"""
import math
import sys

from PIL import Image, ImageDraw, ImageFilter

S = 4096  # drawn at 4x, then downsampled for smooth edges


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def gradient():
    top, bottom = (112, 92, 255), (24, 196, 245)
    small = Image.new("RGB", (256, 256))
    px = small.load()
    for y in range(256):
        for x in range(256):
            t = min(1.0, max(0.0, (x * 0.45 + y * 0.9) / (256 * 1.35)))
            px[x, y] = lerp(top, bottom, t)
    return small.resize((S, S), Image.BICUBIC)


def star(draw, cx, cy, r, fill):
    """Four-point sparkle with curved sides."""
    pts = []
    for i in range(360):
        a = math.radians(i)
        # astroid-like curve: |cos|^3, |sin|^3 gives concave sides
        x = math.copysign(abs(math.cos(a)) ** 3, math.cos(a))
        y = math.copysign(abs(math.sin(a)) ** 3, math.sin(a))
        pts.append((cx + x * r, cy + y * r))
    draw.polygon(pts, fill=fill)


def main(out_ios, out_web):
    img = gradient()
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((S * 0.15, S * 0.05, S * 0.95, S * 0.75), fill=(255, 255, 255, 60))
    glow = glow.filter(ImageFilter.GaussianBlur(S * 0.08))
    img = Image.alpha_composite(img.convert("RGBA"), glow)

    layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    white = (255, 255, 255, 255)
    c0, c1 = S * 0.25, S * 0.75
    w = int(S * 0.028)
    # chip pins
    pin_len, pin_w = S * 0.07, S * 0.045
    for k in range(3):
        p = S * (0.36 + 0.14 * k)
        d.rounded_rectangle((p - pin_w / 2, c0 - pin_len, p + pin_w / 2, c0), radius=pin_w / 2, fill=white)
        d.rounded_rectangle((p - pin_w / 2, c1, p + pin_w / 2, c1 + pin_len), radius=pin_w / 2, fill=white)
        d.rounded_rectangle((c0 - pin_len, p - pin_w / 2, c0, p + pin_w / 2), radius=pin_w / 2, fill=white)
        d.rounded_rectangle((c1, p - pin_w / 2, c1 + pin_len, p + pin_w / 2), radius=pin_w / 2, fill=white)
    # chip body
    d.rounded_rectangle((c0, c0, c1, c1), radius=S * 0.09, fill=(255, 255, 255, 46), outline=white, width=w)
    # sparkles
    star(d, S * 0.5, S * 0.5, S * 0.17, white)
    star(d, S * 0.635, S * 0.365, S * 0.055, white)

    shadow = layer.split()[3].filter(ImageFilter.GaussianBlur(S * 0.012))
    sh = Image.new("RGBA", (S, S), (20, 10, 80, 0))
    sh.putalpha(shadow.point(lambda a: int(a * 0.35)))
    img = Image.alpha_composite(img, sh)
    img = Image.alpha_composite(img, layer)

    final = img.convert("RGB").resize((1024, 1024), Image.LANCZOS)
    final.save(out_ios, optimize=True)
    final.resize((128, 128), Image.LANCZOS).save(out_web, optimize=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
