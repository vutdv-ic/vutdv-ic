#!/usr/bin/env python3
"""
Colorize anime/manga line art with a hybrid approach:
1. Smooth zone map defines what color each area should be
2. Connected components ensure colors stay within lines
3. Each region samples its color from the zone map at its centroid
"""

import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
from scipy import ndimage
import sys


def build_zone_map(w, h):
    """
    Per-pixel color map using Gaussian zone blending.
    Returns (h, w, 3) float64 array.
    """
    ys = np.arange(h, dtype=np.float64).reshape(-1, 1) / h
    xs = np.arange(w, dtype=np.float64).reshape(1, -1) / w
    ny = np.broadcast_to(ys, (h, w)).copy()
    nx = np.broadcast_to(xs, (h, w)).copy()
    dcx = np.abs(nx - 0.5)

    def g(cy, cx, sy, sx):
        return np.exp(-((ny-cy)**2)/(2*sy**2) - ((dcx-cx)**2)/(2*sx**2))

    # Zone weights
    w_skin = (g(0.37,0.0,0.12,0.11)*4 + g(0.55,0.0,0.03,0.05)*2.5 +
              g(0.43,0.32,0.10,0.07)*2.0 +  # right hand (raised)
              g(0.50,0.25,0.06,0.07)*2.5 +  # left hand
              g(0.55,0.22,0.04,0.06)*2.0 +  # left wrist
              g(0.90,0.08,0.05,0.10)*1.5)   # hands at bottom
    w_hair = (g(0.30,0.28,0.22,0.10)*3 + g(0.65,0.33,0.18,0.08)*2.5) * np.clip((dcx-0.06)/0.10,0,1) * np.clip(1-(dcx-0.32)/0.06,0,1)
    w_crown = g(0.06,0.0,0.04,0.18)*4.5 * np.clip(1-dcx/0.28,0,1) * (ny<0.14).astype(float)
    w_dress = g(0.78,0.0,0.13,0.20)*3.5 * (ny>0.55).astype(float)
    w_jewel = g(0.62,0.0,0.025,0.09)*3
    edge_d = np.minimum(np.minimum(ny,1-ny), np.minimum(nx,1-nx))
    w_bg = np.clip((dcx-0.30)/0.05,0,3.0) + np.clip(0.05-edge_d,0,0.05)*20
    w_bg = np.clip(w_bg, 0, 4.0)

    total = w_skin + w_hair + w_crown + w_dress + w_jewel + w_bg + 0.001

    # Colors
    hp = np.sin(ny*20+nx*8)*0.08
    cs = 0.94+0.06*np.sin(nx*55+ny*35)
    dp = np.sin(ny*14+nx*5)*0.10
    js = 0.92+0.08*np.sin(nx*40+ny*30)
    p1 = np.sin(nx*25+1)*np.cos(ny*25+0.5)

    colors = {
        'skin': (255, 224, 196),
        'hair_base': (232, 192, 102),
        'crown_base': (240, 202, 72),
        'dress_base': (132, 70, 180),
        'jewel_base': (234, 200, 84),
    }

    bg_r = np.where(p1>0.3, 235, np.where(p1>0, 228, np.where(p1>-0.3, 215, 180)))
    bg_g = np.where(p1>0.3, 185, np.where(p1>0, 205, np.where(p1>-0.3, 198, 215)))
    bg_b = np.where(p1>0.3, 205, np.where(p1>0, 232, np.where(p1>-0.3, 232, 195)))

    cmap = np.zeros((h,w,3), dtype=np.float64)
    for ci, (sr,hr,cr,dr,jr,br) in enumerate([
        (colors['skin'][0], colors['hair_base'][0]*(0.92+hp), colors['crown_base'][0]*cs,
         colors['dress_base'][0]*(0.90+dp), colors['jewel_base'][0]*js, bg_r),
        (colors['skin'][1], colors['hair_base'][1]*(0.92+hp), colors['crown_base'][1]*cs,
         colors['dress_base'][1]*(0.90+dp), colors['jewel_base'][1]*js, bg_g),
        (colors['skin'][2], colors['hair_base'][2]*(0.92+hp), colors['crown_base'][2]*cs,
         colors['dress_base'][2]*(0.90+dp), colors['jewel_base'][2]*js, bg_b),
    ]):
        cmap[:,:,ci] = (w_skin*sr + w_hair*hr + w_crown*cr +
                        w_dress*dr + w_jewel*jr + w_bg*br) / total

    return np.clip(cmap, 0, 255)


def colorize_lineart(input_path, output_path):
    img = Image.open(input_path).convert("RGB")
    w, h = img.size
    gray = np.mean(np.array(img, dtype=np.float64), axis=2)

    # Line detection
    line_thresh = 148
    line_strength = np.clip((line_thresh - gray) / line_thresh, 0, 1)
    is_line = gray < line_thresh

    print(f"Image: {w}x{h}")

    # Build smooth zone map
    print("Building zone color map...")
    zone_map = build_zone_map(w, h)
    zm_img = Image.fromarray(np.clip(zone_map, 0, 255).astype(np.uint8))
    zm_img = zm_img.filter(ImageFilter.GaussianBlur(radius=max(w,h)//16))
    zone_map = np.array(zm_img, dtype=np.float64)

    # Connected components for precise region coloring
    print("Finding regions...")
    dilated = ndimage.binary_dilation(is_line, iterations=1)
    labeled, n = ndimage.label(~dilated)
    print(f"Found {n:,} regions")

    centroids = ndimage.center_of_mass(~dilated, labeled, range(1, n+1))

    # Color each region using zone map color at centroid
    colored = np.ones((h,w,3), dtype=np.float64) * 245
    print("Coloring regions from zone map...")
    for i, (cy, cx) in enumerate(centroids):
        lid = i + 1
        icy, icx = int(round(cy)), int(round(cx))
        icy = max(0, min(h-1, icy))
        icx = max(0, min(w-1, icx))

        color = zone_map[icy, icx]

        mask = labeled == lid
        ys, xs = np.where(mask)
        if len(ys) == 0:
            continue

        rng = np.random.RandomState(lid)
        noise = 0.97 + 0.06 * rng.random(len(ys))

        for c in range(3):
            colored[ys, xs, c] = color[c] * noise

    colored = np.clip(colored, 0, 255)

    # Composite: color fill + dark lines
    print("Compositing...")
    result = np.copy(colored)
    for c in range(3):
        result[:,:,c] = result[:,:,c] * (1 - line_strength) + 12 * line_strength

    # Depth from original grayscale
    shading = 0.83 + 0.17 * (gray / 255.0)
    for c in range(3):
        result[:,:,c] *= shading

    result = np.clip(result, 0, 255).astype(np.uint8)
    out = Image.fromarray(result)

    # Post-processing
    out = out.filter(ImageFilter.GaussianBlur(radius=0.3))
    out = ImageEnhance.Color(out).enhance(1.40)
    out = ImageEnhance.Contrast(out).enhance(1.12)
    out = ImageEnhance.Sharpness(out).enhance(1.35)
    out = ImageEnhance.Brightness(out).enhance(1.03)

    out.save(output_path, quality=95)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    inp = sys.argv[1] if len(sys.argv) > 1 else "princess_tiara.jpg"
    outp = sys.argv[2] if len(sys.argv) > 2 else "princess_colored.png"
    colorize_lineart(inp, outp)
