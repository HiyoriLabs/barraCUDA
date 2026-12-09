# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Convert the source illustration into grid-true pixel art and add the wordmark.

Usage: python make_logo.py   (writes the PNGs next to this script)
"""

from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source" / "barracuda-source.png"
CELL = 4  # source pixels per art pixel; the source draws roughly on an 8 px grid
GRID = (1536 // CELL, 1024 // CELL)
COLOURS = 32
README_SCALE = CELL // 2  # README image is 768 px wide
GLYPH = 16 // CELL  # glyph pixel = 8 README pixels
EDGE = 8 // CELL  # outline and shadow = 4 README pixels

# 5x7 glyphs; '#' is ink.
GLYPHS = {
    "B": ["####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."],
    "a": [".....", ".....", ".###.", "....#", ".####", "#...#", ".####"],
    "r": [".....", ".....", "#.##.", "##..#", "#....", "#....", "#...."],
    "C": [".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."],
    "U": ["#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "D": ["###..", "#..#.", "#...#", "#...#", "#...#", "#..#.", "###.."],
    "A": [".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
}
WORD = "BarraCUDA"
COOL = [(255, 255, 255), (186, 240, 250), (90, 210, 230)]  # "Barra": foam
WARM = [(255, 236, 90), (255, 176, 40), (240, 96, 40)]  # "CUDA": sunset
OUTLINE = (8, 10, 40)
SHADOW = (150, 20, 110)


def pixelate(image: Image.Image) -> Image.Image:
    """Quantise at full size, then take each grid cell's most common colour."""
    quantised = image.convert("RGB").quantize(
        COLOURS, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    palette = np.array(quantised.getpalette()[: COLOURS * 3], dtype=np.uint8).reshape(-1, 3)
    index = np.asarray(quantised)
    cell_h, cell_w = index.shape[0] // GRID[1], index.shape[1] // GRID[0]
    cells = index[: GRID[1] * cell_h, : GRID[0] * cell_w].reshape(GRID[1], cell_h, GRID[0], cell_w)
    cells = cells.transpose(0, 2, 1, 3).reshape(GRID[1], GRID[0], -1)
    mode = np.apply_along_axis(
        lambda values: np.bincount(values, minlength=COLOURS).argmax(), 2, cells
    )
    return Image.fromarray(palette[mode].astype(np.uint8), "RGB")


def wordmark_mask() -> tuple[np.ndarray, np.ndarray]:
    """Return the 2x ink mask and a per-column flag for the warm half of the word."""
    columns, warm = [], []
    for position, letter in enumerate(WORD):
        glyph = np.array([[cell == "#" for cell in row] for row in GLYPHS[letter]])
        glyph = glyph.repeat(GLYPH, axis=0).repeat(GLYPH, axis=1)
        gap = np.zeros((glyph.shape[0], GLYPH), dtype=bool)
        columns += [glyph, gap]
        warm += [position >= 5] * (glyph.shape[1] + GLYPH)
    return np.hstack(columns[:-1]), np.array(warm[:-GLYPH])


def dilate(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, EDGE)
    out = np.zeros_like(mask)
    for dy in range(-EDGE, EDGE + 1):
        for dx in range(-EDGE, EDGE + 1):
            out |= padded[
                EDGE + dy : EDGE + dy + mask.shape[0], EDGE + dx : EDGE + dx + mask.shape[1]
            ]
    return out


def draw_wordmark(art: Image.Image, top: int) -> Image.Image:
    pixels = np.array(art)
    glyphs, warm = wordmark_mask()
    height, width = glyphs.shape
    left = (GRID[0] - width) // 2
    # Region holds the outline border plus EDGE more rows/columns for the drop shadow.
    ink = np.zeros((height + 3 * EDGE, width + 3 * EDGE), dtype=bool)
    ink[EDGE : EDGE + height, EDGE : EDGE + width] = glyphs
    outline = dilate(ink)
    shadow = np.zeros_like(outline)
    shadow[EDGE:, EDGE:] = outline[:-EDGE, :-EDGE]
    region = pixels[top - EDGE : top + height + 2 * EDGE, left - EDGE : left + width + 2 * EDGE]
    region[shadow] = SHADOW
    region[outline] = OUTLINE
    bands = np.minimum(np.arange(height) * 3 // height, 2)
    for y, x in zip(*np.nonzero(glyphs), strict=True):
        region[y + EDGE, x + EDGE] = (WARM if warm[x] else COOL)[bands[y]]
    return Image.fromarray(pixels, "RGB")


def main() -> None:
    art = pixelate(Image.open(SOURCE))
    banner = draw_wordmark(art, top=105 * 8 // CELL)
    banner.save(HERE / "barracuda-banner.png")
    banner.resize((GRID[0] * README_SCALE, GRID[1] * README_SCALE), Image.Resampling.NEAREST).save(
        HERE / "barracuda-banner-readme.png", optimize=True
    )
    colours = len(set(banner.get_flattened_data()))
    assert colours <= COLOURS + len(COOL) + len(WARM) + 2, colours
    print(f"banner {banner.size}, {colours} colours")


if __name__ == "__main__":
    main()
