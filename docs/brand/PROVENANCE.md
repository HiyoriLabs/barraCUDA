# BarraCUDA logo provenance

| Item | Value |
|---|---|
| Source | `source/barracuda-source.png`, 1536×1024, AI-generated on 2026-12-06; model not recorded |
| Conversion | `make_logo.py`: 32-colour median-cut quantisation without dithering, then the most common colour in each 4×4 source cell, giving 384×256 art pixels |
| Wordmark | 5×7 glyphs hand-drawn in `make_logo.py`, each glyph pixel 4 art pixels, with a 2-pixel outline and drop shadow; "Barra" in foam colours, "CUDA" in sunset colours |
| Outputs | `barracuda-banner.png` (native 384×256); `barracuda-banner-readme.png` (2× nearest-neighbour, 768×512, shown in the README at its native width so pixels stay sharp) |
| Licence | GPL-3.0-or-later, like the rest of BarraCUDA. Purely AI-generated images may not be protected by copyright in some jurisdictions. |

## Regenerate

```bash
python make_logo.py   # needs Pillow and NumPy
```

With Pillow 13.0.0 and NumPy 2.5.5, the script reproduces the committed PNGs
pixel for pixel. The PNG bytes can differ, because they depend on the zlib
build.
