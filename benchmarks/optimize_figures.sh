#!/usr/bin/env bash
# Re-optimize benchmark figures for the web AFTER (re)generating them.
#
# matplotlib emits large 24-bit/32-bit PNGs (some >2000 px wide / ~200 KB).
# This caps dimensions to 1400 px (plenty for the furo content column at 2x),
# strips metadata, and quantizes to a 256-colour palette (preserving full
# RGBA transparency via FASTOCTREE when Pillow is used) -- visually lossless
# for the line/scatter/spy plots here, typically ~55% smaller overall.
#
# Already-palettised PNGs within 1400x1400 are skipped so a second run leaves
# every file untouched (byte-idempotent).
#
# Run after any benchmark regeneration:
#     bash benchmarks/optimize_figures.sh
#
# (For true vector output, have the plotting scripts also savefig(..., format=
# "svg") -- the per-op results are cached as JSON in assets/benchmarks/, so the
# figures can be re-plotted to SVG without re-running the benchmarks.)
set -euo pipefail
dir="${1:-$(cd "$(dirname "$0")/../assets/benchmarks" && pwd)}"
py="${PYTHON:-python3}"

file_size() {
  wc -c < "$1" | tr -d ' '
}

before=$(du -sk "$dir" | cut -f1)
n=0

if "$py" -c "import PIL" 2>/dev/null; then
  n=$("$py" - "$dir" <<'PY'
import os, sys
from pathlib import Path
from PIL import Image

root = Path(sys.argv[1])
count = 0
for path in sorted(root.rglob("*.png")):
    before_sz = path.stat().st_size
    tmp = path.with_suffix(".png.tmp")
    try:
        with Image.open(path) as im:
            # Skip already-palettised PNGs within the dimension cap so repeat
            # runs are strictly byte-idempotent.
            if im.mode == "P" and im.width <= 1400 and im.height <= 1400:
                continue
            im.load()
            if im.width > 1400 or im.height > 1400:
                im.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
            has_alpha = im.mode in ("RGBA", "LA") or (
                im.mode == "P" and "transparency" in im.info
            )
            if has_alpha:
                rgba = im.convert("RGBA")
                a_min, _ = rgba.getchannel("A").getextrema()
                if a_min < 255:
                    q = rgba.quantize(
                        colors=256,
                        method=Image.Quantize.FASTOCTREE,
                        dither=Image.Dither.NONE,
                    )
                else:
                    q = rgba.convert("RGB").quantize(
                        colors=256,
                        method=Image.Quantize.MEDIANCUT,
                        dither=Image.Dither.NONE,
                    )
            else:
                q = im.convert("RGB").quantize(
                    colors=256,
                    method=Image.Quantize.MEDIANCUT,
                    dither=Image.Dither.NONE,
                )
            q.save(tmp, format="PNG", optimize=True, compress_level=9)
        if tmp.stat().st_size < before_sz:
            os.replace(tmp, path)
            count += 1
        else:
            tmp.unlink(missing_ok=True)
    except Exception:
        tmp.unlink(missing_ok=True)
print(count)
PY
)
else
  im_cmd=""
  id_cmd=""
  if command -v magick >/dev/null 2>&1; then
    im_cmd="magick"
    id_cmd="magick identify"
  elif command -v convert >/dev/null 2>&1 && command -v identify >/dev/null 2>&1; then
    im_cmd="convert"
    id_cmd="identify"
  else
    echo "needs Pillow (python3 -m pip install pillow) or ImageMagick (magick/convert + identify)" >&2
    exit 1
  fi
  skipped_transparent=0
  while IFS= read -r -d '' f; do
    read -r im_type im_w im_h im_opaque < <($id_cmd -format '%[type] %w %h %[opaque]\n' "$f" | head -n 1)
    # Skip already-palettised PNGs within the dimension cap (byte-idempotent).
    if [[ "$im_type" == Palette* ]] && [ "$im_w" -le 1400 ] && [ "$im_h" -le 1400 ]; then
      continue
    fi
    if [ "$im_opaque" = "False" ] || [ "$im_opaque" = "false" ]; then
      # PNG8 in ImageMagick reduces alpha to 1-bit binary transparency; keep
      # full 8-bit alpha losslessly here (use Pillow for alpha-preserving 256-colour
      # palette quantization).
      "$im_cmd" "$f" -strip -resize '1400x1400>' \
        -define png:compression-level=9 "PNG32:$f.tmp" 2>/dev/null || { rm -f "$f.tmp"; continue; }
      skipped_transparent=$((skipped_transparent+1))
    else
      "$im_cmd" "$f" -strip -resize '1400x1400>' -colors 256 \
        -define png:compression-level=9 "PNG8:$f.tmp" 2>/dev/null || { rm -f "$f.tmp"; continue; }
    fi
    if [ "$(file_size "$f.tmp")" -lt "$(file_size "$f")" ]; then
      mv "$f.tmp" "$f"
      n=$((n+1))
    else
      rm -f "$f.tmp"
    fi
  done < <(find "$dir" -name '*.png' -print0)
  if [ "$skipped_transparent" -gt 0 ]; then
    echo "note: kept smooth 8-bit alpha (PNG32) on $skipped_transparent transparent PNGs; install Pillow for alpha-preserving 256-colour palette quantization" >&2
  fi
fi

after=$(du -sk "$dir" | cut -f1)
echo "optimized $n PNGs in $dir: ${before}K -> ${after}K"
