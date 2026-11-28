#!/bin/bash
# True-2D OpenFOAM check of r2-0004 at Re 400: same code path as the 3D runs, one empty layer.
cd /d/Source/TeslaValve || exit 1
_ENV=/c/Users/User/.conda/envs/teslavalve; export PATH="$_ENV:$_ENV/Library/bin:$_ENV/Library/usr/bin:$_ENV/Scripts:$PATH"
OUT=runs/of3d/r2-0004_2d_w48
P=runs/sweep/report/r2-0004_params.json
set -o pipefail
echo "=== $(date +%T) mesh 2D"
python tools/of3d.py mesh --params $P --out $OUT --two-d --w-cells 48 || { echo "mesh failed"; exit 1; }
echo "=== $(date +%T) convert"
python tools/of3d.py convert --out $OUT || { echo "convert failed"; exit 1; }
for dir in fwd rev; do
  echo "=== $(date +%T) Re 400 $dir"
  python tools/of3d.py case --out $OUT --re 400 --direction $dir --iterations 3000 --write-interval 250 --np 2 || { echo "case failed"; exit 1; }
  python tools/of3d.py solve --case $OUT/Re400_$dir --np 2 || { echo "solve failed"; exit 1; }
  python tools/of3d.py post --case $OUT/Re400_$dir || { echo "post failed"; exit 1; }
  echo "RUN_DONE 2D Re 400 $dir $(date +%T)"
done
python tools/of3d.py summary --out $OUT
echo "OF2D_W48_ALL_DONE $(date +%T)"
