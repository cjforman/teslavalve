#!/bin/bash
# After the w/48 check has finished, run the 2D w/24 case at Re 200 (both ways) on the same two threads.
cd /d/Source/TeslaValve || exit 1
_ENV=/c/Users/User/.conda/envs/teslavalve; export PATH="$_ENV:$_ENV/Library/bin:$_ENV/Library/usr/bin:$_ENV/Scripts:$PATH"
until grep -q "OF2D_W48_ALL_DONE\|failed" runs/of3d/r2-0004_2d_w48/runs.log 2>/dev/null; do sleep 120; done
OUT=runs/of3d/r2-0004_2d
for dir in fwd rev; do
  echo "=== $(date +%T) 2D Re 200 $dir"
  python tools/of3d.py case --out $OUT --re 200 --direction $dir --iterations 2000 --write-interval 250 --np 2 || { echo "case failed"; exit 1; }
  python tools/of3d.py solve --case $OUT/Re200_$dir --np 2 || { echo "solve failed"; exit 1; }
  python tools/of3d.py post --case $OUT/Re200_$dir || { echo "post failed"; exit 1; }
  echo "RUN_DONE 2D Re 200 $dir $(date +%T)"
done
python tools/of3d.py summary --out $OUT
echo "OF2D_RE200_ALL_DONE $(date +%T)"
