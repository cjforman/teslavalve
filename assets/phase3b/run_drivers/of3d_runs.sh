#!/bin/bash
cd /d/Source/TeslaValve || exit 1
_ENV=/c/Users/User/.conda/envs/teslavalve; export PATH="$_ENV:$_ENV/Library/bin:$_ENV/Library/usr/bin:$_ENV/Scripts:$PATH"
OUT=runs/of3d/r2-0004
for re in 400 200; do for dir in fwd rev; do
  echo "=== $(date +%H:%M:%S) Re $re $dir"
  python tools/of3d.py case --out $OUT --re $re --direction $dir --iterations 2500 --write-interval 250 --np 10 2>&1 | tail -n 2
  python tools/of3d.py solve --case $OUT/Re${re}_${dir} --np 10 2>&1 | grep -E "container solve|^Time = |End$|FOAM FATAL" | tail -n 4
  python tools/of3d.py post --case $OUT/Re${re}_${dir} 2>&1 | tail -n 3
  echo "RUN_DONE Re $re $dir $(date +%H:%M:%S)"
done; done
python tools/of3d.py summary --out $OUT 2>&1 | tail -n 6
echo "OF3D_ALL_DONE $(date +%H:%M:%S)"
