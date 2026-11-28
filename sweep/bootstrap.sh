#!/usr/bin/env bash
# Bootstrap a Runpod pod for the TeslaValve sweep (Gate 3 answer of 2026-10-29:
# option C, Di_valve time-averaged at Re 400 on the w = 40 lattice, GPU solver).
# Run as root in the pod after copying teslavalve.tar.gz there (the repo without
# runs/ and .git/, made with
#   tar czf teslavalve.tar.gz --exclude runs --exclude .git --exclude __pycache__ -C D:/Source TeslaValve ).
# Usage: bash bootstrap.sh [gpu|cpu]
set -euo pipefail
MODE=${1:-gpu}
cd "${TV_ROOT:-/workspace}" 2>/dev/null || cd /root   # TV_ROOT: put the env on the container disk when /workspace is a network share

if [ ! -d miniforge ]; then
  curl -fsSL https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -o mf.sh
  bash mf.sh -b -p "$PWD/miniforge"
  rm mf.sh
fi
export PATH="$PWD/miniforge/bin:$PATH"

[ -d TeslaValve ] || tar xzf teslavalve.tar.gz --no-same-owner
cd TeslaValve

if ! conda env list | grep -q '^teslavalve '; then
  conda env create -f environment.yml -y
fi
# the refine stage uses optuna when present; the GPU kernel needs the CUDA 12.8 libraries
conda install -n teslavalve -c conda-forge --override-channels -y optuna
if [ "$MODE" = gpu ]; then
  conda install -n teslavalve -c conda-forge --override-channels -y \
    "cuda-version=12.8" cuda-nvvm cuda-nvrtc cuda-cudart cuda-cudart-dev cuda-cudart-static
fi
PY="$PWD/../miniforge/envs/teslavalve/bin/python"
export NUMBA_CUDA_ENABLE_PYNVJITLINK=0

echo "== solver and sweep tests"
"$PY" -m pytest tests/test_lbm.py tests/test_sweep.py -q

mkdir -p runs/sweep
if [ "$MODE" = gpu ]; then
  echo "== CUDA smoke test (step times go into the re-costing)"
  nvidia-smi --query-gpu=name,driver_version --format=csv
  "$PY" -m teslavalve.lbm_cuda | tee runs/cuda_smoke_pod.txt
  echo "== GPU against CPU on the baseline at Re 200, w 20 (must agree to four figures)"
  "$PY" -m teslavalve diodicity --re 200 --w-lat 20 --ext 5 --backend cuda --out runs/check_re200_gpu --no-figures | tail -n 3
fi

BACKEND=$([ "$MODE" = cpu ] && echo cpu || echo cuda)
W=$([ "$MODE" = cpu ] && echo 3 || echo 1)
# the gate for the whole sweep: the baseline at Re 400 on the w = 60 lattice, time-averaged
cat > run_check.sh <<EOF2
#!/usr/bin/env bash
set -euo pipefail
cd "$PWD"
export NUMBA_CUDA_ENABLE_PYNVJITLINK=0
"$PY" -m teslavalve diodicity --re 400 --w-lat 60 --ext 5 --backend $BACKEND --avg-steps 400000 --max-steps 600000 --out runs/base_w60_re400
echo CHECK DONE
EOF2
# the sweep: screen, refine, rescore (top 10 on w = 60 at Re 200, 300, 400), report
cat > run_sweep.sh <<EOF2
#!/usr/bin/env bash
set -euo pipefail
cd "$PWD"
export NUMBA_CUDA_ENABLE_PYNVJITLINK=0
COMMON="--re 400 --backend $BACKEND --avg-steps 400000 --max-steps 600000 --workers $W"
"$PY" -m sweep.run screen  --n 200 --seed 1 --with-baseline --w-lat 40 \$COMMON --out runs/sweep/screen.jsonl
"$PY" -m sweep.run refine  --n 100 --seed 2 --from runs/sweep/screen.jsonl --w-lat 40 \$COMMON --out runs/sweep/refine.jsonl
"$PY" -m sweep.run rescore --top 10 --from runs/sweep/screen.jsonl runs/sweep/refine.jsonl --w-lat 60 \
      --re 400 300 200 --score-re 400 --backend $BACKEND --avg-steps 400000 --max-steps 600000 --workers 1 --out runs/sweep/final.jsonl
"$PY" -m sweep.run report  --from runs/sweep/screen.jsonl runs/sweep/refine.jsonl --out runs/sweep/report
echo SWEEP DONE
EOF2
chmod +x run_check.sh run_sweep.sh
echo "== ready."
echo "   check:  nohup ./run_check.sh > runs/check.log 2>&1 &     (the w = 60 baseline at Re 400; read it before the sweep)"
echo "   sweep:  nohup ./run_sweep.sh > runs/sweep/sweep.log 2>&1 &"
echo "   pull results from the laptop with scp -r root@POD:/workspace/TeslaValve/runs/sweep ."
