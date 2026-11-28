#!/bin/bash
set -e
# OpenFOAM-14 (openfoam.org, /opt/openfoam14) is already on PATH in the ms-cfd image
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 OMPI_MCA_btl_vader_single_copy_mechanism=none

rm -rf processor* 2>/dev/null || true
decomposePar -force > log.decomposePar 2>&1
mpirun --use-hwthread-cpus -np 10 foamRun -parallel > log.foamRun 2>&1 || mpirun --use-hwthread-cpus -np 10 simpleFoam -parallel > log.simpleFoam 2>&1
reconstructPar -latestTime > log.reconstructPar 2>&1
rm -rf processor*
tail -n 30 log.foamRun 2>/dev/null || tail -n 30 log.simpleFoam
ls

