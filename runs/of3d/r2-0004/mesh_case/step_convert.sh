#!/bin/bash
set -e
# OpenFOAM-14 (openfoam.org, /opt/openfoam14) is already on PATH in the ms-cfd image
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 OMPI_MCA_btl_vader_single_copy_mechanism=none

echo "OpenFOAM: $WM_PROJECT_VERSION"
gmshToFoam ../mesh.msh > log.gmshToFoam 2>&1
foamDictionary constant/polyMesh/boundary -entry entry0/symmetry/type -set symmetryPlane
foamDictionary constant/polyMesh/boundary -entry entry0/symmetry/inGroups -set '1(symmetryPlane)'
for p in floor walls; do
  foamDictionary constant/polyMesh/boundary -entry entry0/$p/type -set wall
  foamDictionary constant/polyMesh/boundary -entry entry0/$p/inGroups -set '1(wall)'
done
checkMesh -allGeometry -allTopology > log.checkMesh 2>&1 || true
grep -E "cells:|faces:|points:|Max non-orthogonality|Max skewness|Max aspect ratio|Mesh OK|Failed|\*\*\*" log.checkMesh
postProcess -func writeCellCentres -time 0 > log.writeCellCentres 2>&1
postProcess -func writeCellVolumes -time 0 > log.writeCellVolumes 2>&1
ls 0

