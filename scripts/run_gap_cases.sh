#!/usr/bin/env bash
# Mesh and run all cases in cases/gap, several serial runs at a time.
#   JOBS=6 ./scripts/run_gap_cases.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${WM_PROJECT_DIR:?Source your OpenFOAM environment first}"

ls -d cases/gap/*/ | xargs -P "${JOBS:-6}" -I{} sh -c \
    'cd "{}" && blockMesh > log.blockMesh 2>&1 && sprayFoam > log.sprayFoam 2>&1 && echo "done {}" || echo "FAILED {}"'
