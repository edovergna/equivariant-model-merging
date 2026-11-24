#!/usr/bin/env bash
#SBATCH --job-name=equi-mm-setup
#SBATCH --partition=rome
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=jobs/slurm-%x-%j.out

set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
ENV_DIR="${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}"
CHECK_DIR="${REPO_DIR}/results/environment/setup_${SLURM_JOB_ID}"
if [[ ! -f "${REPO_DIR}/scripts/setup_environment.py" || ! -f "${REPO_DIR}/requirements-cluster.txt" ]]; then
    echo "Submit from the updated repository root" >&2; exit 2
fi
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
python -m venv "${ENV_DIR}"
source "${ENV_DIR}/bin/activate"
python -m pip install --upgrade 'pip==26.2.1' 'setuptools==78.1.0' 'wheel==0.48.0'
export PIP_CONSTRAINT="${REPO_DIR}/requirements-cluster.txt"
export PIP_BUILD_CONSTRAINT="${REPO_DIR}/requirements-cluster.txt"
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
    'torch==2.11.0+cu128' 'torchvision==0.26.0+cu128'
cd "${REPO_DIR}"
export OMP_NUM_THREADS=4
mkdir -p "${CHECK_DIR}"
export MPLCONFIGDIR="${CHECK_DIR}/matplotlib"
python scripts/setup_environment.py
python -m pip freeze > "${CHECK_DIR}/pip-freeze.txt"
python -m unittest tests.test_fit_ablation tests.test_artifact_paths \
    tests.test_residual tests.test_residual_merging -v \
    > "${CHECK_DIR}/tests.log" 2>&1
python - "${CHECK_DIR}" <<'PY'
import json,subprocess,sys
from importlib.metadata import version
from pathlib import Path
import torch
from common.runtime import environment_info
assert version('torch')=='2.11.0+cu128'
assert version('torchvision')=='0.26.0+cu128'
assert torch.version.cuda=='12.8'
check=subprocess.run([sys.executable,'-m','pip','check'],text=True,capture_output=True)
issues=[line for line in check.stdout.splitlines()
        if line!='escnn 1.0.11 requires py3nj, which is not installed.']
if check.returncode and issues:raise RuntimeError('\n'.join(issues))
output=Path(sys.argv[1])
(output/'complete.json').write_text(json.dumps(dict(all_passed=True,
    source_training=False,test_evaluated=False,
    optional_py3nj='omitted; planar C4/D4 do not use SO(3) coefficients',
    environment=environment_info(torch.device('cpu'))),indent=2)+'\n')
PY
echo "Environment ready at ${ENV_DIR}"
echo "Verified setup record: ${CHECK_DIR}/complete.json"
