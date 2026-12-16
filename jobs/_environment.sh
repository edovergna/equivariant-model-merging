# Sourced by the paper launchers after switching to the repository root.
if [[ -n ${EQUI_MM_PYTHON:-} ]]; then
    PYTHON=$EQUI_MM_PYTHON
else
    module load 2023 Python/3.11.3-GCCcore-12.3.0
    source "${EQUI_MM_ENV:-${HOME}/.venvs/equi-mm}/bin/activate"
    PYTHON=python
fi
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
