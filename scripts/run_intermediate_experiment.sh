#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export FIRST_EXPERIMENT_FORCE=1
export FIRST_EXPERIMENT_SAVE_INTERMEDIATE=1
exec "$PROJECT_ROOT/scripts/run_first_experiment.sh" "$@"
