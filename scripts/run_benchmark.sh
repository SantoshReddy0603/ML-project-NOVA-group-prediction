#!/usr/bin/env bash
# Benchmark stage: model selection studies, tuning, refits on the full training
# split, and the results table. Steps run one at a time (the machine has 7.6 GB);
# each one logs to logs/<step>.log and a failed step does not stop the rest.
# A step whose output file already exists is skipped, and tuning resumes from its
# Optuna database, so the script can be re-run safely after an interruption.
#
#   bash scripts/run_benchmark.sh            # everything still missing
#   bash scripts/run_benchmark.sh tune       # only steps whose name contains "tune"
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONUNBUFFERED=1
# The laptop has 4 performance + 8 efficiency cores; more than 8 threads per
# process is several times slower, so cap the BLAS/OpenMP pools as well.
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=${PY:-python}
mkdir -p logs
FILTER=${1:-}

step() {
  local name=$1 output=$2; shift 2
  [[ -n $FILTER && $name != *$FILTER* ]] && return
  if [[ -e $output ]]; then echo "$(date '+%F %T')  skip   $name  ($output exists)"; return; fi
  echo "$(date '+%F %T')  start  $name"
  local t0=$SECONDS
  if "$PY" "$@" >"logs/$name.log" 2>&1; then
    echo "$(date '+%F %T')  done   $name  ($(( (SECONDS - t0) / 60 )) min)"
  else
    echo "$(date '+%F %T')  FAILED $name  (see logs/$name.log)"
  fi
}

T=results/tuning M=results/metrics
step tree_study results/tuning/decision_tree.json -m nova.models.tree_study
step pca_study  results/tables/pca_summary.json   -m nova.models.pca_study
for m in lightgbm xgboost catboost random_forest adaboost sklearn_gb; do
  step "tune_$m" "$T/$m.json" -m nova.models.tune "$m"
done
step train_baselines "$M/pca_logreg.json" -m nova.models.train majority decision_tree logreg pca_logreg
step train_ensembles "$M/sklearn_gb.json" -m nova.models.train random_forest adaboost sklearn_gb
step train_boosters  "$M/catboost.json"   -m nova.models.train lightgbm xgboost catboost --oof
step results_table   results/results_table.csv \
     -c "from nova.models.evaluate import results_table; print(results_table())"
