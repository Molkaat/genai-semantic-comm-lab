#!/usr/bin/env bash
# Execute the instructor notebooks in place (full settings) so they ship with real outputs,
# and record the measured numbers in results/results.json.
set -euo pipefail
cd "$(dirname "$0")/.."
export SEMCOM_RESULTS_DIR="${SEMCOM_RESULTS_DIR:-results}"
rm -f "$SEMCOM_RESULTS_DIR/results.json"
for nb in instructor/notebooks/nb0*.ipynb; do
  echo "executing $nb"
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 "$nb"
done
echo "numbers saved in $SEMCOM_RESULTS_DIR/results.json"
echo "next: python tools/make_reference_results.py $SEMCOM_RESULTS_DIR/results.json"
