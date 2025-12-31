#!/bin/bash
set -euo pipefail

if [ $# -lt 3 ]; then
    echo "Usage: $0 MODE REPEAT_COUNT OUT_ROOT [pytest extra args...]" >&2
    echo "  MODE: msprof | msprof-op | msprof-op-sim" >&2
    echo "  REPEAT_COUNT: x (will run x+1 times and delete run_0)" >&2
    echo "  OUT_ROOT: directory to store run_*/ results" >&2
    exit 1
fi

MODE="$1"         # msprof | msprof-op | msprof-op-sim
REPEAT="$2"       # x -> total runs = x+1
OUT_ROOT="$3"     # e.g. prof_short_baseline
shift 3

PYTEST_ARGS="$*"

mkdir -p "${OUT_ROOT}"

for i in $(seq 0 "${REPEAT}"); do
    RUN_DIR="${OUT_ROOT}/run_${i}"
    rm -rf "${RUN_DIR}"

    case "${MODE}" in
        msprof)
            msprof \
              --output="${RUN_DIR}" \
              --application="python3 -m pytest -s -x test_hstu_paged_forward.py ${PYTEST_ARGS}"
            ;;
        msprof-op)
            msprof op \
              --kernel-name="HstuDenseForward" \
              --launch-count=50 \
              --core-id="0|1" \
	      --aic-metrics=PipeUtilization\
              --output="${RUN_DIR}" \
              --application="python3 -m pytest -s -x test_hstu_paged_forward.py ${PYTEST_ARGS}"
            ;;
        msprof-op-sim)
            msprof op simulator \
              --soc-version=Ascend910B4 \
              --kernel-name="HstuDenseForward" \
              --launch-count=1 \
              --core-id="0|1" \
              --application="python3 -m pytest -s -x test_hstu_paged_forward.py ${PYTEST_ARGS}" \
              --output="${RUN_DIR}"
            ;;
        *)
            echo "Unknown MODE: ${MODE}. Use msprof | msprof-op | msprof-op-sim" >&2
            exit 1
            ;;
    esac
done

# 刪掉第一個結果 run_0，留下 run_1..run_REPEAT
rm -rf "${OUT_ROOT}/run_0"
echo "Done. Results are under ${OUT_ROOT}/run_1 .. run_${REPEAT}"

