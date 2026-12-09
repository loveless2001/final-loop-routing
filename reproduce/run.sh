#!/usr/bin/env bash
set -Eeuo pipefail

repro_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repro_data="$repro_root/data"
repro_model="$repro_root/code/.upstream/LoopAhead/assets/models/Ouro-1.4B"

usage() {
    printf '%s\n' 'Usage: ./reproduce/run.sh verify | setup [--existing MODEL_DIR] | smoke OUT | nll OUT | greedy OUT' >&2
    exit 2
}

verify_bundle() {
    (cd "$repro_root" && sha256sum --quiet --check SHA256SUMS)
}

verify_model() {
    if [[ ! -d "$repro_model" ]]; then
        printf '%s\n' 'Stage the pinned Ouro files first with ./reproduce/run.sh setup.' >&2
        return 1
    fi
    (cd "$repro_model" && sha256sum --quiet --check "$repro_root/MODEL_SHA256SUMS")
}

run_native() {
    env -u PYTHONPATH HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
        uv run --isolated --no-project --managed-python --python 3.10 \
        --index https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match \
        --with-requirements "$repro_root/runtime.txt" python -u "$@"
}

nll() {
    run_native routed_lora_pilot.py "$repro_data/math-inputs" "$repro_data/code-inputs" \
        "$repro_data/nll-run/evaluation/token-scores.jsonl" "$repro_data/math-weights" \
        "$repro_data/nll-run/train" "$@"
}

greedy() {
    run_native routed_lora_greedy.py "$repro_data/math-inputs" "$repro_data/code-inputs" \
        "$repro_data/math-weights" "$repro_data/nll-run" "$repro_data/routed-nll" \
        "$repro_data/functional-reference" "$@"
}

case "${1:-}" in
    verify)
        [[ $# == 1 ]] || usage
        verify_bundle
        printf '%s\n' 'Snapshot checksums verified.'
        ;;
    setup)
        verify_bundle
        shift
        if [[ $# == 0 ]]; then
            env -u PYTHONPATH HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
                uv run --isolated --no-project --managed-python --python 3.11 \
                --with huggingface-hub==0.36.0 python "$repro_root/stage_model.py"
        elif [[ $# == 2 && $1 == --existing ]]; then
            python3 "$repro_root/stage_model.py" "$@"
        else
            usage
        fi
        ;;
    smoke|nll|greedy)
        [[ $# == 2 ]] || usage
        repro_mode=$1
        repro_out=$(realpath -m -- "$2")
        if [[ -e "$repro_out" || -L "$repro_out" ]]; then
            printf 'Choose a new output path: %s\n' "$repro_out" >&2
            exit 2
        fi
        verify_bundle
        verify_model
        if [[ -z "${TRITON_LIBCUDA_PATH:-}" && -f /usr/lib/wsl/lib/libcuda.so.1 ]]; then
            export TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib
        fi
        mkdir -p "$(dirname "$repro_out")"
        cd "$repro_root/code"
        if [[ "$repro_mode" == smoke ]]; then
            mkdir "$repro_out"
            nll "$repro_out/nll" --smoke
            greedy "$repro_out/greedy" --smoke
        else
            "$repro_mode" "$repro_out"
            python3 "$repro_root/check_results.py" "$repro_mode" "$repro_out"
        fi
        ;;
    *) usage ;;
esac
