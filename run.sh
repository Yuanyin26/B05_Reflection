#!/bin/bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Some runtimes append the full evaluation command to the image ENTRYPOINT.
if [[ "${1:-}" == "bash" && ( "${2:-}" == "run.sh" || "${2:-}" == "./run.sh" ) ]]; then
    shift 2
fi

# Respect evaluator-injected capabilities and explicit provider settings.
has_env_file=0
for argument in "$@"; do
    case "$argument" in --env-file|--env-file=*) has_env_file=1 ;; esac
done
# An explicitly selected dotenv file controls its own provider options; do not
# turn shell defaults into process overrides of that file.
if [[ "$has_env_file" == "0" ]]; then
    if [[ -z "${LLM_ENABLE_THINKING:-}" && -z "${LLM_THINKING_MODE:-}" ]]; then
        export LLM_ENABLE_THINKING=0
    fi
    if [[ -z "${LLM_JSON_MODE:-}" ]]; then
        if [[ "${LLM_USE_JSON_SCHEMA:-}" == "1" ]]; then
            export LLM_JSON_MODE=0
        else
            export LLM_JSON_MODE=1
        fi
    fi
fi

# argparse uses the last --config, so an explicit caller override still wins.
exec python3 src/main.py --config configs/submission.toml "$@"
