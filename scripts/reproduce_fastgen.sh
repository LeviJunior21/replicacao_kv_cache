#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${HF:=Qwen/Qwen2-0.5B-Instruct}"
: "${CKPT:=$ROOT/checkpoints/$HF/model.pth}"
: "${DEVICE:=}"
: "${PROMPT:=Explique em portugues, em poucas linhas, por que o FastGen escolhe politicas diferentes de KV cache para cabecas de atencao diferentes.}"
: "${PROMPT_FILE:=}"
: "${MAX_NEW_TOKENS:=128}"
: "${CACHE_CONFIGS:=full fastgen}"
: "${PREPARE_MODEL:=1}"
: "${RUN_EVAL:=0}"
: "${TASKS:=rulerniah}"
: "${NUM_SAMPLES:=5}"
: "${INSTALL_DEPS:=0}"
: "${INSTALL_FULL_DEPS:=0}"
: "${PYTHON:=python3}"

if [[ "$INSTALL_DEPS" == "1" ]]; then
  if [[ "$INSTALL_FULL_DEPS" == "1" ]]; then
    "$PYTHON" -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/nightly/
  else
    "$PYTHON" -m pip install \
      PyYAML \
      blobfile \
      datasets \
      evaluate \
      fuzzywuzzy \
      huggingface_hub \
      nltk \
      numpy \
      pandas \
      python-Levenshtein \
      regex \
      rouge-score \
      safetensors \
      scikit-learn \
      sentencepiece \
      tiktoken \
      tqdm \
      transformers
  fi
fi

missing_modules="$("$PYTHON" - <<'PY'
import importlib.util

required = {
    "torch": "torch",
    "yaml": "PyYAML",
    "sentencepiece": "sentencepiece",
    "transformers": "transformers",
    "safetensors": "safetensors",
    "huggingface_hub": "huggingface_hub",
}
missing = [pkg for mod, pkg in required.items() if importlib.util.find_spec(mod) is None]
print(" ".join(missing))
PY
)"

if [[ -n "$missing_modules" ]]; then
  echo "Dependencias Python ausentes: $missing_modules"
  echo "Rode com INSTALL_DEPS=1 ou use PYTHON apontando para uma venv ja preparada."
  exit 1
fi

if [[ ! -f "$CKPT" ]]; then
  if [[ "$PREPARE_MODEL" != "1" ]]; then
    echo "Checkpoint nao encontrado: $CKPT"
    echo "Defina PREPARE_MODEL=1 ou aponte CKPT para um model.pth ja convertido."
    exit 1
  fi

  echo "Baixando e convertendo $HF para $CKPT ..."
  "$PYTHON" scripts/download.py --repo_id "$HF"
  "$PYTHON" scripts/convert_hf_checkpoint.py --checkpoint_dir "$ROOT/checkpoints/$HF"
fi

bench_cmd=(
  "$PYTHON" scripts/fastgen_prompt_benchmark.py
  --checkpoint_path "$CKPT"
  --max_new_tokens "$MAX_NEW_TOKENS"
  --cache_configs
)

for cfg in $CACHE_CONFIGS; do
  bench_cmd+=("$cfg")
done

if [[ -n "$PROMPT_FILE" ]]; then
  bench_cmd+=(--prompt_file "$PROMPT_FILE")
else
  bench_cmd+=(--prompt "$PROMPT")
fi

if [[ -n "$DEVICE" ]]; then
  bench_cmd+=(--device "$DEVICE")
fi

echo "Rodando comparacao por prompt: ${CACHE_CONFIGS}"
"${bench_cmd[@]}"

if [[ "$RUN_EVAL" == "1" ]]; then
  for cfg in $CACHE_CONFIGS; do
    echo "Rodando eval curto para cache_config=$cfg em tasks: $TASKS"
    "$PYTHON" eval.py \
      --cache_config "$cfg" \
      --tasks $TASKS \
      --num_samples "$NUM_SAMPLES" \
      --checkpoint_path "$CKPT" \
      --out_dir "reproduce_fastgen_${cfg}" \
      --overwrite
  done
fi
