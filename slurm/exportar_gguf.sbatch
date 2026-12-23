#!/usr/bin/env bash
#SBATCH --job-name=lumi-exporta
#SBATCH --partition=h100n2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Junta o adaptador no Lumi e converte para GGUF Q8 (sem GPU, com internet para o llama.cpp na versão fixada).
# Uso: sbatch slurm/exportar_gguf.sbatch RUN   (ex.: h18_n10e3_h24c_s0)  -> runs/exporta/RUN/{hf/,RUN-Q8_0.gguf}
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; [ -f slurm/config.sh ] || cd "/raid/$USER/lumi-decision"
source slurm/config.sh
R="${1:?run com adapter/}"; OUT="runs/exporta/$R"; LC="$LUMI_RAID/checkpoints/llama.cpp"
COMMIT=7b923e60af99239b876f33c192b736623ab573cf  # llama.cpp v1.2.0
BASE="$HF_HOME/hub/models--ceia-br--lumi-4b/snapshots/27b30f40b930fd05cee5e1c1f8790f70fa5b816d"
[ -d "$LC" ] || git clone -q --depth 1 --branch v1.2.0 https://github.com/ggml-org/llama.cpp "$LC"
[ "$(git -C "$LC" rev-parse HEAD)" = "$COMMIT" ] || { echo ">> llama.cpp em outro commit"; exit 2; }
[ -f "$OUT/hf/model.safetensors" ] || lumi_exec python scripts/juntar_adaptador.py --base "$BASE" --adapter "runs/$R/adapter" --out "$OUT/hf"
export PYTHONPATH="$LC/gguf-py"
lumi_exec python "$LC/convert_hf_to_gguf.py" "$OUT/hf" --outtype q8_0 --outfile "$OUT/$R-Q8_0.gguf"
sha256sum "$OUT/$R-Q8_0.gguf" | tee "$OUT/sha256.txt"; ls -la "$OUT"
echo ">> pronto"
