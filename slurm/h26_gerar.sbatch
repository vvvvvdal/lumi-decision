#!/usr/bin/env bash
#SBATCH --job-name=lumi-h26g
#SBATCH --partition=h100n2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# H26: pedidos diretos e indiretos em português escritos por um professor (scripts/gerar_pedidos_pt.py) -> data/h26
# Uso:      sbatch slurm/h26_gerar.sbatch
# Sanidade: sbatch --time=00:30:00 slurm/h26_gerar.sbatch --assuntos 3 --out data/h26s
# Em 2 GPUs: --parte 0/2 --out data/h26_p0 e --parte 1/2 --out data/h26_p1; depois junta os JSONL em data/h26.
# Se cair no meio, o mesmo comando continua. Precisa do venv decisores-26.04 e do modelo já baixado.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; [ -f slurm/config.sh ] || cd "/raid/$USER/lumi-decision"
export LUMI_VENV="/raid/$USER/venvs/decisores-26.04"
source slurm/config.sh
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
lumi_exec python scripts/gerar_pedidos_pt.py "$@"
