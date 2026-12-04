#!/usr/bin/env bash
#SBATCH --job-name=lumi-decisores-amb
#SBATCH --partition=h100n2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
# H17b: um venv separado para os decision models (precisam de transformers 5.19+, flash-linear-attention e os
# pacotes de cada um), sem mexer no venv do Lumi. Usa o mesmo container e o torch dele. Depois baixa os modelos
# nas revisões fixadas. Sem GPU. Uso: sbatch slurm/h17_decisores_ambiente.sbatch
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; [ -f slurm/config.sh ] || cd "/raid/$USER/lumi-decision"
export LUMI_VENV="/raid/$USER/venvs/decisores-26.04"
source slurm/config.sh
apptainer exec --nv -B "$LUMI_RAID:$LUMI_RAID" "$LUMI_IMAGE" bash -euo pipefail -c "
  cd '$LUMI_REPO'
  [ -d '$LUMI_VENV' ] || python -m venv --system-site-packages '$LUMI_VENV'
  source '$LUMI_VENV/bin/activate'
  python -m pip install -q -U pip
  python -m pip install -q 'transformers>=5.19,<6' 'huggingface_hub[cli]' flash-linear-attention jinja2 numpy pillow \
    'decider-ai==1.10.0' 'strands-decider==0.4.0'
  python -m pip install -q --no-build-isolation causal-conv1d==1.6.2.post1 || echo '>> sem causal-conv1d (usa o caminho em PyTorch)'
  python -c 'import torch, transformers; print(\"torch\", torch.__version__, \"transformers\", transformers.__version__)'
  python scripts/baixar_decisores.py
"
echo ">> pronto: $LUMI_VENV"
