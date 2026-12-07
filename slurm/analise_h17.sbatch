#!/usr/bin/env bash
#SBATCH --job-name=lumi-anl
#SBATCH --partition=h100n2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Análise sem GPU da H17 e H17b (resultados/Experimentos.md): os modelos de configs/modelos_h17.toml e os decision
# models de configs/decisores_h17.toml contra o lumi, no BFCL. Uso: sbatch slurm/analise_h17.sbatch
# (depois: cat analises/h17b_bfcl.md)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; [ -f slurm/config.sh ] || cd "/raid/$USER/lumi-decision"
source slurm/config.sh
echo ">> analise_h17"
lumi_exec python scripts/analise_h17.py --out analises/h17b_bfcl.md || echo ">> FALHOU: analise_h17"
echo ">> pronto"
