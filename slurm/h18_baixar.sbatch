#!/usr/bin/env bash
#SBATCH --job-name=lumi-baixar
#SBATCH --partition=h100n2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# H18: baixa (com internet, sem GPU) ToolACE e glaive-function-calling-v2 nas revisões fixadas para data/ferramentas/
# e grava a auditoria do loader `ferramentas` (descartes, descontaminação contra o BFCL) em
# analises/h18_ferramentas_auditoria.json. Precisa do BFCL em data/bfcl (já baixado na H17).
# Uso: sbatch slurm/h18_baixar.sbatch   (depois: tail -60 logs/lumi-baixar-*.out)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; [ -f slurm/config.sh ] || cd "/raid/$USER/lumi-decision"
source slurm/config.sh
lumi_exec python scripts/baixar_ferramentas.py || { echo ">> FALHOU: baixar_ferramentas"; exit 1; }
echo ">> pronto"
