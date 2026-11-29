#!/usr/bin/env bash
#SBATCH --job-name=lumi-baixar
#SBATCH --partition=h100n2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# H17: baixa (com internet, sem GPU) o BFCL, os modelos de configs/modelos_h17.toml nas revisões fixadas, exporta
# os chat templates e baixa o LLMRouterBench (1,3 GB) para conferir o formato antes de escrever o loader.
# Uso: sbatch slurm/h17_baixar.sbatch   (depois: tail -40 logs/lumi-baixar-*.out)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; [ -f slurm/config.sh ] || cd "/raid/$USER/lumi-decision"
source slurm/config.sh
lumi_exec lumi-dados baixar bfcl || echo ">> FALHOU: BFCL"
# O download fica num script: lumi_exec junta os argumentos num texto só, e aspas/parênteses quebrariam.
lumi_exec python scripts/baixar_h17.py || echo ">> FALHOU: baixar_h17"
echo ">> pronto"
