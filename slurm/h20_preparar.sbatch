#!/usr/bin/env bash
#SBATCH --job-name=lumi-h20-prep
#SBATCH --partition=h100n2
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# H20 (sem GPU, com internet): baixa o DecisionBank (revisão fixada, 12 partes, sha256 conferido), o MetaTool, e grava
# os dois braços com o mesmo total: data/decisionbank/h20_poucas.jsonl e h20_muitas.jsonl (+ h20_meta.json).
# Uso: sbatch slurm/h20_preparar.sbatch   (depois: cat data/decisionbank/h20_meta.json)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; [ -f slurm/config.sh ] || cd "/raid/$USER/lumi-decision"
source slurm/config.sh
lumi_exec lumi-dados baixar-metatool || echo ">> FALHOU: MetaTool"
lumi_exec python -m lumi_decision.decisionbank baixar || { echo ">> FALHOU: download do DecisionBank"; exit 1; }
lumi_exec python -m lumi_decision.decisionbank preparar || { echo ">> FALHOU: preparar"; exit 1; }
echo ">> pronto"
