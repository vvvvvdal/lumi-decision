#!/usr/bin/env bash
#SBATCH --job-name=lumi-h17
#SBATCH --partition=h100n2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# H26: média das 3 sementes do h26_ind2 e, em seguida, as provas de decisão nela (H17_FONTES como no h17_harness).
# Uso: H17_FONTES="pedidos_pt_a:dev bfcl:dev" sbatch slurm/h26_sopa.sbatch   -> runs/h26_ind2_sopa
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; [ -f slurm/config.sh ] || cd "/raid/$USER/lumi-decision"
source slurm/config.sh
R=runs/h18_n10e3_h26_ind2
lumi_exec python scripts/sopa_adaptadores.py --out runs/h26_ind2_sopa "$R" "${R}_s1" "${R}_s2" || exit 1
exec bash slurm/h17_harness.sbatch lumi_h26_sopa
