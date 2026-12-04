#!/usr/bin/env bash
#SBATCH --job-name=lumi-anl
#SBATCH --partition=h100n2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# H14b: k = 300 com 6 épocas nas 3 sementes, contra o h9r_k100 (resultados/Experimentos.md, H14b).
# Uso: sbatch slurm/analise_h14b.sbatch   (depois: cat analises/h14b_*.md)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; [ -f slurm/config.sh ] || cd "/raid/$USER/lumi-decision"
source slurm/config.sh
py() { echo ">> $*"; lumi_exec python "$@" || echo ">> FALHOU: $*"; }
py scripts/h9_recalibrar.py --base h9r_k100 --novo h14_k300_ep6 --sementes 0,1,2 --excluir-tambem h9r_k100 --out analises/h14b_receita.md
py scripts/onde_erra.py --nome h14_k300_ep6 --fontes felhen --out analises/h14b_onde_erra.md
for s in 0 1 2; do n=$([ $s = 0 ] && echo "" || echo "_s$s")
  py scripts/analise_h9.py --base h9r_k100$n --novos h14_k300_ep6$n --excluir-tambem h9r_k100$n --out analises/h14b_acc_s$s.md
done
echo ">> pronto"
