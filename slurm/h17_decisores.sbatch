#!/usr/bin/env bash
#SBATCH --job-name=lumi-h17d
#SBATCH --partition=h100n2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append
# H17b: um decision model de configs/decisores_h17.toml no BFCL da H17, nas 2 ordens (scripts/h17_decisores.py).
# Uso:      sbatch slurm/h17_decisores.sbatch MODELO          -> runs/h17_MODELO_bfcl
# Sanidade: H17_N=5 sbatch slurm/h17_decisores.sbatch MODELO  -> runs/h17s_MODELO_bfcl_dev (5 casos por família)
# Precisa do venv de slurm/h17_decisores_ambiente.sbatch.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; [ -f slurm/config.sh ] || cd "/raid/$USER/lumi-decision"
export LUMI_VENV="/raid/$USER/venvs/decisores-26.04"
source slurm/config.sh
M="${1:?modelo de configs/decisores_h17.toml}"
read -r ID REV BK <<< "$(python3 -c "
import tomllib;v=tomllib.load(open('configs/decisores_h17.toml','rb'))['$M']
print(v['id'], v['revisao'], v['backend'])")"
N="${H17_N:-0}"
lumi_gpu_livre || exit 1
# Os kernels que o pacote `kernels` baixa do Hub quebram com o torch do container (clef: símbolo indefinido no
# mamba-ssm; d1: o `use_kernelized_func` recusa o código dele). Desligados, o transformers usa o pacote instalado
# (causal-conv1d) ou o caminho em PyTorch. O pplx e o decider rodaram com eles e ficam como estão.
case "$BK" in clef|d1) export USE_HUB_KERNELS=0 ;; esac
[ "$BK" = d1 ] && export H17_SEM_KERNELS=1  # o d1 precisa do pacote kernels escondido (ver scripts/h17_decisores.py)
for src in ${H17_FONTES:-bfcl}; do
  if [ "$N" -gt 0 ]; then OUT="runs/h17s_${M}_${src}_dev"; else OUT="runs/h17_${M}_${src}"; fi
  lumi_exec python scripts/h17_decisores.py "$M" --source "$src" --n "$N" --out "$OUT" || echo ">> FALHOU: $M $src"
done
echo ">> pronto: $M"
