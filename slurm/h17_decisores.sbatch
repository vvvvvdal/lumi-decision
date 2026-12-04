#!/usr/bin/env bash
#SBATCH --job-name=lumi-h17d
#SBATCH --partition=h100n2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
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
SRV=""
if [ "$BK" = http ]; then
  # Servidor System One do próprio modelo (Strands), no mesmo nó; o runner fala com ele em H17_URL.
  CK="$(lumi_exec python scripts/baixar_decisores.py "$M" | awk -v m="$M" '$1==m {print $2}')"
  lumi_exec_bg strands-decider serve "$CK" --port 8008 --device cuda; SRV=$LUMI_BG_PID
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:8008/health >/dev/null && break; sleep 5; done
  export H17_URL=http://127.0.0.1:8008
fi
for src in ${H17_FONTES:-bfcl}; do
  if [ "$N" -gt 0 ]; then OUT="runs/h17s_${M}_${src}_dev"; else OUT="runs/h17_${M}_${src}"; fi
  lumi_exec python scripts/h17_decisores.py "$M" --source "$src" --n "$N" --out "$OUT" || echo ">> FALHOU: $M $src"
done
[ -n "$SRV" ] && kill "$SRV" 2>/dev/null
echo ">> pronto: $M"
