#!/usr/bin/env bash
#SBATCH --job-name=lumi-h17
#SBATCH --partition=h100n2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append
# Prova guardada (a metade B dos testes em português), uma vez, só se o ENEM do modelo existe e não deu "degrada".
# As fontes vão no comando, para ficar claro o que está sendo gasto:
#   H17_FONTES="FONTE:dev FONTE:dev" sbatch --dependency=afterok:JOB_DO_ENEM slurm/metade_guardada.sbatch MODELO
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; [ -f slurm/config.sh ] || cd "/raid/$USER/lumi-decision"
M="${1:?modelo de configs/modelos_h17.toml}"
: "${H17_FONTES:?diga as fontes em H17_FONTES}"
R="runs/h19${H19_SUF:-e763}_${M}/resumo.json"
V=$(python3 -c "import json,sys;c=json.load(open(sys.argv[1]))['por_w']['w1']['contra_referencia'];c['geracao']['delta'];print(c['veredito'])" "$R" 2>/dev/null)
case "$V" in
  "não degrada"|inconclusivo) echo ">> ENEM de $M: $V; seguindo" ;;
  *) echo ">> parei sem gastar a prova: ENEM de $M = '${V:-sem veredito}' ($R)"; exit 1 ;;
esac
exec bash slurm/h17_harness.sbatch "$M"
