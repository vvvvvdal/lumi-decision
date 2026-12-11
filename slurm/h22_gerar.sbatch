#!/usr/bin/env bash
#SBATCH --job-name=lumi-h22-gerar
#SBATCH --partition=h100n2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out
# H22: as respostas do Lumi original (sem adaptador) nas provas fora do ENEM, que viram o arquivo da âncora.
# Antes, uma vez: data/h22/provas.jsonl no /raid (scripts/h22_replay.py preparar, no PC).
# Uso:      sbatch slurm/h22_gerar.sbatch                 -> data/h22/replay_lumi.jsonl (+ replay_misto.jsonl)
# Sanidade: H22_N=10 sbatch slurm/h22_gerar.sbatch        -> data/h22/replay_lumi_s.jsonl (10 questões)
# Reentrante: se cair pelo tempo, ressubmeta; pula as questões já feitas.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; [ -f slurm/config.sh ] || cd "/raid/$USER/lumi-decision"
source slurm/config.sh
export HF_HUB_OFFLINE=1
read -r ID REV NAT TPL <<< "$(python3 -c "
import tomllib;v=tomllib.load(open('configs/modelos_h17.toml','rb'))['lumi']
print(v['id'], v['revisao'], int(v['nativo']), v['template'])")"
FLAGS=""; [ "$NAT" = 1 ] && FLAGS="--native"
[ -f data/h22/provas.jsonl ] || { echo ">> falta data/h22/provas.jsonl (rode o 'preparar' no PC e copie)"; exit 1; }
N="${H22_N:-0}"
OUT=data/h22/replay_lumi.jsonl; [ "$N" -gt 0 ] && OUT=data/h22/replay_lumi_s.jsonl
lumi_gpu_smoke || exit 1
lumi_exec python scripts/h22_replay.py gerar --model "$ID" --revision "$REV" --dtype bfloat16 $FLAGS \
  --template "$TPL" --limite "$N" --out "$OUT" || { echo ">> FALHOU (ressubmeta o mesmo comando)"; exit 1; }
if [ "$N" -eq 0 ]; then
  lumi_exec python scripts/h22_replay.py misto || exit 1
fi
echo ">> pronto: $OUT"
