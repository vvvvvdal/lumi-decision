#!/usr/bin/env bash
#SBATCH --job-name=lumi-h26
#SBATCH --partition=h100n2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append
# H26: a receita do n10e3 (H24c, âncora de 1024 tokens) mais os pedidos em português de data/h26.
# BRACO = ind (direto + indireto), dir (dois diretos) ou ind2 (ind com 30% de "nenhuma", 2ª tentativa).
# Uso:      sbatch slurm/h26_treino.sbatch ind        -> runs/h18_n10e3_h26_ind
#           SEMENTE=1 sbatch slurm/h26_treino.sbatch ind   -> runs/h18_n10e3_h26_ind_s1
# H27 (sem os traces, que têm a licença do Llama 3.3; a base é runs/h4_log_sem_traces):
#           SEM_TRACES=1 SEMENTE=0 sbatch slurm/h26_treino.sbatch ind2   -> runs/h18_n10e3_h27_ind2
# Sanidade: H18_N=20 sbatch slurm/h26_treino.sbatch ind --novas-cap 300 --max-steps 20 --save-every 10
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; [ -f slurm/config.sh ] || cd "/raid/$USER/lumi-decision"
BRACO="${1:?braço: ind ou dir}"; shift
case "$BRACO" in ind|dir|ind2) ;; *) echo ">> braço inválido: $BRACO"; exit 2 ;; esac
H=h26
if [ "${SEM_TRACES:-0}" = 1 ]; then
  H=h27; export H18_INIT="${H18_INIT:-runs/h4_log_sem_traces/adapter}"; set -- --sources felhen,telepatia "$@"
fi
S="${SEMENTE:-0}"; SUF="_${H}_$BRACO"; [ "$S" = 0 ] || SUF="${SUF}_s$S"
export H18_SUF="$SUF"
# exec: o SIGUSR1 do Slurm tem que chegar ao script que sabe parar o treino
exec bash slurm/h18_ferramentas.sbatch n10e3 --novas-fontes "ferramentas,pedidos_ger_$BRACO" --seed "$S" \
  --ancora-texto-beta 1.0 --ancora-texto-arquivo data/h22/replay_lumi.jsonl --ancora-texto-tokens 1024 "$@"
