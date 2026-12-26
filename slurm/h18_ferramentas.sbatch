#!/usr/bin/env bash
#SBATCH --job-name=lumi-h18
#SBATCH --partition=h100n2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append
# H18: continua a LoRA do h4_log com escolha de função (loader `ferramentas`: ToolACE + glaive, descontaminado do
# BFCL) e replay das famílias vistas (um caso visto para cada caso novo, como no H9r). Depois avalia dev e calib de
# felhen, telepatia e traces (vistas e reservadas), calibra, mede o dev de ferramentas e compara com o h4_log.
# O BFCL sai à parte: sbatch slurm/h17_harness.sbatch lumi_h18_BRACO (entradas em configs/modelos_h17.toml).
# BRACO = n<% de "nenhuma" fabricado>[e<% de "nenhuma" natural>][m<% de nomes mascarados>]  ->  runs/h18_BRACO
#         ex.: n0, n10, n20, n10e10 (10% fabricado + 10% falta informação/sem chamada), n10m33
# Uso:      sbatch slurm/h18_ferramentas.sbatch n10 [args extras do lumi-treino, ex.: --novas-cap 3000]
# Sanidade: H18_N=20 sbatch slurm/h18_ferramentas.sbatch n10 --novas-cap 300 --max-steps 20 --save-every 10
#           -> runs/h18s_n10 (20 passos; avalia 20 casos por família; sem comparação com o h4_log)
# H21 (âncora em texto, KL para o Lumi original em FineWeb-2 PT):
#           sbatch slurm/h18_ferramentas.sbatch n10e10 --ancora-texto-beta 0.1   -> runs/h18_n10e10_b01
#           (H18_SUF=_x troca o sufixo; com beta > 0 e sem o arquivo da âncora, falha logo no começo do job)
# Reentrante como o e3_lora_h2: perto do limite de tempo salva o checkpoint; ressubmeta o MESMO comando.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; [ -f slurm/config.sh ] || cd "/raid/$USER/lumi-decision"
source slurm/config.sh
export HF_HUB_OFFLINE=1
BRACO="${1:?braço: n0, n10, n20, n10e10 ou n10m33}"; shift
if [[ ! "$BRACO" =~ ^n([0-9]+)(e([0-9]+))?(m([0-9]+))?$ ]]; then echo ">> braço inválido: $BRACO (ex.: n10, n10e10, n10m33)"; exit 2; fi
NENHUMA=$(LC_ALL=C awk "BEGIN{print ${BASH_REMATCH[1]}/100}")
ESCLARECER=$(LC_ALL=C awk "BEGIN{print ${BASH_REMATCH[3]:-0}/100}")
MASCARA=$(LC_ALL=C awk "BEGIN{print ${BASH_REMATCH[5]:-0}/100}")
INIT="${H18_INIT:-runs/h4_log/adapter}"   # H27: a base sem os traces
# H21: âncora em texto. Lê --ancora-texto-beta / --ancora-texto-arquivo dos argumentos extras (que vão inteiros ao
# treino) só para checar o arquivo e nomear a pasta; com beta > 0 o sufixo padrão é _b<beta sem ponto> (0.1 -> _b01).
BETA=0; ANCORA=data/h19/fineweb2_por_ancora.jsonl; prev=""
for a in "$@"; do
  case "$prev" in --ancora-texto-beta) BETA="$a";; --ancora-texto-arquivo) ANCORA="$a";; esac
  case "$a" in --ancora-texto-beta=*) BETA="${a#*=}";; --ancora-texto-arquivo=*) ANCORA="${a#*=}";; esac
  prev="$a"
done
ANCORA_ON=$(LC_ALL=C awk "BEGIN{print ($BETA > 0) ? 1 : 0}") || { echo ">> --ancora-texto-beta inválido: $BETA"; exit 2; }
SUF="${H18_SUF-}"
if [ "$ANCORA_ON" = 1 ]; then
  [ -f "$ANCORA" ] || { echo ">> --ancora-texto-beta $BETA, mas falta o arquivo da âncora: $ANCORA"; exit 2; }
  # H22: outro arquivo de âncora entra no nome (ex.: _b1_replay_lumi), para não cair na pasta da H21
  [ -n "$SUF" ] || { SUF="_b${BETA//./}"; [ "$ANCORA" = data/h19/fineweb2_por_ancora.jsonl ] || SUF="${SUF}_$(basename "$ANCORA" .jsonl)"; }
fi
N="${H18_N:-0}"
if [ "$N" -gt 0 ]; then
  OUT="runs/h18s_$BRACO$SUF"; SEL="--per-family $N"; DEV="--per-family $N"
else
  OUT="runs/h18_$BRACO$SUF"; SEL=""; DEV="--per-family ${H18_DEV:-500}"
fi
[ -f "$INIT/adapter_model.safetensors" ] || { echo ">> falta $INIT/adapter_model.safetensors (adaptador de partida)"; exit 2; }
echo ">> braço $BRACO: nenhuma=$NENHUMA esclarecer=$ESCLARECER mascara=$MASCARA âncora_beta=$BETA -> $OUT"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv
lumi_gpu_livre || exit 1
lumi_gpu_smoke || exit 1

if [ ! -f "$OUT/CONCLUIDO" ]; then
  mkdir -p "$OUT"; rm -f "$OUT/PARAR"   # sobra de uma parada que não chegou a ser atendida
  lumi_exec_bg python -m lumi_decision.lora --out "$OUT" --init-adapter "$INIT" --novas-fontes ferramentas \
    --novas-cap 5000 --novas-replay 1.0 --ferramentas-nenhuma "$NENHUMA" --ferramentas-esclarecer "$ESCLARECER" \
    --ferramentas-mascara "$MASCARA" "$@"
  PID=$LUMI_BG_PID
  # O Apptainer não repassa o SIGUSR1 ao Python (E3 36835); o treino checa o arquivo PARAR a cada passo.
  trap 'echo ">> SIGUSR1: pedindo parada ao treino ($OUT/PARAR)"; touch "$OUT/PARAR"; kill -USR1 $PID 2>/dev/null' USR1
  wait $PID; rc=$?
  while kill -0 $PID 2>/dev/null; do wait $PID; rc=$?; done   # wait volta cedo quando o trap dispara
  trap - USR1
  if [ ! -f "$OUT/CONCLUIDO" ]; then
    # outro programa entrou na placa no meio do treino (23/12): volta à fila e continua do checkpoint
    usado=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "$rc" != 0 ] && [ "${usado:-0}" -ge 1000 ] && lumi_volta_fila "treino caiu (código $rc) com a placa ocupada por outro (${usado} MiB)"
    echo ">> treino não concluiu (código $rc); checkpoint em $OUT/checkpoint — ressubmeta o mesmo comando"
    exit 3
  fi
fi

AVAL="lumi-eval run --backend hf --model ceia-br/lumi-4b --revision 27b30f40b930fd05cee5e1c1f8790f70fa5b816d \
  --dtype bfloat16 --native --adapter $OUT/adapter --orders canonical,reversed --no-generate"
for src in felhen telepatia traces; do
  for split in dev calib; do
    lumi_exec $AVAL --source "$src" --split "$split" $SEL --out "${OUT}_${src}_${split}" \
      || { echo ">> avaliação $src $split falhou"; exit 1; }
  done
  lumi_exec lumi-eval calibrar --calib "${OUT}_${src}_calib" --alvo "${OUT}_${src}_dev" --risco 0.10 \
    || echo ">> calibração de $src falhou"
done
# Sanidade do próprio treino: o dev de ferramentas (amostra por família, com o "nenhuma" padrão do loader, 10%).
lumi_exec $AVAL --source ferramentas --split dev $DEV --out "${OUT}_ferramentas_dev" || echo ">> dev de ferramentas falhou"
if [ "$N" -eq 0 ]; then
  B=runs/h4_log
  lumi_exec lumi-eval h2 --base "${B}_felhen_dev,${B}_telepatia_dev,${B}_traces_dev" \
    --novo "${OUT}_felhen_dev,${OUT}_telepatia_dev,${OUT}_traces_dev" --out "$OUT/h2_vs_h4_log.json" \
    || echo ">> comparação com o h4_log falhou (faltam runs/h4_log_*_dev?)"
fi
echo ">> pronto: $OUT"
