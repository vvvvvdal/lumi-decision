#!/usr/bin/env bash
#SBATCH --job-name=lumi-h19
#SBATCH --partition=h100n2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append
# H19 (só avaliação): o LoRA tira capacidade geral do Lumi? Um modelo de configs/modelos_h17.toml (ADAPTADOR, se dado,
# entra no lugar do da tabela). Para cada peso w do adaptador (ΔW -> w·ΔW, WiSE-FT sem treinar): perplexidade no
# FineWeb-2 PT (test), ENEM por geração livre x leitura das letras, e as decisões (felhen/telepatia/traces/bfcl dev).
# Antes, uma vez: data/h19/fineweb2_por_test.jsonl e data/vestbench/enem.jsonl no /raid (ver scripts/h19_degradacao.py).
# Uso:      sbatch slurm/h19_degradacao.sbatch MODELO [ADAPTADOR]   -> runs/h19_<nome> (com adaptador: só w=1)
# Varredura: H19_WS=0,0.25,0.5,0.75,1 sbatch slurm/h19_degradacao.sbatch lumi_h4  (mesma pasta; pula os w já feitos)
# Sanidade: H19_N=5 sbatch slurm/h19_degradacao.sbatch MODELO -> runs/h19s_<nome> (roda antes os testes da H19; 5 docs,
#           5 questões, 5 casos por família; com adaptador, w=0 e 1)
# Confirmação final: H19_SPLIT=confirmar H19_NGEN=819 H19_SUF=c819 (uma vez, receita congelada).
# Mais rápido: H19_NGEN (questões do ENEM, padrão 300), H19_POR_FAMILIA (decisões, padrão 0 = todas), H19_DOCS (256).
# Reentrante: se cair pelo tempo, ressubmeta o mesmo comando. O resumo compara com runs/h19_lumi (ou h19s_lumi) se existir.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; [ -f slurm/config.sh ] || cd "/raid/$USER/lumi-decision"
source slurm/config.sh
export HF_HUB_OFFLINE=1
M="${1:?modelo de configs/modelos_h17.toml}"
read -r ID REV NAT TPL ADP <<< "$(python3 -c "
import tomllib;v=tomllib.load(open('configs/modelos_h17.toml','rb'))['$M']
print(v['id'], v['revisao'], int(v['nativo']), v['template'], v.get('adaptador','-'))")"
NOME="$M"
if [ -n "${2:-}" ]; then
  ADP="${2%/}"; T="$ADP"; [ "$(basename "$T")" = adapter ] && T="$(dirname "$T")"; NOME="${M}_$(basename "$T")"
fi
FLAGS=""; [ "$NAT" = 1 ] && FLAGS="--native"
N="${H19_N:-0}"
WS=""
if [ "$ADP" != "-" ]; then
  [ -f "$ADP/adapter_model.safetensors" ] || { echo ">> não achei $ADP/adapter_model.safetensors"; exit 1; }
  FLAGS="$FLAGS --adapter $ADP"; WS="${H19_WS:-1}"; [ "$N" -gt 0 ] && WS="${H19_WS:-0,1}"
fi
if [ "$N" -gt 0 ]; then
  OUT="runs/h19s_${NOME}"; BASE=runs/h19s_lumi
  EXTRA="--n-docs $N --n-gerativo $N --por-familia $N --overwrite"
else
  OUT="runs/h19${H19_SUF:-}_${NOME}"; BASE="runs/h19${H19_SUF:-}_lumi"  # H19_SUF: outra pasta (ex.: ENEM com 763)
  EXTRA="--n-docs ${H19_DOCS:-256} --n-gerativo ${H19_NGEN:-300} --split-gerativo ${H19_SPLIT:-explorar} --por-familia ${H19_POR_FAMILIA:-0}"
fi
[ -f data/h19/fineweb2_por_test.jsonl ] || { echo ">> falta data/h19/fineweb2_por_test.jsonl (rode o 'preparar' no PC e copie)"; exit 1; }
if [ ! -f data/vestbench/enem.jsonl ]; then
  echo ">> AVISO: data/vestbench/enem.jsonl não está no /raid: ENEM pulado (só perplexidade e decisões)"
  EXTRA="$EXTRA --sem-gerativo"
fi
lumi_gpu_livre || exit 1
lumi_gpu_smoke || exit 1
if [ "$N" -gt 0 ]; then  # na sanidade, os testes da H19 com torch/peft (no PC eles pulam): w = 0 igual à base etc.
  lumi_exec python -m pytest -q tests/test_h19_degradacao.py || { echo ">> testes da H19 falharam"; exit 1; }
fi
lumi_exec python scripts/h19_degradacao.py rodar --model "$ID" --revision "$REV" --dtype bfloat16 $FLAGS \
  --template "$TPL" ${WS:+--ws $WS} $EXTRA --out "$OUT" || { echo ">> FALHOU: $M (ressubmeta o mesmo comando)"; exit 1; }
BARG=""; [ "$OUT" != "$BASE" ] && [ -f "$BASE/meta.json" ] && BARG="--base $BASE"
lumi_exec python scripts/h19_degradacao.py resumo "$OUT" $BARG --out "$OUT/resumo.md" || echo ">> resumo falhou"
echo ">> pronto: $OUT/resumo.md"
