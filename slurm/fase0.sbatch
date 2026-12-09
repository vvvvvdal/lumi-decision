#!/usr/bin/env bash
#SBATCH --job-name=lumi-anl
#SBATCH --partition=h100n2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Fase 0 do plano de treino (resultados/Em andamento.md), sem GPU e sem treino: conta o "nenhuma" no treino (0a),
# confere se o treino curto repete texto do test (0b), testa correções na inferência (0c), junta o viés de ordem
# dos decision models da H17b (0d) e sorteia erros do "nenhuma" para ler à mão (0e).
# Uso: sbatch slurm/fase0.sbatch   (depois: cat analises/fase0_*.md)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; [ -f slurm/config.sh ] || cd "/raid/$USER/lumi-decision"
source slurm/config.sh
py() { echo ">> $*"; lumi_exec python "$@" || echo ">> FALHOU: $*"; }
py scripts/contar_nenhuma.py --out analises/fase0_nenhuma.md
py scripts/checar_vazamento_h9.py --out analises/fase0_vazamento.md
py scripts/correcoes_inferencia.py --out analises/fase0_correcoes.md
py scripts/erros_nenhuma.py --out analises/fase0_erros_nenhuma.md
# 0d: a tabela principal da H17b tem o viés de ordem de cada modelo (coluna "viés")
{ echo "# Fase 0d: viés de ordem no BFCL (de analises/h17b_bfcl.md)"; echo
  grep -m1 "^| fonte | família | modelo | n |" analises/h17b_bfcl.md; echo "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"
  grep -E "^\| bfcl \| \(todas\) \| [a-z0-9_]+ \| [0-9]+ \|" analises/h17b_bfcl.md; } > analises/fase0_vies_decisores.md \
  || echo ">> FALHOU: 0d (rode antes slurm/analise_h17.sbatch)"
echo ">> pronto"
