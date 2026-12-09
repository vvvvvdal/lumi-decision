# Em andamento

Planos escritos antes de rodar. Quando um termina, o resultado vai para `Experimentos.md`.

## Próximos passos: como treinar o Lumi para decidir bem (plano de 08/12)

A perda e o RL já não rendem (H4 a H15). Os decision models que ganham do Lumi no BFCL (H17b) usam CE simples e uma
temperatura, como eu; a diferença é dado: de 1,6M a 17M exemplos, de 100 a 200+ datasets, com "nenhuma" fabricado
em ~10% das perguntas e dados de ferramenta (glaive, ToolACE). A literatura vai no mesmo sentido (Hammer
2410.04587, When2Call 2504.18851, PIF 2406.01026, PriDe 2309.03882, ProMoT 2211.00635). Ordem:

### Fase 0: diagnóstico sem treino (`slurm/fase0.sbatch`)

- 0a. Quanto "nenhuma" existe no treino do `h4_log` (`scripts/contar_nenhuma.py`). Se for raro, explica o −5,1 no
  `live_irrelevance`.
- 0b. O treino curto (H9 em diante) tira grupos do `descartado`, que nas reservadas do Felhen é texto do `test`
  (`scripts/checar_vazamento_h9.py`). O `dev` está limpo, porque as análises tiram esses grupos dos dois lados; o
  risco é para o `test`, que ainda não usei. Se houver interseção, corrijo o pool antes de qualquer conta no `test`.
- 0c. Correções na inferência sobre predições que já existem (`scripts/correcoes_inferencia.py`): média das 2 ordens,
  tirar o viés de posição das letras (PriDe com 2 ordens) e um viés no "nenhuma" ajustado no calib. Mostra quanto do
  buraco é só limiar ou viés.
- 0d. Viés de ordem dos decision models da H17b, para comparar com o do Lumi (12,7%).
- 0e. Ler à mão 30 erros do Lumi no "nenhuma" do BFCL (`scripts/erros_nenhuma.py`): a Epoch achou rótulo invertido em
  2 de 5 itens auditados de `irrelevance`.

### H18: ferramentas e "nenhuma" no treino

Dados de escolha de ferramenta de fora do BFCL (ToolACE, glaive), com distratores e "nenhuma" fabricado tirando a
função certa (0%, 10% e 20%), descontaminados contra o BFCL por 13-gramas, treinados a partir do `h4_log` com replay.
Critério: BFCL total ≥ +3 contra o `lumi_h4` com IC pareado, `live_irrelevance` não pior que o Lumi original, vistas
caem no máximo 1 ponto e ECE piora no máximo 0,02.

### H19: degradação

Medir capacidade geral (perplexidade em texto PT fora do treino e um teste gerativo curto) no Lumi, no `lumi_h4` e no
melhor da H18, e variar o peso do LoRA de 0 a 1 para ver a troca entre decisão e capacidade geral. Responde ao que o
Palhares viu.

### H20: muitas tarefas

Com o mesmo total de exemplos, poucas famílias com muitos exemplos contra muitas famílias com poucos (tasksource),
medindo nas reservadas, no BFCL e no ENEM. A curadoria fica com o Palhares.
