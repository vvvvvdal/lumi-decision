# RLCD no Lumi: resumo

O Lumi-4B escolhe uma opção e dá uma probabilidade para cada uma. A ideia do RLCD é treinar para que essa
probabilidade seja honesta (quando diz 70%, acerta 70%), porque aí dá para responder "não sei" nos casos
duvidosos. Os detalhes de cada experimento estão em `Experimentos.md`, e a fase anterior (E0 a M2, de onde
vieram a leitura pelas letras e a receita LoRA) em `Antes do RLCD - E0 a M2.md`.

## A receita que funciona hoje

1. SFT com LoRA (posto 16) usando a perda log, que é uma regra de pontuação própria (H4).
2. Um treino curto na família nova: cerca de 100 exemplos sorteados, mais o mesmo tanto de casos já vistos
   (replay), 3 épocas a partir do adaptador da H4 (H9 e H9r).
3. Recalibrar: temperatura das vistas para as famílias vistas; para a família nova, temperatura e limite do
   "não sei" ajustados com 25 rótulos dela, mirando 10% de erro (H7 e H9b).

Com isso, na matéria nova (média de 3 sementes, alvo de 10% de erro):

| Fonte | Antes (só H4): responde / erra | Receita: responde / erra |
|---|---|---|
| Telepatia (faturas) | 7% / 18% | 72% / 10% |
| Felhen (TCU e checagem de fatos) | 16% / 19% | 35% / 15% |

Na matéria antiga ele quase não esquece (−0,8 ponto na Telepatia) e a calibração continua boa (ECE 0,017 no
Felhen e 0,034 na Telepatia).

## O que cada experimento mostrou

| | Pergunta | Resultado |
|---|---|---|
| H4 | Recompensa de acerto, Brier ou log? | Acerto quebra a calibração (ECE 0,43–0,48 nas reservadas). Log e Brier empatam |
| H5 | "Não sei" como opção, aprendido com RL | Continua calibrado, mas não ganha do limite simples na confiança |
| H6 | RL só com "acertou/errou" | O que estraga é a recompensa, não a falta de gabarito. `bandit_log` recupera 73–86% da calibração |
| H7 | Quantos rótulos para recalibrar a família nova | 25 bastam para a escala; o limite é saber pouco da matéria |
| H8 | Exemplos no prompt | Calibra (ECE 0,104 → 0,029 na Telepatia), mas não ensina |
| H9 | Treino curto com 100 exemplos | Ensina: +11,6 no Felhen e +20,3 na Telepatia |
| H9b | Recalibrar depois do treino curto | Conserta a superconfiança |
| H9r / H9m | Replay ou misturar adaptadores contra o esquecimento | Replay resolve (−0,8 contra −2,1). Misturar ensina menos |
| H9a | Escolher os exemplos em que ele está em dúvida | Empata com sortear |
| H11 / H11b | Raciocinar antes de decidir; escrever a confiança | Fica superconfiante e escreve "100" quase sempre. Trilha encerrada |
| H12 | Perda do Clef (label smoothing + Brier) | Pior na calibração |
| H12b | Qual peça faz o quê | O smoothing estraga a calibração; o Brier dá +2,2 na Telepatia nova |
| H12c | `log_brier` dentro da receita | Empata; o ganho some depois do treino curto |
| H13 | Treinar com o texto do prompt variado | Mais robusto a prompt novo; na matéria nova, +3,9 na Telepatia e −1,8 no Felhen |
| H13b | Receita com prompt variado | Não entra: perde 6 pontos de cobertura no prompt de sempre |
| H14 / H14b | Ajustar o treino curto | k = 300 com 6 épocas: o Felhen responde 45% em vez de 35% (3 sementes), mas as vistas perdem 1,1 ponto, 0,1 acima do limite. Ainda não entra |
| H13c | O Lumi original no prompt novo | Cai mais que o nosso (−17,7 contra −2,9 nas vistas do Felhen). Parte da queda pode ser o formato "(A)" da variante |
| H17 | O Lumi escolhendo ferramenta e modelo, contra Qwen3-4B, Gemma 4 e LFM | Na ferramenta (BFCL), empata no acerto (79,9%) e é o único calibrado (ECE 0,07 contra 0,20+): decide sozinho 82% dos casos acertando 86%. No roteamento, ninguém acerta acima do acaso sem treino. Com o `h4_log` empata no total: +4,3 ao escolher a função e −5,1 ao dizer que nenhuma serve |
| H15 | RLCD do Clef (crédito parcial + referência) | Empata; a versão por amostragem dá o mesmo que a exata |
| H16 | Mais famílias em português | Não passou: +4,8 nas reservadas da Telepatia e −3,5 nas do Felhen. O ganho parece vir da semelhança da tarefa, não do idioma |
| H17b | O Lumi contra decision models do mesmo porte no BFCL | Não passou: o `decider-4b` acerta +7,1 e o `d1-2B` +6,0; só o Clef-flash empata. Eles também são calibrados e acertam mais quando decidem sozinhos. Pode haver contaminação com o BFCL |
| H18 | Dados de ferramenta (ToolACE, glaive) com "nenhuma" no treino | O braço com "nenhuma" de falta de informação dá 89,7% no BFCL (+9,7 sobre o `lumi_h4`, acima do `decider-4b`). Não passou: a ECE piora nas reservadas do Felhen, o "diz nenhuma sem ser" vai a 4,1% e as reservadas da Telepatia perdem 5 pontos. Sem "nenhuma" no treino, cai 10 pontos |
| H19 | O LoRA tira capacidade geral? | Com o adaptador inteiro, sim: −5,2 no ENEM com geração. A perplexidade quase não muda. No `lumi_h4`, com metade do peso não vi queda e ficam 85% do ganho. No `n10e10` metade do peso ainda perde 2,7 no ENEM (inconclusivo) e dá 86,8% no BFCL |
| H18c | Nomes de função mascarados (33%) | Não passou: as reservadas da Telepatia caem 2,5 em vez de subir; o BFCL fica igual (89,9%) |
| H19b | Peso do adaptador com as 763 questões do ENEM | Nenhum peso passa a regra: w = 0,25 perde −0,7 [−2,4; +1,0], w = 0,5 perde −1,7 [−3,7; +0,4] |
| BFCL-PT | O BFCL com o pedido em português | O ganho vale: 88,8% contra 79,6% do `lumi_h4` (+9,2) |
| H21 | Âncora em texto (KL para o Lumi) no treino | A perplexidade volta a zero, mas o ENEM por letras ainda cai 5,3. Não passou. Com β = 1 melhora a calibração nas reservadas do Felhen |
| H22 | Âncora nas respostas do próprio Lumi em provas fora do ENEM | Melhor até agora: o ENEM por letras volta (−0,3) e o com geração cai só 1,5 [−3,5; +0,3], com o BFCL em 89,8%. Ainda inconclusivo pelo critério. Melhora as reservadas do Felhen (+2,6) e a ECE delas |
| H22b | A H22 com 3 sementes; decisores em português | Passou: o ENEM com geração cai em média 1,2 (nenhuma semente degrada) e o BFCL fica em 89,4%. O ganho nas reservadas não se repete. Em português o Lumi segue +2,3 à frente do `decider-4b` |
| Confirmação | A H22 na metade intocada do ENEM (819 questões) | Passou: média +0,2 nas 3 sementes, nenhuma degrada. O Lumi decision com ferramentas fica em 89,4% no BFCL sem perder no ENEM |

## Ele sabe o que não sabe?

Depende de qual "não sei". Com o limite na confiança, depois do treino curto, sim: nas faturas novas ele erra
10% do que responde e erraria 47% do que passa adiante, e a confiança separa acerto de erro dentro da mesma
família (AUROC 0,83 na Telepatia e 0,75 no Felhen; antes do treino curto era 0,59). Ainda assim, metade do que
ele passa adiante ele teria acertado.

O que ele não faz é perceber quando falta informação. Na `regra_beneficio`, com o "não sei" como opção (H5), ele
responde "não sei" em 36% dos casos com documento faltando e em 40% dos casos sem documento faltando, ou seja,
reage a "caso complicado", não a "falta informação". Com o limite na confiança isso ainda não foi testado.

## Por que o RL não ganhou

A decisão é lida dos logits das letras numa passada só, então a perda log já dá o gradiente exato. O RL estima
esse mesmo gradiente por amostragem e só acrescenta ruído; por isso empatou na H5 e na H6. RL só faz diferença
quando há algo amostrado e não derivável no caminho, como um raciocínio em texto. Testei isso nos pilotos
H11 e H11b: com raciocínio ele acerta menos (0,636 contra 0,727) e fica confiante demais, então parei essa
trilha. O Lumi oficial pensando, sem adaptador, nunca foi medido.

## Comparação com o Clef

O Clef (Cloudflare) também lê a decisão direto das opções e usa base congelada + LoRA. A perda deles não ganhou
da minha (H12 a H12c). A parte de dados (prompts variados) deixou o Lumi mais robusto, mas com custo (H13 e
H13b). O RLCD deles (crédito parcial na escala e penalidade de referência) não tem fórmula publicada; a minha
versão empatou com a receita (H15).

## Limites

- Tudo no `dev`; o `test` oficial não foi usado.
- Os números valem para o prompt de sempre. Com um prompt nunca visto, a Telepatia cai de 72% para 50% (H13b), e o Lumi original cai ainda mais (H13c).
- Só 3 famílias reservadas (2 do Felhen e 1 da Telepatia), e as vistas da Telepatia têm só 84 grupos.
- Vários braços têm só a semente 0 (H5 na comparação com o limite, parte da H6, H8, H9m e H9a).
- Na `factck_veracidade` o Lumi só chuta "falso" (95% das respostas); o acerto de 67% é o da classe mais comum.
  A `juristcu_area` aprendeu de verdade.

## Em aberto

- Próximos passos (Fase 0, H18 a H20), em `Em andamento.md`.
- Confirmar a receita no `test` oficial e com mais famílias reservadas.
- Robustez ao texto do prompt: talvez misturar mais o prompt de sempre no treino, ou usar muito mais variantes.
- Testar se o "não sei" pela confiança percebe falta de informação (a `regra_beneficio`, com
  `scripts/analise_falta_info_fatores.py`).
- Repetir o RL de abstenção (H5) depois do treino curto.
- Ideia guardada: GEPA (arXiv 2507.19457) para reescrever a descrição da tarefa nova com 25 rótulos e depois
  destilar no Lumi. O paper não testou classificação com modelo pequeno, e a H8 sugere que informação no prompt
  calibra mas não ensina.
