# Experimentos do RLCD no Lumi

Uma seção por hipótese: o resultado, a tabela que sustenta, o critério que escrevi antes de rodar e os limites.
Tudo no `dev`, com IC 95% por bootstrap pareado. As versões longas estão no histórico do git (commit 878fdaf).
O resumo de uma página é o `Resultados finais - RLCD no Lumi.md`.

---

## H4: recompensa de acerto, Brier ou log?

Recompensar só o acerto destrói a calibração. Log e Brier empatam. Mantive a receita do E3 (LoRA r16, 20.350
exemplos, 1 época) e troquei só a perda; temperatura e limiar ajustados no `calib`.

| Felhen | Acc vistas / reservadas | ECE vistas / reservadas | T |
|---|---|---|---:|
| `log` | 0,869 / 0,515 | 0,016 / 0,078 | 1,06 |
| `brier` | 0,872 / 0,521 | 0,020 / 0,057 | 0,98 |
| `acerto` | 0,835 / 0,501 | 0,159 / 0,483 | 5,74 |

Com `acerto` o ótimo é pôr toda a massa numa opção, e o `calib` pede T = 5,74. Com 3 sementes o Brier empata com
o log no Felhen e fica pior em `invoice` (+0,025 de ECE). Em nenhum braço a abstenção transfere: 10% de risco nas
vistas vira 29–35% nas reservadas.

Critério escrito antes de rodar: `acerto` superconfiante; `log` e `brier` honestos. Confirmado.
Limites: `acerto` com uma semente; o mesmo `lr` para as três perdas.

---

## H5: "não sei" como ação aprendida por RL

Mantém a crença honesta, mas não ganha da regra simples de abster pela confiança. Acrescentei a opção "não sei" e
uma perda em três partes (log nas opções normais, REINFORCE só no logit do "não sei", KL para o Lumi sem adaptador).

| λ = 3, semente 0 | Responde | Erro | Erro do `h4_log` no mesmo ponto |
|---|---:|---:|---|
| Felhen vistas | 87% | 0,083 | 0,078 (empate) |
| Felhen reservadas | 67% | 0,480 | 0,411 (pior) |
| Telepatia vistas | 9% | 0,067 | 0,013 (pior) |

Na `regra_beneficio` ele abstém em 31% dos casos de `pedir_documento` e 1,6% em `conceder`, mas dentro de "negar"
abstém igual com ou sem documento faltando (−0,043 [−0,188; +0,114]). Reage a "caso complicado", não a "falta
informação".

Critério escrito antes de rodar: risco menor que o `h4_log` na mesma cobertura, com o IC do lado bom. Não passou.
Limites: a hipótese principal só tem a semente 0; o mesmo λ nas duas fontes.

---

## H6: RL só com "acertou / errou" (bandit)

O que estraga a calibração é a recompensa, não a falta de gabarito. O Lumi sorteia G respostas e só sabe se cada
uma acertou. `bandit_acerto` recompensa o acerto; `bandit_log` recompensa 1/π(a) no acerto (recompensa própria).

| ECE nas reservadas | Felhen | Telepatia |
|---|---:|---:|
| `log` com gabarito (3 sementes) | 0,065 | 0,091 |
| `acerto` com gabarito | 0,483 | 0,425 |
| `bandit_acerto` | 0,457 | 0,372 |
| `bandit_log`, G = 32 (3 sementes) | 0,114 | 0,091 |

O `bandit_log` empata em acurácia com o supervisionado e recupera boa parte da calibração; o custo que sobra (+0,049
no Felhen reservado) vem de casos em que a resposta certa quase nunca é sorteada e não recebe sinal. Mais épocas e
mais exploração não ajudaram.

Critério escrito antes de rodar: H6a (`bandit_acerto` pior que o `h4_log`) confirmada; H6b (`bandit_log` a no
máximo 0,02 de ECE) não.
Limites: G = 8, os cortes e a exploração só na semente 0.

---

## H7: quantos rótulos da família nova bastam para recalibrar?

25 bastam para a escala, mas o "não sei" errado vem de saber pouco da matéria. Sem treino, reajustei temperatura e
limiar por família com k exemplos rotulados (100 sorteios por k).

| | ECE | Responde | Erro |
|---|---:|---:|---:|
| Telepatia, ajuste global | 0,189 | 44% | 0,37 |
| Telepatia, T da família com k = 25 | 0,111 | 14% | 0,19 |
| Telepatia, oráculo | 0,110 | 2% | 0,09 |
| Felhen, oráculo | 0,043 | 12% | 0,10 |

Mesmo com ajuste perfeito, para errar 10% o Lumi só pode responder 12% do Felhen e 2% da Telepatia.

Critério escrito antes de rodar: com k = 25, cobrir metade do caminho até o oráculo e risco ≤ 0,15. Parcial: o
risco só chega lá com k = 50.
Limites: os k exemplos saem do próprio `dev`; o oráculo ajusta e mede no mesmo conjunto.

---

## H8: exemplos no prompt ensinam?

Não ensinam, mas calibram. Coloquei 0, 3 ou 8 casos respondidos da mesma família antes da pergunta.

| | Acc K = 0 → 8 | ECE K = 0 → 8 |
|---|---|---|
| Felhen | 0,511 → 0,526 (empate) | 0,088 → 0,050 (empate) |
| Telepatia | 0,606 → 0,621 (empate) | 0,104 → 0,029 |

Critério escrito antes de rodar: acurácia maior com IC acima de zero em uma fonte. Empate: ensinar exige treino, e
o passo seguinte foi a H9.
Limites: uma semente; no Felhen só cabiam em média 6,2 dos 8 exemplos.

---

## H9: treinar um pouco com a família nova ensina?

Ensina. Foi o primeiro resultado que aumenta a acurácia na matéria nova. Continuei a LoRA do `h4_log` por 3 épocas
com k = 100 grupos de cada família reservada (grupos de treino fora da avaliação), 3 sementes.

| k = 100 | Acc reservadas | ECE reservadas |
|---|---|---|
| Felhen | 0,529 → 0,645 | 0,072 → 0,112 |
| Telepatia | 0,584 → 0,786 | 0,114 → 0,074 |

O IC da acurácia fica acima de zero nas 6 combinações de fonte e semente. Os custos: o Felhen novo fica confiante
demais e as vistas da Telepatia caem 1,5 a 3 pontos.

Critério escrito antes de rodar: acurácia sobe, vistas caem no máximo 1 ponto, ECE piora no máximo 0,02. A
acurácia passou; o esquecimento e a ECE não, o que levou à H9b e à H9r.

### H9b: recalibrar depois do treino curto

Resolve a superconfiança, que era só de escala. Com 100 exemplos para treinar e 25 para calibrar, o Lumi responde
68% das faturas novas errando 10% (antes: 7% errando 18%). Depois da H9, a temperatura das vistas já serve nas
novas; os 25 rótulos servem principalmente para o limiar.

### H9r e H9m: replay ou misturar adaptadores contra o esquecimento

O replay (um caso visto para cada caso novo) resolve. Misturar os adaptadores (w = 0,5) também evita esquecer, mas
ensina menos.

| Δ contra `h4_log` | H9 | Replay (3 sementes) | Mistura w = 0,5 (semente 0) |
|---|---:|---:|---:|
| Telepatia vistas, acc | −2,1 | −0,8 | −0,2 |
| Felhen reservadas, acc | +11,6 | +12,1 | +8,7 |
| Telepatia reservadas, acc | +20,3 | +20,9 | +14,2 |

O replay deixa o Felhen visto superconfiante, e a temperatura global conserta (ECE 0,066 → 0,017).

Critério escrito antes de rodar: vistas da Telepatia a no máximo 1 ponto e ganho a no máximo 3 pontos do da H9. O
replay passou e virou a receita.

### H9a: escolher os exemplos em que ele está em dúvida

Empata com sortear (acurácia +1,9 [−0,7; +4,5] no Felhen e −1,9 [−4,2; +0,3] na Telepatia, k = 25, semente 0).
Não rodei as outras sementes. O que pesa é quantos exemplos: 25 dão cerca de metade do ganho de 100 no Felhen.

Limites da H9: na Telepatia com k = 100 a avaliação fica com 200 grupos; as vistas da Telepatia têm só 84 grupos.

---

## H10: aprender a matéria nova só com "acertou / errou" (não rodada)

Troquei pela H11. Num passo só, com a leitura das letras, o RL apenas estima com ruído o gradiente que a perda log
já dá exato, então no máximo empataria com o `h9r_k100`.

---

## H11 e H11b: raciocinar antes de decidir

Depois de raciocinar ele acerta menos e fica superconfiante. Trilha encerrada em 24/11. Testei o `h4_log` em 88
casos, com raciocínio de até 512 tokens.

| | Sem raciocínio | Com raciocínio |
|---|---:|---:|
| Acurácia | 0,727 | 0,636 |
| Confiança escrita (H11b): AUROC / ECE | — | 0,639 / 0,337 |
| Letras: AUROC / ECE | 0,798 / 0,066 | 0,592 / 0,324 |

A queda vem dos raciocínios cortados (só 65% dos sorteados fecham em 512 tokens). A superconfiança vem dos que
terminam: o texto já diz a resposta e a leitura das letras só copia. Quando escreve a confiança, 85 de 88 números
ficam entre 90 e 100; ele diz cerca de 95% e acerta 64%.

Critério escrito antes de rodar: 80% fechando, queda de no máximo 5 pontos nas vistas, AUROC da confiança escrita
de pelo menos 0,65. Falhou nos três.
Limites: 88 casos, uma semente; o `h4_log` foi treinado com o `<think>` vazio.

---

## H12: a perda do Clef (label smoothing + Brier)

Pior na calibração. Treinei `log_brier` com ε = 0,1 (o Clef não publica os valores), 3 sementes.

| ECE após temperatura | `log` | `clef` |
|---|---:|---:|
| Felhen vistas | 0,014 | 0,028 |
| Felhen reservadas | 0,062 | 0,101 |

A calibração crua piora em 9 das 12 células de ECE, Brier e NLL. O único ganho é +1 a +2 pontos de acurácia na
Telepatia.

Critério escrito antes de rodar: Clef melhor se a ECE ou o Brier das reservadas caísse sem perder acurácia. Deu pior.

### H12b: qual peça faz o quê

O smoothing estraga a calibração (T = 0,81 no Felhen, ECE reservada 0,106) e o Brier traz o ganho (+2,2 na
Telepatia reservada, com a calibração igual à da `log`).

### H12c: `log_brier` dentro da receita

Empata: 72% / 0,101 contra 72% / 0,100 na Telepatia e 35% / 0,149 contra 35% / 0,153 no Felhen. O ganho era em
matéria nunca vista e some depois que o treino curto ensina a matéria. Desde então toda peça nova é testada dentro
da receita.

Limites da H12: ε e pesos sem busca, posto 16 em vez de 256.

---

## H13: variar o texto do prompt no treino

O `h4_log` é frágil a um prompt nunca visto, e treinar com 4 variantes do prompt (`h4_aug`) conserta parte disso.

| Acurácia, pontos | `log`: prompt novo − de sempre | `aug − log`, de sempre | `aug − log`, novo |
|---|---:|---:|---:|
| Felhen vistas | −2,9 | +0,1 | +2,1 |
| Felhen reservadas | −3,0 | −1,8 | −1,0 |
| Telepatia vistas | −4,6 | +1,0 | +2,3 |
| Telepatia reservadas | +2,0 | +3,9 | +2,5 |

No prompt novo, até 75% dos casos do Felhen ficam com menos da metade da probabilidade nas letras no `h4_log`, e
15–34% no `h4_aug`. O +3,9 na Telepatia pode vir só de ver mais formatos.

### H13b: a receita com o prompt variado

Não entra: no prompt de sempre a Telepatia responde 66% em vez de 72%. No prompt nunca visto ela responde 57% em vez
de 50%. Deixar de depender do texto exato custa precisão no texto de sempre.

Critério escrito antes de rodar: no máximo 2 pontos de cobertura a menos no prompt de sempre. Perdeu 6.

### H13c: o Lumi original no prompt novo

Cai mais que o nosso: −17,7 pontos nas vistas do Felhen, contra −2,9 do `h4_log`. A suposição de que a fragilidade
vinha do nosso treino estava errada. Parte da queda pode ser do formato: a variante 4 escreve "(A)" e o primeiro
símbolo que o modelo quer escrever é "(", não a letra (massa nas letras 0,21 a 0,29). Falta testar o mesmo texto com
"A.".

Limites da H13: uma variante de avaliação só, escrita por mim.

---

## Sabe que não sabe

Sim, depois da receita. Na matéria nova, quando responde ele erra 10–16%; quando diz "não sei", erraria 45–47%. A
confiança separa acerto de erro dentro da mesma família, então não reflete só a dificuldade da matéria.

| | Responde | Erro quando responde | Erro no "não sei" | AUROC na família |
|---|---:|---|---|---|
| Telepatia, `h4_log` | 7% | 19% | 43% | 0,59 |
| Telepatia, receita | 72% | 10% [6; 15] | 47% [39; 53] | 0,83 [0,80; 0,85] |
| Felhen, `h4_log` | 16% | 20% | 53% | 0,69 |
| Felhen, receita | 35% | 16% [7; 26] | 45% [38; 53] | 0,75 [0,71; 0,79] |

O preço: metade do que ele passa adiante ele teria acertado.

Critério escrito antes de rodar: erro do "não sei" bem maior, com ICs separados, e AUROC acima de 0,7. Passou; no
Felhen por pouco.
Limites: 3 famílias reservadas. O Felhen deu 35% / 0,149 contra os 37% / 0,15 que eu tinha publicado antes; a
origem do 37% ainda está em aberto.

---

## Onde o Felhen erra

Na `factck_veracidade` ele não aprendeu nada: responde "falso" em 95% dos casos, e o acerto (0,668) é o de chutar a
classe mais comum (0,667). Acerto médio por classe 0,356, e 54 dos 60 "verdadeiro" viram "falso". A `juristcu_area`
aprendeu de verdade (0,644 contra 0,143 da classe mais comum). Análise exploratória, sem critério antes; levou aos
braços equilibrados da H14.

---

## H14 e H14b: ajustar o treino curto

Mais exemplos da família nova é o que ajuda o Felhen. Na triagem (semente 0) testei k = 300, 6 épocas, outros `lr` e
sorteio equilibrado por classe. Só k = 300 com 6 épocas foi para as 3 sementes (H14b).

| Média de 3 sementes | Receita de hoje | k = 300 e 6 épocas |
|---|---|---|
| Felhen: responde / erra | 35% / 0,149 | 45% / 0,152 |
| Telepatia: responde / erra | 72% / 0,101 | 76% / 0,099 |
| `factck`: acerto médio por classe | 0,356 | 0,487 |
| Felhen vistas: acurácia | | −1,1 |

As reservadas do Felhen sobem +7,6, +4,1 e +5,1 pontos nas 3 sementes, todas com IC acima de zero. Mexer no `lr` não
ajudou, e equilibrar as classes sozinho derrubou a acurácia da `factck` (−17 pontos), porque o `dev` continua com 2/3
de "falso".

Critério escrito antes de rodar: Felhen +5 pontos de cobertura com o erro a no máximo 1 ponto, sem perder mais de 1
ponto nas vistas. Passou em tudo menos nas vistas (−1,1). Ainda não entra; o próximo passo é mais replay.

---

## H15: o RLCD do Clef

Empatou. Somei à perda log o crédito parcial na escala e a penalidade de referência,
$L = -\log p(y) - \lambda \sum_a p(a)R(a,y) + \beta\,\mathrm{KL}(p\|p_{\text{ref}})$, com R = 1 no gabarito, 0,5 na
vizinha e 0 no resto, λ = 1, β = 0,02. Versão exata e versão por amostragem (REINFORCE), 3 sementes cada.

| | Felhen responde / erra | `factck`: acerto por classe | `factck`: erros graves |
|---|---|---:|---:|
| Receita | 35% / 0,149 | 0,356 | 30% |
| `rlcd` exata | 35% / 0,149 | 0,346 | 30% |
| `rlcd` amostrada | 35% / 0,150 | 0,353 | 31% |

O crédito parcial não ajuda porque na `factck` o modelo ainda nem separa as classes. A versão amostrada dá o mesmo
que a exata, como na H6: com a leitura derivável, o RL só estima o mesmo gradiente com ruído.

Critério escrito antes de rodar: menos erros graves na `factck` sem perder acurácia nem cobertura. Não caíram.
Limites: um λ e um β só.

---

## H16: mais famílias em português

Não passou. Treinei o `h4_log` com o `eikos_pt` e o `f3` (intenção e emoção em PT) a mais, com os mesmos 508 passos,
para ver se o problema do E3b era o idioma. Uma fonte sobe e a outra cai, e juntas dão quase zero.

| Reservadas (sementes 0 e 1) | `h4_log` | `h4_pt` | Diferença | IC 95% |
|---|---:|---:|---:|---|
| Felhen: acurácia | 52,5% | 49,1% | −3,5 | [−5,3; −1,6] |
| Felhen: ECE | 0,066 | 0,121 | +0,055 | [+0,026; +0,068] |
| Telepatia: acurácia | 57,0% | 61,8% | +4,8 | [+3,6; +6,1] |
| Telepatia: ECE | 0,080 | 0,048 | −0,031 | [−0,047; −0,001] |

Nas vistas empata (−0,4 no Felhen e −0,2 na Telepatia). É o mesmo padrão do F3: as famílias de intenção e emoção
ajudam onde a tarefa reservada se parece com elas (Telepatia) e atrapalham no Felhen. O ganho parece vir da
semelhança da tarefa, não do português.

Critério escrito antes de rodar: ajuda se as reservadas subirem com o IC fora do zero sem perder mais de 1 ponto nas
vistas. As vistas passaram, mas as reservadas não sobem nas duas fontes. Limites: 2 sementes; não separei o
`eikos_pt` do `f3`.

---

## H17: o Lumi no harness

Na escolha de ferramenta (BFCL, 2.368 casos, metade com resposta "nenhuma função serve"), o Lumi original empata no
acerto com os melhores modelos do mesmo porte e é o único com a confiança calibrada. No roteamento entre modelo
pequeno e grande, ninguém acerta melhor que o acaso sem treino. Todos lidos pelas letras, nas 2 ordens.

| BFCL | Lumi | Qwen3-4B | Gemma 4 E4B |
|---|---:|---:|---:|
| Acerto geral | 79,9% | 77,2% | 79,7% |
| Acerto quando existe função certa | 91,4% | 94,4% | 96,9% |
| Acerto quando a certa é "nenhuma" | 66,9% | 58,0% | 60,5% |
| ECE | 0,073 | 0,223 | 0,202 |
| Decide sozinho com confiança ≥ 0,7 | 82%, acerta 86% | 99%, acerta 78% | 100%, acerta 80% |

O Qwen e o Gemma inventam uma função quando nenhuma serve e dizem quase 100% de certeza em tudo. A confiança do Lumi
separa os casos difíceis (AUROC 0,77 contra 0,65 e 0,68). No roteamento (3.239 pedidos do LLMRouterBench), mandar
tudo para o Qwen3-8B acerta 65,5%, tudo para o Qwen3-235B acerta 92,9%, e o AUROC de todos para prever se o pequeno
acerta fica entre 0,47 e 0,59.

Critério escrito antes de rodar: Lumi competitivo se ficar a no máximo 3 pontos do melhor de porte parecido (ficou
acima no geral, a −5,5 quando existe função). Os dois LFM ficaram fora (viés de ordem de 51% e 63%; massa nas letras
0,87 no LFM3). Das ideias do jev-gateway, a checagem dupla e as descrições longas não passaram.

Na primeira rodada o `lumi_h4` deu números idênticos ao Lumi original porque o adaptador não carregava: o Lumi rodou
pelo código remoto, e o treino usa a implementação nativa do transformers, com outros nomes de camada. Corrigi, pus
uma trava que falha se o LoRA vier zerado e rodei os dois de novo pela implementação nativa (o Lumi original foi de
79,9% para 80,1%).

| BFCL | Lumi | Lumi + `h4_log` | Diferença | IC 95% |
|---|---:|---:|---:|---|
| Acerto geral | 80,1% | 80,0% | −0,1 | [−0,9; +0,7] |
| `live_multiple` (existe função certa) | 90,1% | 94,4% | +4,3 | [+3,2; +5,4] |
| `live_irrelevance` (a certa é "nenhuma") | 64,6% | 59,5% | −5,1 | [−6,6; −3,6] |
| Viés de ordem | 12,7% | 8,9% | | |
| ECE | 0,073 | 0,080 | | |

O SFT da H4 ensinou a escolher melhor entre as funções, mas piorou em dizer que nenhuma serve, e no total empata. A
minha suspeita é que no Felhen e na Telepatia quase nunca a resposta certa é "nenhuma das opções"; ainda falta contar.

Limites: BFCL em inglês e público; viés de ordem do Lumi 12,8% contra 4,1% do Gemma.

### H17b: contra decision models do mesmo porte

Não passou: contra modelos feitos só para decidir, o Lumi perde. O melhor de até 4,5B (`decider_4b`) acerta 7,1
pontos a mais, e o critério era ficar a no máximo 3. Cada modelo rodou pelo próprio código, nos mesmos 2.368 casos e
nas mesmas 2 ordens (`scripts/h17_decisores.py`, `slurm/analise_h17.sbatch`, saída em `analises/h17b_bfcl.md`).

| BFCL | Tamanho | Acerto | Diferença para o Lumi | IC 95% | Decide sozinho com confiança ≥ 0,7 |
|---|---|---:|---:|---|---|
| Lumi | 4B | 80,1% | | | 82%, acerta 86% |
| `Mapika/decider-4b` | 4,2B | 87,2% | +7,1 | [+5,9; +8,2] | 91%, acerta 91% |
| `LiquidAI/d1-2B` | 1,9B | 86,1% | +6,0 | [+4,8; +7,2] | 90%, acerta 90% |
| `perplexity-ai/pplx-decider-flash-v1.3` | 4,5B | 83,8% | +3,7 | [+2,5; +4,9] | 95%, acerta 86% |
| `StrandsAgents/strands-decider-E2B-gemma4-v2-2611` | E2B | 82,8% | +2,7 | [+1,7; +3,8] | 88%, acerta 87% |
| `Cloudflare/clef-flash` | 9,4B | 79,4% | −0,7 | [−1,9; +0,5] | 94%, acerta 81% |

Onde o Lumi perde: quando a certa é "nenhuma" (67,3% contra 77,1% do `decider_4b` e 74,6% do `d1`) e quando existe
função certa (91,5% contra 96–97% de todos os decision models). O `h4_log` chega a 95,3% nesse segundo caso, mas cai
no primeiro. A vantagem de calibração da H17 vale contra o Qwen e o Gemma, não contra esses modelos: o `decider_4b`
e o `d1` decidem sozinhos mais casos e acertam mais quando decidem.

Pelo motivo certo? Esses modelos podem ter treinado com dados parecidos com o BFCL. No `multiple` (o mais antigo)
todos empatam com o Lumi (de +0,0 a +1,0), e a diferença aparece no `live_multiple` (+5,5 a +6,9) e nas
categorias de "nenhuma". O `live` é de 2024 e esses modelos são de 2026, então a separação por data não descarta
contaminação.

Troquei o Strands planejado (`hobson-v19`, formato de treino, sem o arquivo que o pacote carrega) pelo E2B v2 da
mesma organização. Para o d1 rodar, escondi o pacote `kernels` do transformers.

Limites: a temperatura é a que cada um publica; o Lumi é lido pelas letras e os outros pelo próprio código. Uma
semente.

No `bfcl_longo` (descrições longas) o `lumi_h4` tinha dado números idênticos ao Lumi: a rodada era de 04/12, anterior
ao conserto do adaptador. Refeita em 07/12 pela implementação nativa, as respostas mudam em 386 de 4.736 e o
resultado repete o do BFCL normal: empate (Lumi 79,9%, `lumi_h4` 80,1%).

## Fase 0: diagnóstico antes de treinar de novo

Sem treino, só com dados e predições que já existiam (`slurm/fase0.sbatch`, saídas em `analises/fase0_*.md`).

**"Nenhuma" quase não existe no treino.** No conjunto do `h4_log` (20.350 casos), a certa é "nenhuma" em 1,1% (219
casos): 0% no Felhen, 3,6% na Telepatia e 30,4% no traces, que tem só 276 casos. Os decision models usam ~10%. Isso
explica o SFT piorar no `live_irrelevance` (H17).

**Não há vazamento no treino curto.** Nas 34 rodadas com `adapt_grupos.json` (H9 a H15), nenhum grupo de treino está
no `test`. O pool pode pegar `descartado`, mas na prática os grupos sorteados vieram todos do `train`. Não mudei o
código.

**Um viés no "nenhuma" fecha quase todo o buraco no BFCL.** Somando b ao logit da opção "nenhuma", com b ajustado
numa metade dos casos e medido na outra:

| BFCL (metade de avaliação) | Acerto | ECE | Acerto com função | Acerto quando é "nenhuma" | Diz "nenhuma" sem ser |
|---|---:|---:|---:|---:|---:|
| `lumi_h4` | 80,3% | 0,077 | 95,5% | 63,7% | 0,2% |
| `lumi_h4` + viés (b = +2,75) | 86,5% | 0,017 | 88,5% | 84,3% | 8,2% |
| Lumi + viés (b = +2,00) | 83,5% | 0,043 | 84,0% | 82,9% | 11,3% |
| `decider-4b` (H17b, sem ajuste) | 87,2% | 0,032 | 96,2% | 77,1% | 1,9% |

No Qwen e no Gemma o mesmo viés quase não muda nada (+0,6 e +0,1), porque eles dão quase 100% para a escolha. O
Lumi sabe que a função não serve, mas dá pouco peso ao "nenhuma", como esperado de quem treinou com 1,1% dele.

Pelo motivo certo? Em parte não: metade do BFCL é "nenhuma", e o b foi ajustado no próprio BFCL, então ele aprende
essa proporção. O preço aparece no "diz nenhuma sem ser", de 0,2% para 8,2%, o erro que o jev-gateway chama de
perigoso. Os decision models não receberam ajuste nenhum. Para valer como receita, o b precisa vir de poucos rótulos
ou de outra fonte.

**Média das 2 ordens:** +1,0 a +1,5 ponto no BFCL e +2,8 na Telepatia, com custo ×2. **PriDe com 2 ordens:** quase
nada (±0,5).

**Viés de ordem.** Os decision models trocam a resposta ao inverter as opções em 0% (Clef), 1,2% a 1,8% (strands,
pplx, d1) e 3,0% (decider). O Lumi troca em 12,7%, o `lumi_h4` em 8,9% e, na Telepatia, o `h4_log` em 24,7%.
Embaralhar a ordem no treino reduz, mas fica de 3 a 10 vezes acima deles. Os decision models também são mais
calibrados que o Lumi no BFCL: ECE 0,032 no decider e 0,061 no d1, contra 0,073 no Lumi.

**Com só 25 rótulos o viés quase não perde.** Ajustando o b com 25 casos do BFCL (`--n-ajuste 25`), o `lumi_h4` vai de
80,3% para 86,2% (b = +2,00), com ECE 0,019. O acerto com função cai menos (95,5% → 92,0%) e o "diz nenhuma sem
ser" sobe para 4,0%. É a mesma ideia da recalibração com 25 rótulos da receita, agora para o "nenhuma". Os 25 rótulos
vêm do próprio BFCL; numa aplicação real, viriam dela.

**Muitos "erros" do "nenhuma" são falta de informação, não falta de função.** Li 22 dos 30 sorteados
(`analises/fase0_erros_nenhuma.md`). Em uns 10, a função escolhida serve para o pedido, mas faltam dados para chamá-la
("I need a therapist" → `FindProvider`; "1 train ticket from Portland to Seattle" → `GetTrainTickets`, sem a data). O
BFCL conta isso como irrelevância, e a nossa opção diz "nenhuma das funções serve para este pedido", o que não é a
mesma pergunta. Em 3 ou 4 o gabarito parece errado (`irrelevance_180`: escala de críquete com
`sports_analyzer.get_schedule`). Nos outros, o "nenhuma" está certo e o Lumi errou.

## H18: ferramentas e "nenhuma" no treino

Não passou pelo critério escrito, mas é o melhor resultado no BFCL até agora. Treino a partir do `h4_log` com casos
de escolha de função do ToolACE e do glaive, mais replay das famílias vistas (`slurm/h18_ferramentas.sbatch`, saídas em
`analises/h18_bfcl.md` e `analises/h18_vistas.md`). Uma semente.

| BFCL (2 ordens, 4.736) | Acerto | Diferença para o `lumi_h4` [IC 95%] | ECE | Com função | Quando é "nenhuma" | Diz "nenhuma" sem ser | Viés de ordem |
|---|---:|---|---:|---:|---:|---:|---:|
| `lumi_h4` | 80,0% | | 0,080 | 95,3% | 62,9% | 0,6% | 8,9% |
| `n0` (0% de "nenhuma") | 70,0% | −10,0 [−11,1; −8,9] | 0,227 | 96,9% | 39,9% | 0,0% | 10,0% |
| `n10` | 83,9% | +3,9 [+3,1; +4,8] | 0,113 | 95,8% | 70,6% | 1,2% | 4,1% |
| `n20` | 84,6% | +4,6 [+3,8; +5,5] | 0,103 | 95,2% | 72,9% | 1,8% | 4,3% |
| `n10e10` (10% fabricado + 10% falta informação) | **89,7%** | **+9,7 [+8,5; +11,0]** | 0,027 | 93,6% | 85,4% | 4,1% | 4,2% |
| `decider_4b` (H17b) | 87,2% | +7,2 [+6,1; +8,2] | 0,032 | 96,2% | 77,1% | 1,9% | 3,0% |

O `n10e10` é o braço que inclui o "nenhuma" de falta de informação: o pedido cortado antes de o assistente pedir os
dados, com a função certa ainda no menu (2.082 casos), e conversas sem chamada (1.469). É o tipo de caso que a leitura
dos erros da Fase 0 achou. No `live_irrelevance` ele vai a 84,7%, contra 64,6% do Lumi e 74,7% do decider.

O `n0` mostra o problema que o Palhares descreveu: treinar escolha de função sem nenhum "nenhuma" faz o modelo nunca
mais dizer "nenhuma" (0,0% de "diz nenhuma sem ser", 39,9% quando é) e cair 10 pontos.

Critério:
- BFCL ≥ +3 contra o `lumi_h4`: passa (+9,7);
- `live_irrelevance` não abaixo do Lumi: passa (84,7% contra 64,6%);
- vistas caem no máximo 1 ponto: passa (Felhen +0,3, Telepatia +4,4, traces +1,4);
- ECE piora no máximo 0,02: **não passa**. Nas reservadas do Felhen vai de 0,078 para 0,125 (+0,047 [+0,021;
  +0,071]). Na Telepatia melhora (−0,038).

Pelo motivo certo? Só em parte:
- o "diz nenhuma sem ser" sobe de 0,6% para 4,1%, e o critério pedia que não subisse. É o mesmo preço do viés com 25
  rótulos da Fase 0 (4,0%), mas com 3 pontos a mais de acerto;
- o ganho vem do "nenhuma". Na escolha da função ele perde um pouco: −1,2 no `multiple` e −1,8 no `live_multiple`
  contra o `lumi_h4`;
- nas reservadas da Telepatia todos os braços perdem de 5 a 7 pontos (n10e10: 60,6% → 55,3%). Como o `n0` perde o
  mesmo, a causa é treinar com ferramentas, não o "nenhuma". O treino puxa o modelo para a tarefa nova e ele transfere
  pior para família que nunca viu.

Não rodei o braço com nomes mascarados (`n10m33`).

## H19: degradação

O adaptador inteiro degrada; metade dele, não. Medi no `lumi_h4` com o peso w do LoRA de 0 a 1, contra o Lumi
original (`slurm/h19_degradacao.sbatch`, saída em `runs/h19_lumi_h4/resumo.md`). Trava: com w = 0 as decisões e a
perplexidade repetem o Lumi; 79% dos textos gerados saem idênticos e o acerto muda −0,2 [−1,0; +0,5]. A linha
w = 0 traz os valores absolutos; as outras, a diferença para ela.

| w | Perplexidade (Δ%) | ENEM com geração (Δ pts) | ENEM por letras (Δ pts) | Felhen vistas | Telepatia vistas | Veredito |
|---|---|---|---|---:|---:|---|
| 0 | 11,149 | 74,0 | 71,8 | 72,3 | 52,0 | não degrada |
| 0,25 | +0,0 [−0,0; +0,1] | +0,3 [−2,3; +3,0] | −0,5 [−2,2; +1,3] | +7,9 | +10,1 | inconclusivo |
| 0,5 | +0,2 [+0,1; +0,3] | +0,0 [−3,3; +3,5] | −2,5 [−4,7; −0,2] | +12,8 | +17,7 | inconclusivo |
| 0,75 | +0,6 [+0,4; +0,7] | −1,5 [−5,0; +2,0] | −3,5 [−5,8; −0,8] | +14,0 | +19,3 | inconclusivo |
| 1 | +1,1 [+0,9; +1,3] | **−5,2 [−8,7; −1,7]** | −5,0 [−7,7; −2,2] | +14,7 | +20,5 | **degrada** |

- O Lumi não esquece o português: a perplexidade sobe só 1,1%, longe do limite de 5%. O que cai é responder questão
  de prova, com ou sem letras.
- Não é só formato: o modelo continua explicando antes de responder (0% de "só a letra"), e a queda aparece também
  na geração livre.
- Com w = 0,5 fica 85% do ganho nas vistas (+12,8 de +14,7 no Felhen; +17,7 de +20,5 na Telepatia) sem perda
  detectável na geração. Os ICs com 300 questões são largos (±3,4), então "inconclusivo" aqui quer dizer "não vi
  queda", não "não há queda".
- No BFCL o peso quase não importa (80,0% a 80,4%).

### H19 no `n10e10`

O `n10e10` degrada mais que o `lumi_h4`, e não existe um peso que fique bom em tudo. Mesma varredura (job 39118,
`runs/h19_lumi_h18_n10e10/resumo.md`). Diferenças contra o Lumi original:

| w | Perplexidade | ENEM com geração | ENEM por letras | BFCL | Felhen vistas | Telepatia vistas | Telepatia reservadas | Veredito |
|---|---|---|---|---:|---:|---:|---:|---|
| 0,25 | +0,1% | +0,7 [−2,2; +3,5] | −1,0 [−2,7; +0,8] | 83,7 (+3,6) | +8,7 | +11,5 | +5,0 | inconclusivo |
| 0,5 | +0,6% | −2,7 [−5,7; +0,2] | −3,3 [−5,5; −1,2] | 86,8 (+6,7) | +13,3 | +20,5 | +5,9 | inconclusivo |
| 0,75 | +1,3% | −2,0 [−5,8; +1,8] | −5,0 [−7,8; −2,0] | 88,8 (+8,7) | +15,1 | +23,7 | +2,9 | inconclusivo |
| 1 | +2,5% | **−4,3 [−8,3; −0,7]** | −6,5 [−9,5; −3,3] | 89,7 (+9,6) | +15,0 | +24,9 | −0,4 | **degrada** |

- Com w = 1 degrada como o `lumi_h4` no ENEM (−4,3 contra −5,2), e a perplexidade sobe o dobro (+2,5% contra +1,1%),
  ainda longe do limite de 5%.
- A perda nas reservadas da Telepatia é do peso cheio. Com w = 0,5 elas ficam 5,9 acima do Lumi, contra −0,4 com
  w = 1. Diminuir o peso recupera parte da transferência.
- Com w = 0,5 o BFCL fica em 86,8%, praticamente o do `decider-4b` (87,2%), mas o ENEM com geração cai 2,7, com o IC
  encostando no zero. No `lumi_h4` o mesmo w = 0,5 não perdia nada; os dados de ferramenta puxam o modelo para mais
  longe.
- Com w = 0,25 quase não há perda (ENEM +0,7, letras −1,0), e ainda ganha +3,6 no BFCL e +5,0 nas reservadas da
  Telepatia.

Pelo motivo certo? Não medi a ECE nem o "diz nenhuma sem ser" por peso; o resumo só traz acerto. Com 300 questões o IC
do ENEM tem ±3 pontos: para decidir entre 0,25 e 0,5 preciso das 763.


## Depois da H18/H19: peso, nomes mascarados, BFCL em português e âncora (10–11/12)

Nada passou no critério escrito antes. O ganho no BFCL se mantém em português; a âncora em texto zera a perplexidade,
mas não segura o ENEM.

### O peso, com as 763 questões

Job 39165, `runs/h19e763_lumi_h18_n10e10/resumo.md`. Diferenças contra o Lumi original:

| w | Perplexidade | ENEM com geração | ENEM por letras | BFCL | ECE Felhen reservadas | "nenhuma" sem ser | Veredito |
|---|---|---|---|---:|---:|---:|---|
| 0,25 | +0,1% | −0,7 [−2,4; +1,0] | +0,1 [−1,0; +1,3] | 83,7 | 0,118 | 2,6% | inconclusivo |
| 0,5 | +0,6% | −1,7 [−3,7; +0,4] | −1,0 [−2,5; +0,5] | 86,8 | 0,115 | 2,6% | inconclusivo |

Pela regra (o maior w com o IC inteiro acima de −2), nenhum passa: o w = 0,25 erra por 0,4 ponto. Fico sem peso
escolhido. Com 763 questões o IC ainda tem ±1,7, então não dá para afirmar que w = 0,25 não perde nada, só que perde
pouco. Com peso menor, o "diz nenhuma sem ser" cai de 4,1% para 2,6%.

### H18c: nomes mascarados não ajudam

`n10e10m33` (job 39167), contra o `n10e10`, sem os grupos do treino:

- reservadas da Telepatia: **−2,5 [−3,3; −1,7]**; o critério pedia +2;
- BFCL: 89,9% (+0,2), viés de ordem 3,8%;
- vistas e reservadas do Felhen: empate.

Não passou. Pelo motivo certo? Era de esperar: as reservadas da Telepatia são de processar fatura, não têm nome de
função nenhum. No Time A o ganho foi em domínio novo de ferramenta; aqui o domínio de ferramenta é o próprio BFCL,
e nele a máscara empata.

### BFCL em português

Jobs 39171–39173 (`bfcl_pt`, 2290 casos × 2 ordens):

| Modelo | Inglês | Português | Δ contra `lumi_h4` no PT |
|---|---:|---:|---|
| `lumi` | 80,1% | 79,3% | −0,3 [−1,2; +0,7] |
| `lumi_h4` | 80,0% | 79,6% | — |
| `n10e10` | 89,7% | 88,8% | +9,2 [+7,9; +10,5] |

O ganho do `n10e10` vale com o pedido em português; perde menos de 1 ponto com a tradução. Não rodei os decisores nele.

### H21: âncora em texto

`n10e10` com β · KL(Lumi ‖ modelo) em FineWeb-2 PT (jobs 39175–39180). H19 com w = 1, 300 questões, contra o Lumi:

| Braço | Perplexidade | ENEM com geração | ENEM por letras | BFCL | Telepatia reservadas | Veredito |
|---|---|---|---|---:|---:|---|
| `n10e10` (β = 0) | +2,5% | −4,3 [−8,3; −0,7] | −6,5 [−9,5; −3,3] | 89,7 | −0,4 | degrada |
| β = 0,1 | +0,6% | −5,5 [−9,0; −1,8] | −6,2 [−9,0; −3,0] | 89,7 | −0,1 | degrada |
| β = 1 | +0,0% | −3,0 [−6,8; +0,8] | −5,3 [−8,2; −2,5] | 89,6 | +0,5 | inconclusivo |

- O KL no texto cai de 0,017 para 0,004 ao longo do treino com β = 1 (com β = 0,1 fica em ~0,018). Mesmos passos e
  mesma velocidade do `n10e10`.
- O BFCL não muda (89,6%), e com β = 1 as reservadas do Felhen melhoram: NLL −0,046 [−0,068; −0,024], ECE de
  `juristcu_area` −0,018 [−0,034; −0,002]. Isso ataca justamente o ponto em que a H18 falhou.
- O critério pedia "não degrada" com w = 1. Não passou.

Pelo motivo certo? É o caso que eu tinha previsto: a perplexidade volta a zero e o ENEM por letras continua −5,3. A
âncora em texto segura a língua, não o jeito de responder prova. O que se perde está na leitura das letras em questão
de múltipla escolha, justamente o formato do treino. O próximo braço é replay com as respostas do próprio Lumi em
questões de prova fora do ENEM.

## H22: replay com as respostas do próprio Lumi (13–15/12)

A âncora da H21 nas respostas que o Lumi original deu a 1497 questões de Comvest, Fuvest, OAB, POSCOMP e Revalida
(jobs 39248–39254). O ENEM fica de fora e serve de teste. H19 com as 763 questões, w = 1, contra o Lumi:

| Braço | Perplexidade | ENEM com geração | ENEM por letras | BFCL | Veredito |
|---|---|---|---|---:|---|
| `n10e10` (β = 0, 300 questões) | +2,5% | −4,3 [−8,3; −0,7] | −6,5 [−9,5; −3,3] | 89,7 | degrada |
| H21, β = 1 (300 questões) | +0,0% | −3,0 [−6,8; +0,8] | −5,3 [−8,2; −2,5] | 89,6 | inconclusivo |
| `h22_prova` | +0,3% | −1,5 [−3,5; +0,3] | −0,3 [−1,9; +1,3] | 89,8 | inconclusivo |
| `h22_misto` | +0,0% | −1,2 [−3,1; +0,8] | −0,7 [−2,5; +0,9] | 89,6 | inconclusivo |

Contra o `n10e10`, sem os grupos do treino, nos dois braços:
- reservadas do Felhen: acerto +2,6 [+0,6; +4,7] e ECE −0,027 [−0,051; −0,006];
- reservadas da Telepatia: +1,5 [+0,6; +2,4];
- vistas: empate.

Pelo critério não passou: o IC do ENEM com geração ainda desce abaixo de −2 (até −3,5). Mas é o melhor resultado até aqui. O ENEM por
letras voltou inteiro, o BFCL ficou igual com o adaptador cheio, e a ECE das reservadas do Felhen, onde a H18 tinha
falhado, melhorou. Com w = 1 a H22 perde menos no ENEM que o `n10e10` com w = 0,5 (−1,7) e mantém os 89,7% do BFCL.

Pelo motivo certo? Voltou o que a âncora cobre diretamente (o formato de letra); a geração voltou só em parte. O
misto não muda nada além de zerar a perplexidade. O Lumi acerta 59% nas provas do replay, então a âncora puxa para
as respostas dele, certas ou não.

### O "diz nenhuma sem ser" com um limite de confiança

Regra de uso, sem treino: se a decisão é "nenhuma" com confiança abaixo do limite, ele passa adiante em vez de
recusar. BFCL, 2500 casos com função e 2236 sem (as duas ordens):

| Limite | `lumi_h4`: nenhuma sem ser | acerta nenhuma | passa adiante | H22: nenhuma sem ser | acerta nenhuma | passa adiante |
|---|---:|---:|---:|---:|---:|---:|
| sem limite | 0,6% | 62,9% | 0% | 4,2% | 85,6% | 0% |
| 0,7 | 0,3% | 53,8% | 4,4% | 1,9% | 80,5% | 3,6% |
| 0,8 | 0,2% | 49,2% | 6,6% | 1,2% | 78,3% | 5,0% |
| 0,9 | 0,2% | 41,1% | 10,5% | 0,8% | 73,7% | 7,4% |

Com limite 0,8, o "nenhuma sem ser" cai de 4,2% para 1,2%, e a H22 ainda acerta 78% dos "nenhuma" (o `lumi_h4`
acertava 63% sem limite), passando adiante 5% dos casos. Ressalva: escolhi o limite olhando o próprio dev, então é
otimista. Para valer, o limite sai do calib.

Refeito sem olhar o teste (17/12, `scripts/analise_nenhuma_limite.py`): divido o dev do BFCL em duas metades por hash do
grupo, escolho o limite na metade A com uma regra fixa (o menor que deixa o "nenhuma sem ser" em até 1,5%) e reporto
na metade B.

| Modelo | Limite (de A) | Nenhuma sem ser em B | Acerta nenhuma em B | Passa adiante em B |
|---|---:|---|---|---:|
| `h22_prova` | 0,80 | 3,9% → 1,1% | 86,2% → 78,7% | 5,0% |
| `h22_prova` semente 1 | 0,80 | 4,6% → 1,6% | | |
| `h22_prova` semente 2 | 0,75 | 4,3% → 1,4% | | |
| `n10e10` | 0,75 | 3,7% → 1,4% | | |
| `decider-4b` | 0,55 | 1,6% → 0,9% | | |
| `lumi_h4` | sem limite | 0,7% | | 0% |
| `d1-2B` | sem limite | 2,2% | | 0% |

Segura na metade nova: com o limite tirado de A, o "nenhuma sem ser" fica perto de 1,5% em B para as três sementes.
No `h22_prova`, o acerto entre os casos que ele decide sobe de 90,0% para 91,1%. O `d1-2B` passou em A sem limite e
fica em 2,2% em B, o que mostra o tamanho do ruído de uma metade.

### H22b: três sementes e os decisores em português (15–16/12)

Jobs 39470–39477. ENEM com 763 questões e w = 1, contra o Lumi:

| Semente | Perplexidade | ENEM com geração | ENEM por letras | BFCL | Veredito |
|---|---|---|---|---:|---|
| 0 | +0,3% | −1,5 [−3,5; +0,3] | −0,3 [−1,9; +1,3] | 89,8 | inconclusivo |
| 1 | +0,4% | −1,3 [−3,2; +0,5] | −0,2 [−1,6; +1,3] | 89,0 | inconclusivo |
| 2 | +0,3% | −0,8 [−2,6; +1,0] | −1,0 [−2,6; +0,5] | 89,4 | inconclusivo |
| média | | **−1,2** | −0,5 | 89,4 | |

**Passou** no critério escrito antes: média −1,2, acima de −2, e nenhuma semente "degrada". A receita congela.

O que não se repetiu: o ganho nas reservadas do Felhen (+2,6 na semente 0) some nas outras duas (−0,4 e +0,6, empate).
A Telepatia reservada varia muito: +1,5, −0,3 e +7,1. Esses ganhos eram da semente, não da âncora.

BFCL em português, as duas ordens:

| Modelo | Inglês | Português | Queda |
|---|---:|---:|---:|
| `n10e10` | 89,7% | 88,8% | −0,9 |
| `decider-4b` | 87,2% | 86,5% | −0,7 |
| `d1-2B` | 86,1% | 85,1% | −1,0 |

Os decisores caem o mesmo que o Lumi com a tradução. Não reforça a suspeita de que viram o BFCL; continua sem
prova para nenhum lado. O Lumi segue à frente em português: +2,3 sobre o `decider-4b`.

### Confirmação final: a metade intocada do ENEM (16–17/12)

As 819 questões "confirmar", usadas pela primeira vez, com a receita congelada (jobs 39574–39577). O Lumi acerta 69,7%
com geração. Diferenças contra ele, w = 1:

| Semente | Perplexidade | ENEM com geração | ENEM por letras | Veredito |
|---|---|---|---|---|
| 0 | +0,3% | −0,7 [−2,5; +1,2] | −0,3 [−1,8; +1,2] | inconclusivo |
| 1 | +0,4% | +0,9 [−0,9; +2,7] | +0,1 [−1,3; +1,5] | não degrada |
| 2 | +0,3% | +0,3 [−1,6; +2,1] | −0,2 [−1,6; +1,1] | não degrada |
| média | | **+0,2** | −0,1 | |

**Passou.** Na metade intocada, o modelo treinado responde o ENEM igual ao Lumi original: média +0,2, duas sementes com
"não degrada" e nenhuma com "degrada". Nas 763 questões de exploração a média tinha sido −1,2; a diferença está dentro
do IC das duas metades.

Resultado final da fase de ferramentas: o Lumi decision com dados de ferramenta e âncora nas próprias respostas acerta
89,4% no BFCL (média de 3 sementes), contra 87,2% do `decider-4b`. Também ganha em português e não perde capacidade
geral no ENEM.

## Depois da H22: um benchmark novo, muitas tarefas e mais dados (17–18/12)

### MetaTool: o ganho do BFCL não se repete

O MetaTool (995 pedidos, ferramentas de plugins do ChatGPT, nenhum texto em comum com o nosso treino) tem duas
tarefas: escolher a certa entre 10 parecidas (`similares`) e dizer "nenhuma" quando a certa foi tirada
(`confiabilidade`). Acerto, média das 2 ordens:

| Modelo | Similares | Confiabilidade | Diz "nenhuma" com ferramenta certa no menu | Acerto quando escolhe ferramenta |
|---|---:|---:|---:|---:|
| `lumi` | 63,8 | 95,6 | 17,3% | 77,1% |
| `lumi_h4` | **72,4** | 86,9 | 6,9% | 77,8% |
| `h22_prova` (3 sementes) | 59,3 / 55,5 / 54,7 | 97,3 / 96,9 / 97,0 | 30–34% | **84–85%** |
| `decider-4b` | 67,7 | 97,0 | 19,0% | 83,6% |
| `d1-2B` | 65,5 | **98,7** | 20,9% | 82,8% |

H22 − `decider-4b` em `similares`: −8,3 [−10,6; −6,2] na semente 0 (−12 e −13 nas outras). Em `confiabilidade`, empate.

**Pelo critério escrito antes, o ganho era do BFCL, não de decidir ferramenta.** Mas pelo motivo errado de achar que
ele escolhe mal: quando escolhe uma ferramenta, a H22 é o melhor de todos (84–85% contra 83,6% do `decider-4b`). O
que derruba é o "nenhuma": num domínio novo ele recusa 30% dos pedidos que tinham ferramenta certa, contra 19% do
`decider-4b` e 7% do `lumi_h4`. O treino com 20% de "nenhuma" deixou ele recusar demais fora do BFCL.

O limite de confiança da metade A do BFCL (0,80) não resolve aqui: passa adiante 15% dos `similares`, sem trocar
nenhum por acerto.

### H20: muitas tarefas não ganham de poucas

32 famílias do DecisionBank × ~312 contra 10 × 1000 (as 10 dentro das 32), em cima da receita da H22, semente 0.

| | Felhen reservadas | Telepatia reservadas | BFCL | ENEM com geração |
|---|---:|---:|---:|---|
| H22, 3 sementes (sem DecisionBank) | 53,6 / 50,6 / 51,6 | 56,8 / 55,0 / 62,4 | 89,8 / 89,0 / 89,4 | −1,5 / −1,3 / −0,8 |
| `h20_poucas` | 52,1 | 62,5 | 89,3 | −1,7 [−3,7; +0,3] |
| `h20_muitas` | 52,7 | 61,7 | 89,1 | −2,2 [−4,4; −0,3] degrada |

`muitas` − `poucas`: Felhen +0,6 [−1,5; +2,7], Telepatia −0,9 [−2,0; +0,1]. **Não passou**: nenhum ganho com IC
acima de zero, e o `h20_muitas` "degrada" no ENEM (por pouco). Os dois braços também ficam dentro da variação das 3
sementes da H22 nas reservadas: 10 mil exemplos de decisão a mais não mexeram na transferência. No MetaTool, nada
muda (58–60 em `similares`). Não repito com outras sementes, como o critério previa.

Limite: só 32 famílias passaram nos filtros, então o contraste foi de 3× e não de 10×.

### H23: mais dados de ferramenta não sobem o BFCL

Com os 28 mil exemplos de ferramenta (em vez de 10 mil): BFCL 89,3%, contra a média de 89,4% das sementes da H22
(−0,5 [−1,1; +0,1] contra a semente 0). ENEM −1,4 [−3,2; +0,5], reservadas em empate, MetaTool igual (59,2 em
`similares`). **Não passou**: 10 mil já é o teto desta receita.

### O que fica

O Lumi decision acerta mais que os decisores no BFCL, mas não num benchmark de ferramenta que nunca viu, porque recusa
demais. Mais dados, de ferramenta ou de outras tarefas, não mudam isso. O próximo passo é a fração de "nenhuma" no
treino (os 20% da H18), não a quantidade de dados.

## H24: de onde vem a recusa fora do BFCL (18–20/12)

Metade A do MetaTool (a B fica guardada). Primeiro, sem treino novo, os braços da H18 (sem âncora):

| Braço | Diz "nenhuma" com ferramenta certa | Similares | Confiabilidade | BFCL |
|---|---:|---:|---:|---:|
| `lumi_h4` | 8,2% | 74,1 | 88,3 | 79,6 |
| `n0` | 0,6% | 79,0 | 21,2 | 70,0 |
| `n10` | 12,4% | 73,7 | 97,0 | 83,9 |
| `n20` | 15,3% | 71,5 | 97,7 | 84,6 |
| `n10e10` | 32,9% | 57,5 | 98,0 | 89,7 |
| `decider-4b` | 19,4% | 69,3 | 97,5 | 87,2 |

Não são os distratores fáceis (o `n0` não recusa) nem a fração fabricada (12% → 15%). É o "nenhuma" natural (`e10`):
12% → 33%. É também ele que dá +6 no BFCL.

Depois, dois braços na receita da H22 (âncora nas respostas do Lumi, β = 1), semente 0:

| Braço | Diz "nenhuma" com ferramenta certa | Similares | Confiabilidade | BFCL | BFCL: acerta "nenhuma" | ENEM com geração |
|---|---:|---:|---:|---:|---:|---|
| H22 (`n10e10`) | 30,4% | 59,4 | 97,8 | 89,8 | 85,6% | −1,5 [−3,5; +0,3] |
| `h24_semchamada` (natural só sem chamada) | 27,1% | 62,2 | 98,3 | 89,1 | 84,7% | −2,3 [−4,3; −0,4] degrada |
| `h24_n10` (sem natural) | 12,2% | **73,9** | 96,8 | 83,8 | 70,7% | −1,4 [−3,3; +0,5] |
| `decider-4b` | 19,4% | 69,3 | 97,5 | 87,2 | 77,1% | |

**Nenhum passou.** O `h24_semchamada` mantém o BFCL, mas ainda recusa 27% no MetaTool e "degrada" no ENEM. O tipo
`falta_info` não era o único culpado: o `sem_chamada` sozinho já dá quase toda a recusa. O `h24_n10` ganha do
`decider-4b` no MetaTool (+4,6 em `similares`, empate em `confiabilidade`) e não perde ENEM, mas cai para 83,8 no
BFCL.

Pelo motivo certo? Olhei 12 das 114 recusas do `semchamada` em que o `n10` acerta. A maioria são pedidos claros de
ferramenta ("transforma esta imagem", "gera um QR code", "um logo para a marca"). Alguns são discutíveis ("como se
joga jogo da velha?"), mas são poucos. A recusa é erro de verdade, não gabarito ruim do MetaTool.

O que fica: é uma troca. O "nenhuma" natural ensina o que o BFCL cobra (recusar pedido que não é chamada; quase metade
do dev do BFCL tem gabarito "nenhuma") e faz recusar pedido vago num domínio novo. Com a receita atual, ou ganha o BFCL
(H22) ou ganha o MetaTool (`n10`), não os dois. O próximo passo é um ponto do meio (menos "nenhuma" natural, ex.
`n10e3`), escrito antes como os outros.

## H24b e H25: o ponto do meio e os pares near-miss (22/12)

Os dois na receita da H22 (âncora nas respostas do Lumi, β = 1), semente 0, metade A do MetaTool:

| Braço | Diz "nenhuma" com ferramenta certa | Similares | Confiabilidade | BFCL | BFCL: acerta "nenhuma" | ENEM com geração |
|---|---:|---:|---:|---:|---:|---|
| Critério | | ≥ 67,3 | ≥ 95,8 | ≥ 88,4 | | não "degrada" |
| `h24_n10e3` (3% de natural) | 18,1% | 68,0 | 97,4 | 88,6 | 81,6% | −2,1 [−4,1; −0,4] degrada |
| `h25_pares` | 14,2% | 71,7 | 95,2 | 84,3 | 72,9% | −2,0 [−4,0; −0,1] inconclusivo |
| `decider-4b` | 19,4% | 69,3 | 97,5 | 87,2 | 77,1% | |

**Nenhum passou.** O `n10e3` passa nas três medidas de ferramenta, por pouco, e reprova no ENEM. O ponto do meio existe
para ferramenta: BFCL 1,4 acima do `decider-4b` e `similares` 1,3 abaixo (sem IC pareado, uma semente).

O ENEM reprova por 0,1. Nas três sementes da H22, nas mesmas 763 questões, a queda foi de −1,5, −1,3 e −0,8, e os
intervalos têm uns 4 pontos de largura. Com uma semente não dá para separar o `n10e3` da H22. Isso não muda o
resultado: pelo critério escrito, reprovou.

A H25 quase não mexeu no "acerta nenhuma" (70,7% → 72,9%), que era o alvo. Mas o teste saiu fraco: o teto de 5000 casos
por família sorteia por caso e separou os gêmeos. Entraram 283 "com" e 309 "sem", uns 6% dos casos novos, e nem todos com
o par. Então isso não derruba a ideia dos pares, só esta dose.

**Correção (22/12):** H20, H23, H24, H24b e H25 rodaram com 512 tokens por texto da âncora, não com os 1024 da H22. O
corte pegou o final de 325 dos 1497 textos. Onde está escrito "receita da H22" nessas seções, leia "receita da H22 com
a âncora cortada em 512". A comparação entre os braços da H24 e a H25 continua valendo (todos com 512); contra a H22,
há essa diferença a mais.

## H24c: o n10e3 com três sementes, e a vantagem no BFCL que era do limite (22/12)

`n10e3` com a âncora inteira (1024 tokens), metade A do MetaTool:

| | Diz "nenhuma" com ferramenta certa | Similares | Confiabilidade | BFCL | ENEM com geração (763) |
|---|---:|---:|---:|---:|---:|
| Critério (média) | | ≥ 67,3 | ≥ 95,8 | ≥ 88,4 | não "degrada" |
| semente 0 | 18,8% | 67,3 | 97,3 | 88,8 | −0,5 |
| semente 1 | 22,8% | 64,3 | 97,1 | 88,8 | −0,8 |
| semente 2 | 26,2% | 62,3 | 98,6 | 88,6 | −1,8 |
| **média** | 22,6% | **64,6** | 97,7 | 88,7 | −1,0 |
| H22, média de 3 | 33,5% | 56,6 | 97,3 | 89,4 | −1,2 |
| `decider-4b` | 19,4% | 69,3 | 97,5 | 87,2 | |

**Não passou:** o `similares` ficou 2,7 abaixo do corte. O resto passou. Contra a H22, ganha 8 pontos em `similares` e
perde 0,7 no BFCL.

**Pelo motivo certo? A vantagem no BFCL, não.** O BFCL premia quem diz mais "nenhuma", e o `decider-4b` sai de fábrica
dizendo menos. Dei a todos o mesmo ajuste: limite do "nenhuma" escolhido na metade A do BFCL, medido na B
(`scripts/analise_limite_pareado.py`).

| Modelo | BFCL B, sem ajuste | BFCL B, ajustado | Contra o `decider-4b` ajustado |
|---|---:|---:|---|
| `decider-4b` | 86,9 | 89,9 | |
| H22, sementes 0 / 1 / 2 | 89,5 / 88,7 / 89,2 | 89,0 / 88,5 / 88,5 | −1,0 / −1,4 / −1,4 (os três IC incluem 0) |
| H24c, sementes 0 / 1 / 2 | 89,0 / 88,8 / 88,8 | 89,8 / 89,0 / 89,0 | −0,1 / −1,0 / −0,9 (os três IC incluem 0) |
| `h24_n10` | 84,5 | 86,8 | −3,1 [−4,7; −1,4] |

No BFCL-PT é igual: a H22 ganha sem ajuste (88,2 contra 85,7 na semente 0) e empata com ajuste (88,6 contra 88,8). Então
o certo é dizer que o Lumi **empata** com o `decider-4b` em escolher ferramenta, e já vem calibrado para o "nenhuma". Não
que ganha. As seções acima que dizem que ganha no BFCL valem só sem ajuste.

### Confirmação do n10e3, uma vez (22/12)

Congelado antes (semente 0 publicada, números da média das três):

| | MetaTool B: diz "nenhuma" com ferramenta certa | Similares | Confiabilidade | ENEM com geração (819) |
|---|---:|---:|---:|---|
| semente 0 | 18,1% | 66,6 | 97,4 | −0,1 [−2,0; +1,7] |
| semente 1 | 20,5% | 64,8 | 96,2 | +0,2 [−1,6; +2,0] |
| semente 2 | 23,6% | 62,7 | 97,8 | 0,0 [−2,0; +1,8] |
| **média** | 20,7% | **64,7** | **97,1** | **0,0** |
| `decider-4b` | 18,6% | 65,9 | 96,6 | |

Confirmou: o MetaTool repetiu a metade A (64,6 e 97,7) e o ENEM não caiu nas questões intocadas. As três sementes deram
"não degrada". Segue para a publicação.

### O n10e3 rodando no PC (22/12)

Juntei o adaptador nos pesos do Lumi e converti para GGUF Q8 (4,2 GB). Conferi em cada passo se ele responde igual:

| Passo | Onde | Mesma escolha | Acerto antes → depois |
|---|---|---:|---|
| Adaptador à parte → juntado nos pesos | BFCL, 4736 linhas | 99,87% | 88,83 → 88,79 (por linha) |
| Cluster → GGUF Q8 no PC, 1ª amostra | 150 do BFCL e 150 do `similares` | 297 de 300 | 90,0 → 90,0 e 64,0 → 63,3 |
| Cluster → GGUF Q8 no PC, 2ª amostra | 200 do BFCL e 200 do MetaTool (as duas tarefas) | 400 de 400 | iguais |

As 3 que mudaram estavam quase empatadas no cluster (margem de 0,003 a 0,09). As duas amostras podem repetir casos.

- **Tempo:** mediana de 150 a 200 ms por decisão numa RTX 5060 Ti de 8 GB (llama.cpp b13638, Vulkan), com prompts de até
  640 tokens. Uns 4,3 GB de memória da placa.
- **Demora de vez em quando (corrigido):** algumas decisões levavam 2 a 16 s. O llama-server guardava cerca de 160 MB por
  pedido para reusar prompts, enchia a RAM e o PC ia para o swap. Desliguei esse cache e evitei pedir o vocabulário
  inteiro. Agora são 50 a 75 ms por decisão, 95% em até 0,1 s, com a memória estável em uns 210 MB (595 pedidos
  seguidos) e as mesmas 400 de 400 escolhas.
- **Cuidado ao converter:** o conversor do llama.cpp (v1.2.0) toma o Lumi por um modelo com especialistas, e o arquivo não
  abre. O `scripts/converter_gguf.py` resolve.

### O comando `decidir` (22/12)

Recebe o pedido e as ferramentas e devolve a escolha, a confiança e se pode executar sozinho (`src/lumi_decision/decidir.py`).

**Confiança mínima: 85%.** É o menor valor que dá 90% de acerto quando ele escolhe uma ferramenta, na metade A do BFCL e
do MetaTool. Na metade B (semente 0):

| Quando escolhe uma ferramenta | Acerto em tudo | Acerto com 85% ou mais | Quanto passa do limite |
|---|---:|---:|---:|
| BFCL | 83,3 | 89,7 | 83% |
| MetaTool | 78,8 | 90,3 | 65% |

Mesmo acima do limite, erra cerca de 1 em 10. Ação que não dá para desfazer precisa de confirmação sempre. As duas metades
B já tinham sido usadas antes para outras medidas, e os pedidos são em inglês: em português isso não foi medido.

**Teste rápido em português:** 15 pedidos meus, 6 ferramentas de exemplo. Não serve como medida.
- Foi bem nos diretos: marcar dentista, chuva em Goiânia, mandar e-mail, resumir um arquivo. E disse "nenhuma" para conta,
  piada, "obrigado" e "transfere 200 reais" (não havia ferramenta para isso).
- **Errou os indiretos, e com confiança alta:** "O que eu tenho na quinta?" (90%) e "Tô livre sexta de tarde?" (98%)
  deram "nenhuma", e a certa era `listar_eventos`. "Preciso de guarda-chuva hoje?" também deu "nenhuma" (54%).
- É a mesma recusa demais que apareceu no `similares`. O limite de confiança não pega esse erro.

### Pedidos indiretos em português (22/12)

**Resposta curta:** ele entende pedido direto e recusa cerca de metade dos indiretos. O Lumi original já era assim. O
`decider-4b` é bem melhor nisso. Mudar o texto ou o limite da "nenhuma" ajuda pouco.

Metade A do `configs/pedidos_pt.json` (48 intenções em 4 assuntos, 2 ordens). Acerto em %; H22 e n10e3 são médias de 3 sementes:

| Modelo | Direto | Indireto | Sem a certa (direto / indireto) | Mesmo assunto, nenhuma serve | Conversa |
|---|---:|---:|---:|---:|---:|
| Lumi original | 94,8 | 41,7 | 89,6 / 92,7 | 90,6 | 100 |
| H22 | 75,0 | 37,5 | 100 / 98,6 | 100 | 100 |
| **n10e3** | 89,9 | 48,3 | 100 / 94,4 | 99,0 | 100 |
| decider-4b | **99,0** | **81,2** | 97,9 / 94,8 | 96,9 | 100 |

Pelo critério escrito antes:
1. **O problema existe:** direto menos indireto = 41,7 pontos [28,1; 55,2].
2. **É recusa:** 145 dos 149 erros nos indiretos são "nenhuma".
3. **Não veio do nosso treino:** contra o Lumi original, a recusa nos indiretos muda −0,7 [−12,2; +11,1].

O treino deixou o erro mais confiante: 53% dos erros nos indiretos têm confiança de 85% ou mais, contra 18% no Lumi
original (10 de 56). Por isso o aviso de confiança não pega.

**Conserto sem treino: não passou.** 6 textos × 9 limites, no GGUF da semente 0. Dentro da regra, o melhor foi de 56,2 para
64,6 nos indiretos (+8,4; precisava de 10). Com limites mais altos chega a 87,5, mas aí só acerta 54% quando nenhuma
serve. A metade B não foi usada.

**Limites:** as frases foram escritas pelo Claude, são poucas e em 4 assuntos. Alguns indiretos são discutíveis. Nos pedidos
do BFCL em inglês, o n10e3 empatou com o `decider-4b` com o limite ajustado nos dois; aqui ele perde. Não dá para dizer que
os dois são equivalentes no geral.

### Outros modelos e o teste de agentes, em português (22/12)

Metade A, 2 ordens, mesmos menus para todos (`scripts/analise_pedidos_pt.py`). O `n10e3` é a média de 3 sementes.

**Escolher ferramenta** (`pedidos_pt`)

| Modelo | Direto | Indireto | Sem a certa, direto / indireto | Perto |
|---|---:|---:|---:|---:|
| Lumi | 94,8 | 41,7 | 89,6 / 92,7 | 90,6 |
| `n10e3` | 89,9 | 48,3 | 100 / 94,4 | 99,0 |
| `decider-4b` | 99,0 | 81,2 | 97,9 / 94,8 | 96,9 |
| `d1-2B` (Liquid) | 100 | 80,2 | 95,8 / 84,4 | 90,6 |
| Qwen3-4B | 97,9 | 83,3 | 63,5 / 54,2 | 78,1 |
| Gemma 4 E4B | 100 | 90,6 | 78,1 / 57,3 | 78,1 |

**Escolher agente ou modelo** (`agentes_pt`, só relato)

| Modelo | Direto | Indireto | Sem a certa, direto / indireto | Perto |
|---|---:|---:|---:|---:|
| Lumi | 97,2 | 65,3 | 85,4 / 83,3 | 77,8 |
| `n10e3` | 81,5 | 56,9 | 97,9 / 99,3 | 100 |
| `decider-4b` | 97,2 | 62,5 | 83,3 / 100 | 100 |
| `d1-2B` | 100 | 70,8 | 81,2 / 87,5 | 100 |
| Qwen3-4B | 98,6 | 87,5 | 68,8 / 54,2 | 83,3 |
| Gemma 4 E4B | 100 | 90,3 | 60,4 / 60,4 | 72,2 |

O que dá para ler:
- **Qwen e Gemma acertam mais indiretos porque quase nunca desistem.** Sem a ferramenta certa no menu, inventam uma em 22% a
  46% das vezes. O nosso faz o contrário: não inventa e desiste demais. `decider-4b` e `d1-2B` equilibram melhor.
- **No teste de agentes o nosso treino piorou o Lumi:** pedido direto −15,7 [−25,9; −6,5]. Tudo por recusa a mais
  (+14,8 [+5,6; +25,0]). No de ferramentas a diferença parecida (−4,9) tem IC com zero.
- No de agentes, o `decider-4b` empata com o Lumi original nos indiretos (−2,8 [−13,9; +6,9]).

Limites: testes pequenos (48 e 36 intenções na metade A), escritos pelo Claude. No de agentes a pergunta e o "nenhuma" ainda
falam em "função", o que pode empurrar para a recusa. É igual para todos os modelos.

## H26: treinar com pedidos indiretos em português (22–23/12)

**Não passou.** O indireto subiu muito, mas ele passou a inventar ferramenta quando nenhuma serve. Semente 0, metade A:

| Medida | `n10e3` | `h26_ind` | `h26_dir` | `decider-4b` | Meta | `h26_ind` passa? |
|---|---:|---:|---:|---:|---:|---|
| Indireto | 55,2 | **86,5** | 81,2 | 81,2 | ≥ 70 | sim, +31,2 [+20,8; +42,7] |
| Direto | 90,6 | **100** | 100 | 99,0 | ≥ 93 | sim |
| Sem a certa, direto | 100 | 94,8 | 93,8 | 97,9 | ≥ 90 | sim |
| Sem a certa, indireto | 91,7 | **63,5** | 74,0 | 94,8 | ≥ 90 | **não** |
| Perto | 96,9 | 100 | 96,9 | 96,9 | ≥ 90 | sim |
| BFCL | 88,8 | **86,5** | 86,1 | 87,2 | ≥ 87,8 | **não** |
| MetaTool A: similares | 67,3 | 72,0 | 72,5 | 69,3 | ≥ 65,3 | sim |
| MetaTool A: confiabilidade | 97,3 | 97,4 | 97,0 | 97,5 | ≥ 95,3 | sim |
| ENEM com geração (763), Δ | −0,5 | −1,6 [−3,5; +0,4] | −2,4 [−4,3; −0,5] | | não "degrada" | sim (o `dir` degrada) |

Dados: 4.762 casos do `Qwen3.6-27B`. O Felipe leu 40 e aprovou todos. Jobs 39978–39984.

**Pelo motivo certo?** Só em parte.
- O `h26_ind` ganha do `h26_dir` no indireto (+5,2 [+1,0; +10,4]), mas a maior parte do ganho (+26,0) já vem do português
  direto.
- Sem contar o "nenhuma", a certa em 1º foi de 89,6 para 94,8. O resto do ganho é desistir menos, e ele desiste menos também
  onde devia desistir.
- Nos dados novos, só 143 dos 4.762 casos (3%) eram "pedido indireto e nenhuma serve".
- Parte dos erros do "sem a certa" é discutível: `falar_com_atendente` serve para quase tudo na loja. Não mudei o teste.

**Mexer só no limite do "nenhuma" não resolve.** Somando 3 ao log da probabilidade do "nenhuma", o `h26_ind` faz 77,1 no
indireto, 92,7 no sem a certa indireto e 89,0 no BFCL, tudo na meta. Mas o MetaTool similares cai de 72,0 para 56,7 (meta 65,3).
Escolhendo o limite em 3 menus e medindo no 4º, o sem a certa indireto fica em 85,4.

**No teste de agentes** (só relato): indireto 61,1 → 80,6 e direto 84,7 → 97,2, com o mesmo defeito (sem a certa indireto 97,9 → 68,8).

### H26, 2ª tentativa: `h26_ind2` (23/12)

**Também não passou, por pouco: faltam dois itens.** É o melhor equilíbrio até aqui. Semente 0, metade A, jobs 39997–40000:

| Medida | `n10e3` | `h26_ind` | `h26_ind2` | `decider-4b` | Meta | Passa? |
|---|---:|---:|---:|---:|---:|---|
| Indireto | 55,2 | 86,5 | **84,4** | 81,2 | ≥ 70 | sim, +29,2 [+17,7; +41,7] |
| Direto | 90,6 | 100 | **100** | 99,0 | ≥ 93 | sim |
| Sem a certa, direto | 100 | 94,8 | **99,0** | 97,9 | ≥ 90 | sim |
| Sem a certa, indireto | 91,7 | 63,5 | **79,2** | 94,8 | ≥ 90 | **não** |
| Perto | 96,9 | 100 | **100** | 96,9 | ≥ 90 | sim |
| BFCL | 88,8 | 86,5 | **86,9** | 87,2 | ≥ 87,8 | **não** |
| MetaTool A: similares | 67,3 | 72,0 | **69,8** | 69,3 | ≥ 65,3 | sim |
| MetaTool A: confiabilidade | 97,3 | 97,4 | **96,9** | 97,5 | ≥ 95,3 | sim |
| ENEM com geração (763), Δ | −0,5 | −1,6 | **−1,6** [−3,3; +0,3] | | não "degrada" | sim |

Dados: 5.783 casos novos; os 4.048 com ferramenta certa são iguais aos do `h26_ind`. O mesmo pedido sem a certa são 781.

**Pelo motivo certo?** Sim, na direção esperada: o sem a certa indireto subiu 15,7 pontos e o indireto só caiu 2,1. No teste de
agentes (só relato), o mesmo item foi de 68,8 para 91,7, com o indireto em 77,8 (`decider-4b`: 62,5).

**Com o corte de confiança de 85%, que já existia antes da H26** (abaixo disso ele pergunta em vez de agir), no `pedidos_pt` A:

| Modelo | Decide sozinho | Acerta quando decide | Executa a ferramenta errada |
|---|---:|---:|---:|
| `n10e3` | 75% | 91,1% | 0,0% |
| `h26_ind` | 85% | 96,3% | 2,7% |
| `h26_ind2` | 87% | 97,4% | 0,9% |
| `decider-4b` | 78% | 98,6% | 0,0% |

Os erros que sobram no sem a certa são quase todos de ferramenta vizinha (cancelar → `trocar_produto`, commit →
`ver_historico_git`). O pior é este último, com 97% de confiança: o corte não pega.

Limites: uma semente, e a metade A já foi olhada muitas vezes. Falta a metade B, uma vez, no modelo que for publicado.
Pela regra escrita antes, não treino mais até 31/12.
