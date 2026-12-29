# Experimentos do RLCD no Lumi

O que perguntei, o que deu e o que aprendi, um teste por seção. Tudo no `dev`, com IC 95% por bootstrap pareado, e com o
critério escrito antes de rodar. A versão longa, com todas as tabelas e critérios, está
[neste commit](https://github.com/vvvvvdal/lumi-decision/blob/cdd71ce/resultados/Experimentos.md). O resumo de uma página é o
`Resultados finais - RLCD no Lumi.md`.

"Vistas" são as famílias de tarefa que entraram no treino. "Reservadas" são as que ficaram de fora. ECE mede se a confiança é
honesta (0 é perfeito).

## Parte 1: a confiança é honesta? (H4 a H16)

### H4: recompensa de acerto, Brier ou log?

**Premiar só o acerto destrói a calibração. Log e Brier empatam.** Fiquei com a log.

| Felhen | Acerto vistas / reservadas | ECE vistas / reservadas | Temperatura |
|---|---|---|---:|
| `log` | 0,869 / 0,515 | 0,016 / 0,078 | 1,06 |
| `brier` | 0,872 / 0,521 | 0,020 / 0,057 | 0,98 |
| `acerto` | 0,835 / 0,501 | 0,159 / 0,483 | 5,74 |

Com `acerto`, o melhor é pôr toda a probabilidade numa opção. Em nenhum braço o "não sei" vale para família nova: 10% de erro nas
vistas vira 29 a 35% nas reservadas. O `acerto` tem uma semente só.

### H5: "não sei" como opção aprendida com RL

**Não ganha da regra simples de desistir quando a confiança é baixa.** Nas reservadas do Felhen erra 0,480, contra 0,411 do `h4_log`
respondendo o mesmo tanto. Ele diz "não sei" quando o caso é complicado, e não percebe quando falta informação. Uma semente.

### H6: RL só com "acertou / errou"

**Dá para treinar sem gabarito. O que estraga a calibração é premiar só o acerto.** ECE nas reservadas (Felhen / Telepatia):

- `log` com gabarito: 0,065 / 0,091
- `bandit_acerto`: 0,457 / 0,372
- `bandit_log`: 0,114 / 0,091

O `bandit_log` empata no acerto com o supervisionado. Não chegou na meta de 0,02 de ECE no Felhen (+0,049).

### H7: quantos rótulos bastam para recalibrar uma família nova?

**25 bastam para ajustar a escala.** O limite é saber pouco da matéria: mesmo com o ajuste perfeito, para errar 10% ele só pode
responder 12% do Felhen e 2% da Telepatia.

### H8: exemplos no prompt ensinam?

**Não ensinam, mas calibram.** Com 8 exemplos o acerto empata, e a ECE da Telepatia cai de 0,104 para 0,029. Uma semente.

### H9: treinar um pouco com a família nova ensina?

**Sim. Foi o primeiro ganho de acerto em matéria nova.** 100 exemplos, 3 épocas, 3 sementes: Felhen 0,529 → 0,645 e Telepatia
0,584 → 0,786.

- **H9b, recalibrar depois:** conserta a confiança exagerada. Nas faturas novas ele responde 68% errando 10% (antes, 7% errando 18%).
- **H9r, replay:** um caso antigo para cada novo segura o esquecimento (−0,8 ponto na Telepatia vista, contra −2,1). Entrou na receita.
- **H9m, misturar adaptadores:** esquece pouco, mas ensina menos (+14,2 contra +20,9 na Telepatia nova).
- **H9a, escolher os exemplos em dúvida:** empata com sortear.

### H10: matéria nova só com "acertou / errou"

Não rodei. Com a leitura das letras, a log já dá o gradiente exato, e o RL ia chegar no mesmo lugar com mais ruído.

### H11 e H11b: raciocinar antes de decidir

**Piora.** O acerto cai de 0,727 para 0,636 e a ECE vai de 0,066 para 0,324. Quando escreve a própria confiança, diz cerca de 95% e
acerta 64%. Só 65% dos raciocínios fecham em 512 tokens. 88 casos, uma semente. Trilha encerrada.

### H12: a perda do Clef (label smoothing + Brier)

**Pior na calibração:** ECE nas reservadas do Felhen de 0,062 para 0,101. O Clef não publica os valores, então usei ε = 0,1.

- **H12b:** quem estraga é o smoothing. O Brier dá +2,2 na Telepatia nova.
- **H12c:** dentro da receita, o ganho do Brier some. Desde então, toda peça nova é testada dentro da receita.

### H13: variar o texto do prompt

**Ajuda num prompt novo, mas piora no prompt de sempre.** Na receita (H13b), a Telepatia responde 57% em vez de 50% num prompt nunca
visto, e 66% em vez de 72% no de sempre. Não entrou. O Lumi original sofre ainda mais com prompt novo (H13c): −17,7 pontos nas vistas do Felhen,
contra −2,9 do `h4_log`.

### Sabe que não sabe

**Sim, depois do treino curto.** Quando responde, erra 10 a 16%. No que passa adiante, erraria 45 a 47%.

| | Responde | Erro quando responde | Erro no "não sei" | AUROC na família |
|---|---:|---|---|---|
| Telepatia, `h4_log` | 7% | 19% | 43% | 0,59 |
| Telepatia, receita | 72% | 10% [6; 15] | 47% [39; 53] | 0,83 [0,80; 0,85] |
| Felhen, `h4_log` | 16% | 20% | 53% | 0,69 |
| Felhen, receita | 35% | 16% [7; 26] | 45% [38; 53] | 0,75 [0,71; 0,79] |

O lado ruim é que ele teria acertado metade do que passa adiante. São só 3 famílias reservadas.

### Onde o Felhen erra

Na `factck_veracidade` ele não aprendeu nada: diz "falso" em 95% dos casos e acerta 0,668, igual a chutar a classe mais comum
(0,667). A `juristcu_area` ele aprendeu (0,644 contra 0,143).

### H14: mais exemplos no treino curto

**Ajuda o Felhen, mas passou do limite de esquecimento.** Com 300 exemplos e 6 épocas ele responde 45% em vez de 35%, com o mesmo
erro. As vistas perdem 1,1 ponto, e o limite era 1. Não entrou.

### H15: o RLCD do Clef

**Empatou** (35% / 0,149 no Felhen, igual à receita). A versão por amostragem dá o mesmo que a exata. Um λ e um β só.

### H16: mais famílias em português

**Não passou.** Telepatia nova +4,8 [+3,6; +6,1], Felhen novo −3,5 [−5,3; −1,6]. Parece que ajuda quando a tarefa nova é parecida
com a treinada, e que o idioma pesa pouco. 2 sementes.

## Parte 2: escolher ferramenta (H17 a H23)

BFCL: 2.368 pedidos em inglês. Em quase metade a certa é "nenhuma função serve". Duas ordens das opções.

### H17: o Lumi contra outros modelos

**Contra modelos comuns do mesmo tamanho, empata e é o único calibrado. Contra modelos feitos só para decidir, perde.**

| BFCL | Acerto | ECE | Decide sozinho com confiança ≥ 0,7 |
|---|---:|---:|---|
| Lumi | 79,9% | 0,073 | 82%, acerta 86% |
| Qwen3-4B | 77,2% | 0,223 | 99%, acerta 78% |
| Gemma 4 E4B | 79,7% | 0,202 | 100%, acerta 80% |
| `decider-4b` (H17b) | 87,2% | 0,032 | 91%, acerta 91% |
| `d1-2B` (H17b) | 86,1% | 0,061 | 90%, acerta 90% |
| `pplx-decider-flash` (H17b) | 83,8% | | 95%, acerta 86% |
| `strands-decider-E2B` v2 (H17b) | 82,8% | | 88%, acerta 87% |
| `clef-flash` (H17b) | 79,4% | | 94%, acerta 81% |

- Com o `h4_log` o total empata: +4,3 quando existe função certa e −5,1 quando a certa é "nenhuma".
- Escolher entre modelo pequeno e grande: sem treino, ninguém acerta mais que o acaso (AUROC de 0,47 a 0,59).
- Os decision models podem ter visto dados parecidos com o BFCL. Não dá para descartar.

### Fase 0: por que ele erra o "nenhuma"

**Porque quase nunca viu:** só 1,1% dos casos de treino tinham "nenhuma" como certa. Com um ajuste só no peso do "nenhuma", tirado de
25 exemplos, o `lumi_h4` vai de 80,3% para 86,2%. Os 25 vêm do próprio BFCL, então isso é otimista. O viés de ordem do Lumi (12,7%) é
bem maior que o dos decision models (0% a 3,0%).

### H18: ferramentas e "nenhuma" no treino

**BFCL de 80,0% para 89,7%, mas não passou:** a ECE piorou 0,047 nas reservadas do Felhen (limite 0,02). ToolACE + glaive, uma semente.

| Braço | Acerto | Quando é "nenhuma" | Diz "nenhuma" sem ser |
|---|---:|---:|---:|
| `lumi_h4` | 80,0% | 62,9% | 0,6% |
| `n0` (sem "nenhuma") | 70,0% | 39,9% | 0,0% |
| `n10` (10% fabricado) | 83,9% | 70,6% | 1,2% |
| `n20` (20% fabricado) | 84,6% | 72,9% | 1,8% |
| `n10e10` (10% fabricado + 10% natural) | 89,7% | 85,4% | 4,1% |

Treinar ferramenta sem nenhum "nenhuma" faz o modelo parar de recusar e perder 10 pontos. **H18c**, esconder os nomes das funções:
não ajudou (−2,5 na Telepatia nova).

**BFCL em português:** o ganho vale. `n10e10` 88,8%, `decider-4b` 86,5%, `d1-2B` 85,1%, `lumi_h4` 79,6%.

### H19: o treino tira capacidade geral?

**Com o adaptador inteiro, sim.** O acerto no ENEM com geração cai 5,2 [−8,7; −1,7] no `lumi_h4` e 4,3 [−8,3; −0,7] no `n10e10`. O
português não se perde (perplexidade +1,1% e +2,5%). Usar só parte do peso reduz a perda, mas no `n10e10` nenhum peso passou na regra com
as 763 questões.

### H21: âncora em texto

**Não segura o ENEM.** Punir o modelo por se afastar do Lumi em texto da web zera a perda de perplexidade, mas o ENEM por letras
continua −5,3.

### H22: âncora nas respostas do próprio Lumi

**Passou. É a receita contra a degradação:** a mesma âncora, em 1497 questões de prova fora do ENEM, com as respostas do Lumi.

| 3 sementes | ENEM com geração | BFCL |
|---|---|---:|
| 763 questões de exploração | −1,5 / −1,3 / −0,8 | 89,8 / 89,0 / 89,4 |
| 819 questões intocadas, uma vez | −0,7 / +0,9 / +0,3 | |

**Limite no "nenhuma":** aceitar o "nenhuma" só com confiança de 0,80 baixa o "nenhuma sem ser" de 3,9% para 1,1%, passando adiante
5,0% dos casos (limite escolhido em metade do BFCL, medido na outra).

### MetaTool: um teste que ele nunca viu

**O ganho do BFCL não se repete: ele recusa demais.** 995 pedidos. `similares`: a certa está entre 9 parecidas. `confiabilidade`: a
certa foi tirada.

| Modelo | Similares | Confiabilidade | Diz "nenhuma" com a certa no menu |
|---|---:|---:|---:|
| `lumi_h4` | 72,4 | 86,9 | 6,9% |
| H22 (3 sementes) | 59,3 / 55,5 / 54,7 | 97,3 / 96,9 / 97,0 | 30 a 34% |
| `decider-4b` | 67,7 | 97,0 | 19,0% |
| `d1-2B` | 65,5 | 98,7 | 20,9% |

Quando escolhe uma ferramenta, a H22 é a que mais acerta (84 a 85%).

### H20 e H23: mais tarefas, mais dados

**Nenhum passou.** 32 famílias não ganham de 10 com o mesmo total (H20), e 28 mil exemplos de ferramenta não ganham de 10 mil (H23:
BFCL 89,3%).

## Parte 3: parar de recusar demais (H24 a H27)

### H24 e H24b: de onde vem a recusa

**Do "nenhuma" natural,** as conversas em que o assistente não chamou ferramenta. Ele dá +6 no BFCL e faz recusar no MetaTool.

| Metade A do MetaTool, semente 0 | Diz "nenhuma" com a certa no menu | Similares | Confiabilidade | BFCL | ENEM com geração |
|---|---:|---:|---:|---:|---|
| Meta | | ≥ 67,3 | ≥ 95,8 | ≥ 88,4 | não "degrada" |
| H22 (10% natural) | 30,4% | 59,4 | 97,8 | 89,8 | −1,5 |
| `h24_semchamada` | 27,1% | 62,2 | 98,3 | 89,1 | −2,3, degrada |
| `h24_n10` (sem natural) | 12,2% | 73,9 | 96,8 | 83,8 | −1,4 |
| `h24_n10e3` (3% natural) | 18,1% | 68,0 | 97,4 | 88,6 | −2,1, degrada |
| `h25_pares` | 14,2% | 71,7 | 95,2 | 84,3 | −2,0 |
| `decider-4b` | 19,4% | 69,3 | 97,5 | 87,2 | |

**Nenhum passou.** **H25** (o mesmo pedido com e sem a ferramenta certa): teste fraco, o sorteio separou os pares.

**Erro meu:** H20, H23, H24, H24b e H25 usaram 512 tokens por texto da âncora, não os 1024 da H22. Cortou o final de 325 dos 1497
textos. A comparação entre eles vale. Contra a H22, tem essa diferença a mais.

### H24c: o `n10e3` com três sementes

**Não passou por um item:** `similares` 64,6 (meta 67,3). Confiabilidade 97,7, BFCL 88,7 e ENEM −1,0 passaram. Confirmado uma vez em
questões intocadas: MetaTool B 64,7 e 97,1, ENEM 0,0.

**A vantagem no BFCL era do limite.** O BFCL premia quem diz mais "nenhuma". Com o mesmo ajuste de limite para todos, a H22 e o `n10e3`
**empatam** com o `decider-4b` (89,9). Onde está escrito acima que o Lumi ganha no BFCL, vale só sem ajuste.

### O `n10e3` no PC

**Responde igual ao cluster:** 697 de 700 escolhas iguais no GGUF Q8 (4,2 GB), em duas amostras que podem repetir casos. As 3
diferentes eram quase empate. 50 a 75 ms por
decisão numa RTX 5060 Ti de 8 GB. Para converter, usar `scripts/converter_gguf.py`, porque o conversor do llama.cpp toma o Lumi por
um modelo com especialistas.

Com este modelo o comando `lumi-decidir` executava sozinho a partir de 85% de confiança, e ainda errava cerca de 1 em 10. O corte do modelo
final está mais abaixo.

### Pedidos indiretos em português

**Entende o pedido direto e recusa metade dos indiretos** ("tô livre sexta?"). O Lumi original já era assim. Metade A, 48 intenções em 4
assuntos, escritos pelo Claude. Acerto em %, e o `n10e3` é a média de 3 sementes:

| Ferramentas (`pedidos_pt`) | Direto | Indireto | Sem a certa, direto / indireto | Nenhuma serve |
|---|---:|---:|---:|---:|
| Lumi | 94,8 | 41,7 | 89,6 / 92,7 | 90,6 |
| `n10e3` | 89,9 | 48,3 | 100 / 94,4 | 99,0 |
| `decider-4b` | 99,0 | 81,2 | 97,9 / 94,8 | 96,9 |
| `d1-2B` | 100 | 80,2 | 95,8 / 84,4 | 90,6 |
| Qwen3-4B | 97,9 | 83,3 | 63,5 / 54,2 | 78,1 |
| Gemma 4 E4B | 100 | 90,6 | 78,1 / 57,3 | 78,1 |

- Qwen e Gemma acertam mais indiretos porque quase nunca desistem: sem a ferramenta certa, inventam uma.
- 145 dos 149 erros do `n10e3` nos indiretos são "nenhuma". Mudar o texto ou o limite do "nenhuma" ganhou 8,4 pontos, e precisava de 10.
- Escolhendo **agente** em vez de ferramenta (`agentes_pt`), o meu treino piorou o pedido direto: −15,7 [−25,9; −6,5].

### H26: treinar com pedidos indiretos em português

**Resolveu o indireto, mas não passou: faltam dois itens.** Quando nenhuma ferramenta serve, às vezes inventa uma. Semente 0, metade A.
Dados escritos e conferidos pelo `Qwen3.6-27B`. Li 40 e aprovei todos.

| Medida | `n10e3` | `h26_ind` | `h26_ind2` | `decider-4b` | Meta | `ind2` passa? |
|---|---:|---:|---:|---:|---:|---|
| Indireto | 55,2 | 86,5 | **84,4** | 81,2 | ≥ 70 | sim |
| Direto | 90,6 | 100 | **100** | 99,0 | ≥ 93 | sim |
| Sem a certa, direto | 100 | 94,8 | **99,0** | 97,9 | ≥ 90 | sim |
| Sem a certa, indireto | 91,7 | 63,5 | **79,2** | 94,8 | ≥ 90 | **não** |
| Perto (nenhuma serve) | 96,9 | 100 | **100** | 96,9 | ≥ 90 | sim |
| BFCL | 88,8 | 86,5 | **86,9** | 87,2 | ≥ 87,8 | **não** |
| MetaTool A: similares | 67,3 | 72,0 | **69,8** | 69,3 | ≥ 65,3 | sim |
| MetaTool A: confiabilidade | 97,3 | 97,4 | **96,9** | 97,5 | ≥ 95,3 | sim |
| ENEM com geração (763) | −0,5 | −1,6 | **−1,6** [−3,3; +0,3] | | não "degrada" | sim |

- **`h26_ind2`** tem mais "nenhuma" nos dados novos (30% em vez de 15%), quase metade dela com o mesmo pedido sem a ferramenta certa.
- Boa parte do ganho vem só de ter português: o `h26_dir`, treinado só com pedidos diretos, já faz 81,2 no indireto (e "degrada" no ENEM).
- Com o corte de 85% de confiança, o `h26_ind2` decide sozinho 87% dos casos, acerta 97,4% e executa a ferramenta errada em 0,9%.
- O erro mais perigoso que sobra: pedido de commit → `ver_historico_git`, com 97% de confiança. O corte não pega.

A metade A já foi olhada muitas vezes. A metade B está guardada para o modelo final.

### H26 com três sementes e a média delas

**O indireto se repetiu. O ponto fraco também, e a média não consertou.** A média não passou na regra que escrevi antes: no "sem a
certa, indireto" ela ficou em 70,8, abaixo da média das três sementes (75,0). Nesta receita, vale a semente 0.

| `h26_ind2`, metade A | Semente 0 | Semente 1 | Semente 2 | Média dos adaptadores | Meta |
|---|---:|---:|---:|---:|---:|
| Indireto | 84,4 | 85,4 | 84,4 | 86,5 | ≥ 70 |
| Direto | 100 | 100 | 100 | 100 | ≥ 93 |
| Sem a certa, direto | 99,0 | 95,8 | 99,0 | 97,9 | ≥ 90 |
| Sem a certa, indireto | 79,2 | 70,8 | 75,0 | **70,8** | ≥ 90 |
| Perto (nenhuma serve) | 100 | 100 | 100 | 100 | ≥ 90 |
| BFCL | 86,9 | 86,6 | 86,2 | 86,9 | ≥ 87,8 |
| MetaTool A: similares | 69,8 | 71,8 | 72,1 | 71,2 | ≥ 65,3 |
| MetaTool A: confiabilidade | 96,9 | 94,4 | 96,1 | 95,8 | ≥ 95,3 |

A média cai só 0,7 no ENEM [−2,5; +1,1], sem sinal claro de perda. A semente 0 é a melhor das três no ponto fraco, então o 79,2 dela
é um pouco otimista.

### H27: a mesma receita sem os `traces`

**Tirar os `traces` não piorou nas medidas da regra. A média de novo não passou na regra, então fico com a semente 0.** No "sem a certa, indireto" a média
fez 74,0, abaixo da média das três sementes (75,7). São menos de 2 casos em 96.

| H27, metade A | Semente 0 | Semente 1 | Semente 2 | Média dos adaptadores | Meta |
|---|---:|---:|---:|---:|---:|
| Indireto | 82,3 | 82,3 | 82,3 | 84,4 | ≥ 70 |
| Direto | 100 | 100 | 100 | 100 | ≥ 93 |
| Sem a certa, direto | 97,9 | 97,9 | 94,8 | 97,9 | ≥ 90 |
| Sem a certa, indireto | 72,9 | 78,1 | 76,0 | **74,0** | ≥ 90 |
| Perto (nenhuma serve) | 100 | 100 | 100 | 100 | ≥ 90 |
| BFCL | 87,0 | 87,3 | 85,2 | 86,7 | ≥ 87,8 |
| MetaTool A: similares | 69,2 | 69,5 | 72,2 | 71,9 | ≥ 65,3 |
| MetaTool A: confiabilidade | 96,8 | 96,0 | 97,9 | 96,6 | ≥ 95,3 |

- **Sem os `traces` contra com eles, média contra média:** indireto −2,1 [−5,2; 0,0], sem a certa indireto +3,1 [−1,0; +8,3], BFCL −0,2
  [−0,7; +0,2]. Nenhum intervalo fica inteiro abaixo de zero.
- **ENEM da média:** −1,0 [−2,9; +0,9], inconclusivo. O da semente 0 deu −1,4 [−3,3; +0,3], também inconclusivo.
- **O que não passou:** os mesmos dois itens da H26, sem a certa indireto e BFCL.
- **A regra tem um defeito:** a média foi reprovada por esse item, mas a semente 0 faz 72,9 nele. A diferença entre as duas cabe no
  acaso. Mantive a regra porque ela foi escrita antes de ver o número.
- **Nas faturas da Telepatia, que ficaram fora do treino, piorou.** A semente 0 faz 51,5, contra 55,7 do Lumi original (−4,3 [−6,7; −1,9])
  e 57,2 da mesma semente da H26. Na média a perda contra a H26 é menor (−1,8 [−2,5; −1,0]). Isso não estava na regra.

### Metade B: a prova guardada, na semente 0 da H27

**Não passou. Em assunto novo, o pedido indireto ficou em 67,7, abaixo da meta de 70, e o resultado da metade A não se repetiu.** O pedido
direto continua quase perfeito.

| `pedidos_pt` | Metade A | Metade B | Meta | Passa? |
|---|---:|---:|---:|---|
| Direto | 100 | 97,9 | ≥ 93 | sim |
| Indireto | 82,3 | **67,7** [54,2; 80,2] | ≥ 70 | **não** |
| Sem a certa, direto | 97,9 | 99,0 | ≥ 90 | sim |
| Sem a certa, indireto | 72,9 | **87,5** [78,1; 95,8] | ≥ 90 | **não** |
| Perto (nenhuma serve) | 100 | 100 | ≥ 90 | sim |

- **É o defeito antigo:** 27 dos 31 erros no indireto são "nenhuma". Sem contar o "nenhuma", a certa está em 1º em 90,6% deles. O pior
  assunto é o banco (50%).
- **São 48 pedidos por linha.** A diferença entre as metades no indireto é −14,6 [−31,2; +2,1], então parte pode ser acaso ou assunto mais
  difícil. A comparação com os outros modelos está logo abaixo.
- **Com o corte de 85% de confiança:** decide sozinho 86,6% dos casos, acerta 94,3% e executa a ferramenta errada em 2,5% do total. Na
  metade A tinha sido 98,4% e 0,4%. O erro típico é trocar vizinhas: pediu a fatura, abriu o extrato, com 96% de confiança.
- **Escolher agente (`agentes_pt`, só relato):** direto 97,2, indireto 95,8, sem a certa direto 83,3 e indireto 73,6, perto 88,9.

### O modelo final no PC

**Responde igual ao cluster:** 596 de 600 escolhas iguais no GGUF Q8 (4,2 GB), com a régua escrita antes em `Em andamento.md`. No
`pedidos_pt` metade A foram 200 de 200, no BFCL 199 de 200 e no MetaTool 197 de 200. As 4 diferentes eram quase empate, com menos de 5
pontos entre a 1ª e a 2ª opção. O tempo mediano ficou entre 46 e 79 ms por decisão, na mesma RTX 5060 Ti.

### O corte de confiança do modelo final

**O comando agora só executa sozinho com 99% de confiança ou mais.** Escrevi a regra antes, em `Em andamento.md`: o menor corte com 90% de
acerto em cada um dos três testes, na metade A, contando só quando ele escolhe uma ferramenta.

| Teste | Acerto com 85% | Acerto com 99% | Menor corte que daria 90% |
|---|---:|---:|---:|
| BFCL A | 86,1 | 91,3 [88,8; 93,8] | 99% |
| MetaTool A | 89,4 | 95,7 [92,0; 98,7] | 86% |
| `pedidos_pt` A | 98,8 | 100 | 60% |

- **Quem puxa o corte é o BFCL**, em inglês. O 99% é o último valor que testei, então ele é confiante demais quando escolhe ferramenta. No
  `n10e3` a mesma regra dá 90%.
- **Na metade B do `pedidos_pt` (só relato)**, o 99% não executou nenhuma ferramenta errada em 99 vezes que agiu. São poucos pedidos, e ainda
  cabe um erro de uns 6%. Com 85% o acerto era 93,0 [86,6; 98,6].
- **O preço é perguntar mais.** Dos pedidos com ferramenta certa, resolve sozinho 51,6% em vez de 76,0%. Os 94,3% da seção da metade B
  contam também os casos em que ele diz "nenhuma".
- Quem só usa em português e aceita mais risco pode baixar com `--minimo`. Ação que não dá para desfazer precisa de confirmação sempre.

### Os outros modelos na metade B

**O ganho do treino se confirmou em assunto novo.** No indireto o meu fica 32,3 acima do Lumi original [+19,8; +44,8] e 27,1 acima do
`n10e3` [+16,7; +38,5]. A regra foi escrita antes, em `Em andamento.md`, e os 7 modelos responderam os mesmos pedidos.

| Metade B | Direto | Indireto | Sem a certa, direto | Sem a certa, indireto | Perto | Ferramenta errada com 85% |
|---|---:|---:|---:|---:|---:|---:|
| **O meu (H27, semente 0)** | 97,9 | 67,7 | 99,0 | 87,5 | 100 | 2,5% |
| Lumi original | 93,8 | 35,4 | 89,6 | 89,6 | 93,8 | 0,0% |
| `n10e3`, semente 0 | 84,4 | 40,6 | 100 | 93,8 | 100 | 0,0% |
| `decider-4b` | 100 | 74,0 | 99,0 | 89,6 | 100 | 0,4% |
| `d1-2B` | 100 | 58,3 | 100 | 90,6 | 100 | 0,2% |
| Qwen3-4B | 100 | 78,1 | 72,9 | 58,3 | 96,9 | 15,0% |
| Gemma 4 E4B | 99,0 | 85,4 | 88,5 | 67,7 | 87,5 | 11,6% |

- **Contra o `decider-4b` não dá para dizer quem é melhor:** −6,2 [−18,8; +6,2] no indireto e −2,1 [−10,4; +6,2] no sem a certa indireto.
  Contra o `d1-2B` também não: +9,4 [−1,0; +19,8] e −3,1 [−11,5; +4,2].
- **O Gemma acerta mais indiretos** (17,7 a mais [+7,3; +29,2]), mas quando nenhuma serve o meu acerta 19,8 a mais [+8,3; +32,3]. Contra o
  Qwen3-4B, o indireto encosta no zero (−10,4 [−20,8; 0,0]) e o sem a certa indireto é +29,2 [+19,8; +39,6].
- **Nenhum dos 7 passa em todas as metas.** Todos caíram da metade A para a B no indireto, de 5 a 22 pontos. O meu e o `n10e3` caíram 14,6.
  A prova parece mais difícil, mas o `decider-4b` passou dos 70 e o meu não.
- **O ganho tem duas partes.** Sem contar o "nenhuma", o meu põe a certa em 1º em 90,6% dos indiretos, contra 68,8% do Lumi e 82,3% do
  `n10e3`. Então ele entende mais e também desiste menos.
- **O preço:** no sem a certa indireto o meu fica 6,2 abaixo do `n10e3` [−13,5; −1,0]. Com o corte de 85% também é o que mais executa
  ferramenta errada entre os decisores.
- **Escolher agente (`agentes_pt`, só relato):** no indireto o meu faz 95,8, contra 70,8 do `decider-4b` (+25,0 [+11,1; +38,9]). No sem a
  certa indireto perde, 73,6 contra 88,9 (−15,3 [−30,6; −1,4]).
