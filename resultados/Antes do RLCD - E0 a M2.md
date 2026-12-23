# Antes do RLCD: E0 a M2

Esta fase foi feita pelo Palhares (11 a 16/11/2026) e é a base do RLCD: a leitura pelas letras e a receita LoRA
saíram daqui. É um resumo. Os relatórios completos estão no histórico do git (commit c9998d1, pasta `analises/`).

Tudo no `dev`, com IC 95% reamostrando grupos de casos. "Ajuda" ou "piora" exige o IC inteiro de um lado do zero. O
resto é inconclusivo. Vistas são famílias que entram no treino. Reservadas são tipos de tarefa que o treino nunca
mostra (`factck_veracidade`, `juristcu_area`, `invoice_processing`), e só elas dizem se o modelo generaliza.

## Resultado em uma frase

O Lumi já sabe decidir, mas muda de resposta com a ordem das opções. O LoRA com a ordem sorteada no treino resolve
boa parte disso e dá +15 a +20 pontos nas tarefas vistas, mas a transferência para tarefas novas é pequena e nunca
ficou demonstrada.

## Os experimentos

| | Pergunta | Resultado |
|---|---|---|
| E0 | A leitura pelas letras é fiel ao modelo? | Sim, com a implementação nativa do transformers (a de código remoto quebra ao gerar no 5.x) |
| E1 | O Lumi congelado já decide? | Em parte: no nível do Nemotron base, +16,9 [+15,1; +18,6] em faturas, mas muda de resposta ao inverter as opções em 18 a 32% dos casos |
| E2 | O treino LoRA está certo? | Sim, depois de um bug: com o cache ligado, o Mamba treina pelo caminho lento (0 de 21 camadas no kernel rápido) |
| E3 | O LoRA melhora em tarefas novas? (H2) | Inconclusivo: +2,7 [−0,3; +5,9] nas reservadas. Nas vistas +14,7 (Felhen) e +20,2 (Telepatia). Viés de ordem nas reservadas −12,6 pontos |
| E3b | O corpus Eikos ajuda a generalizar? | Inconclusivo: −0,8 [−3,1; +1,3] contra um controle com as mesmas 891 atualizações |
| E4 | Uma pointer head lê melhor que as letras? (H3) | Piora: −4,4 [−7,2; −1,6]. A cabeça nova perde o que o LM head já sabe sobre as letras |
| F0a | As 2 ordens bastam? | Não: em 6 permutações o E3 ganha +10,9 [+3,9; +18,3] na `factck`. A piora da pointer head se concentra na `factck` |
| F0b | O E3 regride no ENEM? | Não detectado: −0,7 [−2,5; +1,2] (congelado 67,2%). O ENEM serve como avaliação externa |
| F0c | Onde o E3 ganha? | Onde a tarefa se parece com o treino: `urgency` +16,5, `juristcu` +0,2, `duplicate` −15,5 (exploratório) |
| F1 | Quanto é ruído de semente? | Cerca de 1,5 ponto na média das reservadas, até 15 numa família. H2 dá +2,6, +2,5 e +1,1, sempre com IC passando pelo zero |
| F2.1 | Equilibrar as famílias do Felhen ajuda? | Inconclusivo: −3,8 [−6,0; −1,7] e +1,3 [−0,9; +3,4] |
| F2.2 | O LoRA no `in_proj` do Mamba contribui? | Inconclusivo: −2,3 e +0,3. Tirar nunca ajudou, então ficou |
| F2.3a | Letras + pointer head residual? | Empate: a cabeça fica inerte (muda 1 a 2 de 204 respostas) |
| F3 | Trocar metade do Felhen por intenção e emoção em PT? | Inconclusivo: +0,3 e −3,7 [−6,1; −1,4], toda a perda na `factck`. As famílias novas foram aprendidas, mas não transferem |
| M1 | Reler a `factck` nas 6 permutações | Os ICs ficam 27% mais estreitos e os vereditos não mudam. A queda do F3 na `factck` se mantém (−8,0 e −11,3) |
| M2 | Repetir tudo em 4 famílias reservadas novas | H2 nas 7 reservadas: +3,0, +3,4 e +2,5, todos com IC acima de zero. O E3b é o único que melhora nas 4 novas (+3,4 [+2,1; +4,8]), e replicou na semente 1 |

## O que ficou decidido

- Lumi-4B + LoRA r16 lido pelas letras, com temperatura e limiar de abstenção ajustados no `calib`. O `in_proj`
  continua no LoRA. A pointer head foi descartada.
- A `factck` passa a ser lida nas 6 permutações. As outras famílias seguem em 2 ordens.
- O teste oficial e a metade intocada das provas só são lidos uma vez, com as receitas congeladas.

## O que ficou em aberto

- A H2 continua inconclusiva no critério registrado (3 reservadas).
- Nenhum modelo percebe quando falta informação: quase nunca pede o documento que falta (0 a 19 de 272 casos).
- O ganho do Eikos mistura variedade, idioma e volume (36,5 mil contra 20 mil exemplos). A H16 testa a parte do idioma.
- Faltam as outras provas (BLUEX, FUVEST, OAB, POSCOMP) e as 4 famílias reservadas propostas que não foram geradas.

## Regras que o código usa

- **Provas (VestBench-Jev, `danielpedrozo/vestbench-jev`, revisão fixada).** Só questões com `excluded == False`.
  As que citam outras alternativas ("todas as anteriores") ficam de fora porque mudam ao inverter a ordem. Cada prova
  é dividida por hash do id em metade `explorar` e metade `confirmar`, e a `confirmar` fica intocada até o fim.
- **Reservadas v2 (fonte `res2`, fora de `LOADERS`).** São 4 famílias programáticas registradas em 15/11:
  `restricoes_oferta`, `regra_beneficio`, `custo_plano` e `ordem_eventos`, com 650 grupos cada. Desses, 50 vão
  para a fatia `dificuldade` (descartada depois do filtro) e o resto é sorteado entre `dev` e teste, com sal próprio
  em `[res2]` do `splits.toml`. São lidas em todas as rotações das opções, e o gabarito é verificável por construção.
- **Filtro de dificuldade.** Só o Lumi congelado, na fatia `dificuldade`. A família fica se o acerto estiver entre o
  acaso + 5 pontos e 90%. Pode ser ajustada uma vez, com sal novo (a `restricoes_oferta` foi de 96% para 88%).
- **Atalhos.** Nenhum atalho de forma (a opção mais curta, por exemplo) pode passar de min(60%, acaso + 20).
- **Sobreposição.** Texto exato ou 13 palavras seguidas, contra o treino e o `calib`. O Eikos perdeu 3.048 linhas
  por semelhança com as reservadas e não tem sobreposição de texto com a avaliação.
