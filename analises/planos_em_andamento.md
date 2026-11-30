# Planos em andamento

Planos escritos antes de rodar. Quando um termina, ele vai para `resultados/Experimentos.md` junto com o
resultado. As versões completas estão no histórico do git (commit 878fdaf).

---

## H16: mais famílias em português

Sem exemplo nenhum de uma família nova, o Lumi acerta pouco. O E3b já treinou com o Eikos (27 famílias, 87% em
inglês) e ajudou nas famílias sintéticas (+3,4) e nas 7 reservadas juntas (+1,7 a +2,8), mas não nas 3 reservadas
do Felhen e da Telepatia; o idioma é o suspeito.

`h4_pt` é o `h4_log` com `eikos_pt` e `f3` (intenção e emoção) a mais, com os mesmos 508 passos, sementes 0 e 1.

Critério (`comparar_h4.py --base log --novos pt --sementes 0,1`): ajuda se a acurácia das reservadas subir com o
IC fora do zero sem perder mais de 1 ponto nas vistas. Se ajudar, rodar a receita a partir dele, e depois pensar
em gerar famílias sintéticas novas em português no `res2.py`.

---

## H17: o Lumi no harness

Na reunião de 27/11 o foco virou "o LLM no harness": medir as decisões que o modelo toma dentro de um agente
(qual ferramenta chamar, qual modelo executa, resolver ele mesmo ou passar adiante) e comparar o Lumi com modelos
do mesmo porte. Comparo o Lumi congelado e o Lumi + `h4_log` com `Qwen/Qwen3-4B-Instruct-2507`,
`google/gemma-4-E4B-it`, `LiquidAI/LFM2-1.2B-Tool` e `LiquidAI/LFM3-1.7B` (revisões em
`configs/modelos_h17.toml`), todos pela mesma leitura das letras, com o template de cada um e nas 2 ordens.

As tarefas: escolher a função no BFCL (`multiple`, `live_multiple` e as duas de irrelevância, em que o certo é
"nenhuma"; 2.368 casos), escolher a ferramenta em PT no `traces`, e o ENEM (metade `explorar`) para a curva de
"responder ou passar adiante". O roteamento entre modelos (LLMRouterBench) entra depois que eu conferir o formato
dos dados.

Critério: a métrica principal é a acurácia na escolha da função e na ferramenta, com IC pareado contra o Lumi
congelado. Considero o Lumi competitivo se ficar a no máximo 3 pontos do melhor modelo de porte parecido. Um
modelo com massa nas letras abaixo de 0,9 ou viés de ordem alto não é comparado pelas letras (vai para o modo
nativo depois). Como o BFCL é público, comparo o `live_multiple` (mais novo) com o `multiple` para ver sinal de
contaminação. Se o Lumi perder, o próximo passo é treinar ele nesse tipo de decisão. Conferências: o Lumi
congelado tem que repetir os 86,5% das vistas do `traces` (E1) e os 67,2% do ENEM (F0).

Ideias trazidas do jev-gateway (30/11), registradas antes de rodar: (1) a curva de "decide sozinho × passa
adiante" com limiar de confiança (0,5 a 0,95; o gateway usa 0,7), medindo o acerto quando decide; (2) o acerto
separado quando existe uma função certa e quando a certa é "nenhuma", e quantas vezes ele diz "nenhuma" quando havia
função; (3) descrições das funções com até 600 caracteres em vez de 240 (`bfcl_longo`); (4) a checagem dupla: a
pergunta sim/não "precisa de ferramenta agora?" (`bfcl_precisa`) tem que concordar com a escolha para ele decidir
sozinho. Leitura: a checagem dupla vale a pena se, no mesmo limiar, o acerto quando decide subir pelo menos 2 pontos
sem perder mais de 5 pontos de casos decididos; as descrições longas valem se o acerto subir com IC fora do zero.
