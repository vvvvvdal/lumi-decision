# Em andamento

Planos escritos antes de rodar. Quando um termina, o resultado vai para `Experimentos.md`.

## H16: mais famílias em português

Sem exemplo nenhum de uma família nova o Lumi acerta pouco. O E3b treinou com o Eikos (87% em inglês) e não ajudou
nas 3 reservadas; o idioma é o suspeito. `h4_pt` é o `h4_log` com `eikos_pt` e `f3` (intenção e emoção) a mais, com
os mesmos 508 passos, sementes 0 e 1. A primeira tentativa falhou porque faltava o ENEM no cluster (o F3 confere se
algum texto repete o ENEM); já está lá e rodou de novo.

Critério (`comparar_h4.py --base log --novos pt --sementes 0,1`): ajuda se a acurácia das reservadas subir com o IC
fora do zero sem perder mais de 1 ponto nas vistas. Se ajudar, rodo a receita a partir dele.

## H17b: decision models do mesmo porte no BFCL

Na H17 comparei o Lumi com modelos de chat. Falta comparar com outros decision models abertos, que também recebem o
estado e as opções e devolvem uma probabilidade por opção. Os que achei no Hugging Face em 04/12/2026, com revisão
fixada em `configs/decisores_h17.toml`:

| Modelo | Tamanho | Licença |
|---|---|---|
| `Cloudflare/clef-flash` | 9,4B | Apache-2.0 |
| `perplexity-ai/pplx-decider-flash-v1.3` | 4,5B | Apache-2.0 |
| `Mapika/decider-4b` | 4,2B | Apache-2.0 |
| `StrandsAgents/strands-decider-2B-hobson-v19` | 2B | Apache-2.0 |
| `LiquidAI/d1-2B` | 1,9B | LFM Open License v1.0 |

O Kev-4B ficou de fora porque o código dele exige torch < 2.9. Cada um roda pelo próprio código
(`scripts/h17_decisores.py`), com a mesma pergunta em PT, as funções como opções e as mesmas 2 ordens. A temperatura
é a que cada um publica, então comparo os modelos como são distribuídos, e a leitura não é a mesma do Lumi.

Critério: o Lumi é competitivo se ficar a no máximo 3 pontos de acurácia do melhor decision model de até 4,5B, com
IC pareado. O Clef-flash tem o dobro do tamanho e entra como teto. Olho também ECE, AUROC e o "decide sozinho" a 0,7,
e comparo `live_multiple` com `multiple` em cada um, porque esses modelos podem ter treinado com dados parecidos com o
BFCL.

Junto rodam de novo o `lumi` e o `lumi_h4` da H17, agora pela implementação nativa (com o código remoto o adaptador
não carregava).
