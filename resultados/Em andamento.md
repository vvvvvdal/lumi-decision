# Em andamento

Planos escritos antes de rodar. Quando um termina, o resultado vai para `Experimentos.md`.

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

Na checagem com 5 casos por família, o `pplx_flash` e o `decider_4b` rodaram; o `clef_flash`, o `strands_2b` e o
`d1_2b` falharam e estou vendo o erro.
