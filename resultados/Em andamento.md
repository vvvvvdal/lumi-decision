# Em andamento

Só o que está rodando ou falta decidir, com o critério escrito antes. Quando termina, o resultado vai para `Experimentos.md`.
Os planos e critérios antigos (Fase 0, H18 a H25, pedidos indiretos) estão
[neste commit](https://github.com/vvvvvdal/lumi-decision/blob/cdd71ce/resultados/Em%20andamento.md).

## Agora (29/12)

- **Terminou:** a H27 e a metade B, na semente 0. O ENEM não deu "degrada". A metade B não passou: o indireto fez 67,7 (meta 70) e o sem a
  certa indireto 87,5 (meta 90). Está em `Experimentos.md`. O modelo continua sendo esse, e o número vai para a página como saiu.
- **Reserva:** o `n10e3`, semente 0, congelado em 22/12 e já rodando no PC. Não passou no critério dele (`similares` 64,6, meta 67,3), e
  isso vai escrito na ficha. Também usou os `traces`, então só sai com "Llama" no começo do nome.
- **Terminou também:** os outros modelos na metade B. O ganho sobre o Lumi original e o `n10e3` se confirmou. A tabela está em
  `Experimentos.md`.
- **No PC:** o modelo final foi convertido e escolhe igual ao cluster em 596 de 600 casos.
- **Corte de confiança:** subiu de 85% para 99%, pela regra escrita no fim deste arquivo. O resultado está em `Experimentos.md`.
- **Demonstração:** pronta em `exemplos/loja/`, com uma loja inventada.
- **Rodando:** nada.
- **Falta:** a página do modelo.

## H26: treinar com pedidos indiretos em português (critério escrito em 22/12, antes de gerar os dados)

**O que mudou o plano:** sem contar o "nenhuma", o `n10e3` já põe a ferramenta certa em 1º em 87,8% dos indiretos (acerta
48,3%). Ele entende o pedido e desiste. O `decider-4b` faz 96,9% e 81,2%.

**Dados:** um modelo professor (`Qwen/Qwen3.6-27B`, Apache-2.0) escreve menus e pedidos em português, e depois responde de
novo sem ver o gabarito, nas 2 ordens. Só fica o que ele acerta nas duas. É o método do `decider-4b`. "Nenhuma" é a certa em
uns 15% dos casos novos. Os assuntos dos testes ficam de fora. Leio 40 exemplos antes do treino: com mais de 4 errados ou
forçados, gero de novo.

**Braços**, na receita do `n10e3` (âncora de 1024 tokens), semente 0, mesmo tamanho e mesmas intenções:
- `h26_ind`: cada intenção dita de um jeito direto e de um indireto.
- `h26_dir`: cada intenção dita de dois jeitos diretos.

**Passa se**, na metade A e semente 0:

| Medida | Hoje (semente 0) | Passa se |
|---|---:|---|
| Indireto | 55,2 | ≥ 70, com o IC da diferença acima de zero |
| Direto | 90,6 | ≥ 93 |
| "Nenhuma" quando nenhuma serve (sem certa, perto) | 94 a 100 | ≥ 90 em cada |
| BFCL | 88,8 | ≥ 87,8 |
| MetaTool A: similares / confiabilidade | 67,3 / 97,3 | ≥ 65,3 / ≥ 95,3 |
| ENEM com geração (763) | −0,5 | não "degrada" |

Pelo motivo certo? O `h26_ind` tem que ganhar do `h26_dir` no indireto, e recusar menos só onde existe ferramenta certa.

**Teste novo, `configs/agentes_pt.json`:** 6 menus em que as opções são agentes ou modelos (A e B), escrito pelo Claude antes
dos dados. Só relato, sem corte. No menu de modelos não há "sem certa", porque outro modelo quase sempre serviria.

Se passar: sementes 1 e 2, e a metade B dos dois testes, uma vez. Se não passar: só mais uma tentativa. Limite: 26/12 à noite.
Depois disso publico o `n10e3` com o defeito escrito no card.

### H26, 2ª e última tentativa: `h26_ind2` (escrito em 23/12, antes de rodar)

A 1ª não passou: inventa ferramenta quando o pedido é indireto e nenhuma serve (63,5, meta 90) e perde BFCL (86,5, meta 87,8).
Resultado em `Experimentos.md`.

**O que muda:** só a parte de "nenhuma" dos dados novos, de 15% para 30%. Quase metade dela é o mesmo pedido indireto do treino,
com a ferramenta certa tirada do menu. O professor confere de novo, e só fica se ele também diz "nenhuma". Os casos com
ferramenta certa são iguais aos do `h26_ind`.

**Passa se:** a mesma tabela da 1ª tentativa, sem mudar nenhum corte. Semente 0, metade A, sem ajustar limite.
Pelo motivo certo? O sem a certa indireto tem que subir sem o indireto cair abaixo de 70.

Passou: sementes 1 e 2, depois a metade B uma vez. Não passou: não treino mais para 31/12 e escolho entre o `n10e3` e um
destes, com o defeito escrito no card.

### H26: três sementes do `h26_ind2` e a média delas (escrito em 23/12, antes de rodar)

A 2ª tentativa também não passou (sem a certa indireto 79,2, meta 90, e BFCL 86,9, meta 87,8), e a regra era não treinar mais.
**Mudei a regra para tentar melhorar**, só para isto: a mesma receita e os mesmos dados com as sementes 1 e 2, e a média exata dos
três adaptadores ("sopa", como no DecisionBank). Nada é escolhido olhando a metade A.

**Publico a média se**, na metade A, ela continuar passando em tudo que a semente 0 passa (indireto ≥ 70, direto ≥ 93, sem a certa
direto e perto ≥ 90, MetaTool ≥ 65,3 e ≥ 95,3, ENEM não "degrada") e, nos dois itens que faltam, não ficar abaixo da média das
três sementes. Se não, publico a semente 0. Os cortes da tabela original não mudam: se ela não chegar neles, digo que não passou.

Depois, a metade B dos dois testes, uma vez, só no modelo escolhido. E acabou o treino para 31/12.

### H27: a mesma receita sem os `traces` (escrito em 23/12, antes de rodar)

Os 276 casos dos `traces` foram escritos pelo Llama 3.3, e a licença dele exige "Llama" no começo do nome de um modelo treinado
com esse texto e distribuído. O nome vai ser sem "Llama", então o modelo publicado precisa ser treinado sem eles. É a segunda
exceção à regra de não treinar mais, e o motivo é a licença. Não tem a ver com resultado.

**O que muda:** só isto. Os `traces` saem do treino da H4 (`runs/h4_log_sem_traces`, 20.074 casos em vez de 20.350), do replay da H26
e do ajuste de temperatura do modelo final. A avaliação continua lendo o `dev` deles. Dados novos, âncora, passos e sementes (0, 1 e 2)
iguais aos do `h26_ind2`. O modelo é a média das três sementes, decidida antes.

**Metas:** a tabela da H26, sem mudar nenhum corte, na metade A. A escolha entre a média e a semente 0 segue a regra da seção anterior.

**Piorou por tirar os `traces`?** Comparo a média sem eles com a média com eles, nos mesmos casos. Piorou se o IC 95% da diferença
ficar inteiro abaixo de zero no indireto, no sem a certa indireto ou no BFCL, ou se o ENEM der "degrada". Aí eu escolho entre
esta versão e a outra com "Llama" no nome. Se não, publico esta.

A metade B dos dois testes roda uma vez, só no modelo escolhido aqui. A média com os `traces` não passa por ela.

### Metade B: a prova guardada (escrito em 27/12, antes de rodar)

Roda uma vez, na semente 0 da H27, e só se o ENEM dela não der "degrada". São assuntos que nenhum modelo respondeu ainda.

**Metas no `pedidos_pt`:** os cortes da H26. Indireto ≥ 70, direto ≥ 93, sem a certa direto e indireto ≥ 90, perto ≥ 90. Já espero que o
sem a certa indireto não passe, porque na metade A ele fez 72,9. O `agentes_pt` é só relato, como na metade A.

**Para que serve:** é o número que vai para a página do modelo, do jeito que sair. Ela não escolhe entre modelos, e depois dela não
treino de novo nem ajusto limite olhando o resultado. Se o indireto ou o direto ficarem abaixo da meta, digo na página que o ganho da
metade A não se repetiu em assunto novo. Conto também quanto ele decide sozinho com 85% de confiança e quanto erra aí.

### Os outros modelos na metade B (escrito em 28/12, antes de rodar)

A regra dizia que a metade B rodava só no modelo escolhido. **Mudei a regra depois de ver o resultado dele**, porque sem os outros não dá
para saber se 67,7 é culpa do modelo ou da prova. Rodam uma vez, sem ajuste nenhum: o Lumi original, o `n10e3` semente 0, o
`decider-4b`, o `d1-2B`, o Qwen3-4B e o Gemma 4 E4B.

**O que vou olhar:** a diferença entre o meu modelo e cada um, nos mesmos pedidos, no indireto e no sem a certa indireto. Só digo que um é
melhor se o IC 95% da diferença não passar pelo zero. O ganho do treino se confirma se o meu ficar acima do Lumi original e do `n10e3` no
indireto, com o IC inteiro acima de zero.

**O que isso não muda:** o modelo escolhido, o corte de confiança e o número dele na página.

### O modelo no PC responde igual? (escrito em 29/12, antes de comparar)

São 600 respostas sorteadas do cluster, 200 de cada teste: BFCL, MetaTool e `pedidos_pt` metade A. O arquivo convertido (GGUF Q8) responde
as mesmas perguntas no PC. Passa se escolher igual em pelo menos 98% de cada teste e se as trocas forem em casos de quase empate (menos de
10 pontos entre a 1ª e a 2ª opção no cluster). O `n10e3` fez 697 de 700.

### O corte de confiança do modelo final (escrito em 29/12, antes de calcular)

O corte de 85% foi escolhido para o `n10e3`. Refaço com a mesma ideia para a semente 0 da H27, só com a metade A do BFCL, do MetaTool e do
`pedidos_pt`. A metade B não entra na escolha.

**Regra:** testo de 50% a 99%, de 1 em 1. Conto só os casos em que o modelo escolhe uma ferramenta com confiança igual ou acima do corte. Fica
o menor corte em que ele acerta pelo menos 90% em cada um dos três testes. Se nenhum servir, continua 85% e eu digo que não passou. Se der
menos de 85%, também continua 85%, porque executar a ferramenta errada custa mais do que perguntar.

**Depois de escolher:** leio o corte uma vez na metade B do `pedidos_pt` e só relato. Ele não muda por causa disso. Já sei que com 85% ela fez
94,3% de acerto. Não ajusto a temperatura: o corte usa a confiança do jeito que o comando mostra.
