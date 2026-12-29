# RLCD no Lumi: resumo

O Lumi-4B escolhe uma opção e dá uma probabilidade para cada uma. Comecei treinando para essa probabilidade ser honesta (quando diz
70%, acerta 70%), porque aí ele pode responder "não sei" nos casos duvidosos. Depois usei o mesmo modelo para escolher a ferramenta de
um agente. Cada teste está em `Experimentos.md`, e a fase anterior em `Antes do RLCD - E0 a M2.md`.

## O que funciona

**Para uma matéria nova** (H4, H7, H9):

1. LoRA com a perda log.
2. Treino curto: cerca de 100 exemplos da matéria nova e o mesmo tanto de casos antigos.
3. Recalibrar com 25 rótulos, mirando 10% de erro.

| Matéria nova (3 sementes) | Antes: responde / erra | Depois: responde / erra |
|---|---|---|
| Telepatia (faturas) | 7% / 18% | 72% / 10% |
| Felhen (TCU e checagem de fatos) | 16% / 19% | 35% / 15% |

**Para escolher ferramenta** (H18, H22, H26):

1. Exemplos de ferramenta com uma parte em que a resposta certa é "nenhuma".
2. Uma âncora nas respostas do próprio Lumi, para ele não piorar no resto.
3. Pedidos indiretos em português ("meu pacote não chegou").

O modelo escolhido é a semente 0 da H27. Na prova guardada, com assuntos novos, acerta 97,9% dos pedidos diretos e 67,7% dos indiretos
(meta 70). Nos mesmos pedidos indiretos o Lumi original faz 35,4%, a minha versão anterior 40,6% e o `decider-4b` 74,0%. Contra o
`decider-4b` a diferença cabe no acaso. Quando nenhuma ferramenta serve, às vezes ele inventa uma, e fez 87,0 no BFCL (meta 87,8).

## O que aprendi

- **Premiar só o acerto quebra a confiança** (H4, H6).
- **O RL não ganhou do treino comum** (H5, H6, H15). A decisão é lida numa passada só, então a perda log já dá o gradiente exato e o RL só
  acrescenta ruído.
- **Raciocinar antes de decidir piorou** (H11): 0,636 de acerto contra 0,727, e confiante demais.
- **Ele sabe o que não sabe, depois do treino curto:** nas faturas erra 10% do que responde e erraria 47% do que passa adiante. Mas não
  percebe quando falta informação (H5).
- **O treino de ferramenta tira capacidade geral, e a âncora segura** (H19, H22). Em 819 questões intocadas do ENEM, a diferença para o
  Lumi foi de +0,2.
- **Ir bem num teste não prova que ele sabe decidir.** O ganho no BFCL não se repetiu no MetaTool. Com o mesmo ajuste para os dois, o
  Lumi empata com o `decider-4b` no BFCL.
- **Mais dados do mesmo tipo não ajudaram** (H16, H20, H23). Ajudou pôr o tipo de caso que faltava.
- **A prova guardada fez falta** (H27). O indireto era 82% nos assuntos que eu já olhava e caiu para 68% nos novos. Os outros modelos
  também caíram, de 5 a 22 pontos.

## Limites

- Tudo no `dev`. O `test` oficial não foi usado.
- Só 3 famílias reservadas. Na `factck_veracidade` ele só chuta "falso".
- Num prompt nunca visto, a Telepatia cai de 72% para 50% (H13b).
- Os testes em português são pequenos e foram escritos pelo Claude.
- Vários testes têm uma semente só. Está dito em cada um.

## Em aberto

- Refazer o corte de confiança e publicar a versão final (`Em andamento.md`).
- Confirmar a receita no `test` oficial e com mais famílias.
- Ver se o "não sei" pela confiança percebe falta de informação.
