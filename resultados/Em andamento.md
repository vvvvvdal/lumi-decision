# Em andamento

Planos escritos antes de rodar. Quando um termina, o resultado vai para `Experimentos.md`.

## Próximos passos: como treinar o Lumi para decidir bem (plano de 08/12)

A perda e o RL já não rendem (H4 a H15). Os decision models que ganham do Lumi no BFCL (H17b) usam CE simples e uma
temperatura, como eu; a diferença é dado: de 1,6M a 17M exemplos, de 100 a 200+ datasets, com "nenhuma" fabricado
em ~10% das perguntas e dados de ferramenta (glaive, ToolACE). A literatura vai no mesmo sentido (Hammer
2410.04587, When2Call 2504.18851, PIF 2406.01026, PriDe 2309.03882, ProMoT 2211.00635). Ordem:

### Fase 0: feita (resultado em `Experimentos.md`)

"Nenhuma" é a certa em só 1,1% do treino; não há vazamento no treino curto; um viés no "nenhuma" leva o `lumi_h4` de
80,3% para 86,5% no BFCL, mas ajustado no próprio BFCL; o viés de ordem do Lumi é de 3 a 10 vezes o dos decision
models. Com 25 rótulos o viés dá 86,2%. Muitos erros do "nenhuma" são falta de informação (0e).

Consequência para a H18: além do `lumi_h4`, comparo os braços com o `lumi_h4` + viés no "nenhuma" ajustado com 25
rótulos do BFCL, o mesmo número da recalibração da receita. Se o treino não ganhar disso, o ajuste barato basta.

### H18: ferramentas e "nenhuma" no treino (feita; resultado em `Experimentos.md`)

O `n10e10` deu 89,7% no BFCL (+9,7), mas não passou: a ECE piora 0,047 nas reservadas do Felhen e o "diz nenhuma
sem ser" sobe para 4,1%. Todos os braços perdem 5 a 7 pontos nas reservadas da Telepatia.

Plano original:


Dados de escolha de função de fora do BFCL: ToolACE (`Team-ACE/ToolACE`, revisão `6bda777`) e glaive
(`glaiveai/glaive-function-calling-v2`, revisão `e7f4b64`), as duas Apache-2.0 (loader `ferramentas`,
`slurm/h18_ferramentas.sbatch`). Cada caso vai até a primeira chamada de função e tem de 3 a 7 distratores da mesma
fonte; distrator com descrição parecida com a certa fica fora. O "nenhuma" é fabricado tirando a função certa (com um
distrator a mais no lugar, para o número de opções não entregar a resposta). Descontaminação contra o BFCL inteiro
por 13 palavras seguidas, também na descrição sem o nome. Treino a partir do `h4_log`, com 1 caso visto de replay
para cada caso novo. Braços: 0%, 10% e 20% de "nenhuma"; no melhor, nomes mascarados em 33%.

Critério, escrito antes de rodar. Passa se o melhor braço cumprir as quatro:
- BFCL total contra o `lumi_h4`: diferença pareada ≥ +3,0 pontos, com o IC 95% inteiro acima de zero;
- `live_irrelevance`: acurácia nas 2 ordens não abaixo da do Lumi original;
- vistas de Felhen, Telepatia e traces: acurácia cai no máximo 1 ponto contra o `h4_log`;
- ECE piora no máximo 0,02 nas vistas e nas reservadas.

Pelo motivo certo? A taxa de "diz nenhuma quando havia função" não pode subir junto, e o ganho tem que aparecer
também no `live_multiple`, não só no `multiple`.

### H19: degradação (feita no `lumi_h4` e no `n10e10`)

Com w = 1 os dois degradam no ENEM com geração (−5,2 e −4,3). No `lumi_h4`, w = 0,5 não perde nada. No `n10e10`,
w = 0,5 dá 86,8% no BFCL e recupera as reservadas da Telepatia, mas cai 2,7 no ENEM (inconclusivo); só w = 0,25 fica
sem perda.

Plano original:


Responde ao que o Palhares viu (`scripts/h19_degradacao.py`, `slurm/h19_degradacao.sbatch`). Comparo cada modelo,
e cada peso w do adaptador (0; 0,25; 0,5; 0,75; 1), com o Lumi original nos mesmos textos e questões:
- perplexidade em 256 documentos do FineWeb-2 em português (`test`, revisão `af9c133`, ODC-By 1.0), com IC 95%
  reamostrando documentos;
- ENEM gerativo: 300 questões da metade `explorar`, nas 2 ordens; o modelo explica e termina com "Resposta: X", com IC
  95% pareado reamostrando questões.

Critério, escrito antes de rodar:
- **degrada** se a perplexidade sobe mais de 5% com o IC inteiro acima de zero, ou se o acerto gerativo cai mais de 2
  pontos com o IC inteiro abaixo de zero;
- **não degrada** só se o IC da perplexidade fica inteiro abaixo de +5% e o do ENEM inteiro acima de −2 pontos;
- qualquer outro resultado é inconclusivo (com 300 questões o IC deve dar ±3; aí rodo as 763).

A leitura das letras e as decisões entram como diagnóstico. Se o modelo passa a responder só a letra, sem explicar, é
especialização de formato, não perda de conhecimento. Trava: com w = 0 tudo tem que repetir o Lumi sem adaptador.

### H20: muitas tarefas

Com o mesmo total de exemplos, poucas famílias com muitos exemplos contra muitas famílias com poucos (tasksource),
medindo nas reservadas, no BFCL e no ENEM. A curadoria fica com o Palhares.
