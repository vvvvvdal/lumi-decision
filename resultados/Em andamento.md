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

### Depois da H18/H19 (plano de 10/12)

Rodado em 10–11/12, resultados em `Experimentos.md`. Nada passou. O que fica: o peso 0,25 perde pouco no ENEM, mas não
dá para dizer que não perde; a âncora em texto não segura o ENEM. Próximo: replay com as respostas do próprio Lumi em
questões de prova fora do ENEM (o mesmo formato de letras do treino).

O placar VAKRA do desafio agêntico (issues do `ceia-pdc-slms/vakra-eval`) trouxe duas pistas: trocar os nomes das
ferramentas por nomes aleatórios ajudou o Time A em domínio novo (reservadas de ~40 para ~45), e o replay contra
esquecer funcionou para o Time B.

**Escolher o peso.** ENEM com as 763 questões, w = 0,25 e 0,5 no `n10e10` (`runs/h19e763_*`). Fica o maior w com o
ENEM gerativo "não degrada" (IC inteiro acima de −2). Se nenhum passar, a H21 é obrigatória. O resumo da H19 agora
mostra também a ECE e o "diz nenhuma sem ser" por peso.

**H18c: nomes mascarados.** O `n10e10` com os nomes das funções trocados por cadeias aleatórias em 33% dos casos
(braço `n10e10m33`). Critério, contra o `n10e10`: reservadas da Telepatia +2 pontos ou mais, com IC acima de zero;
BFCL total não pior que −1; vistas e ECE com os limites da H18.

**BFCL em português.** O mesmo BFCL traduzido (`jgalego/bfcl-pt-pt`, Apache-2.0, a fonte do LumiBench). Só
diagnóstico: mede o idioma, não tarefa nova.

**H21: âncora contra a degradação.** Treinar o `n10e10` somando β · KL(Lumi original ‖ modelo) em texto do
FineWeb-2 em português (5.000 documentos do mesmo arquivo da H19, nenhum dos 1.000 da avaliação), β = 0,1 e 1.
Critério: a H19 com w = 1 sai "não degrada"; BFCL até −1 do `n10e10`; vistas e ECE com os limites da H18. Pelo
motivo certo? Se a perplexidade volta e o ENEM não, a âncora em texto não pega o que se perde.

### H22: replay com as respostas do próprio Lumi (plano de 11/12)

Rodado em 13–15/12 (resultados em `Experimentos.md`): o melhor até aqui, ainda inconclusivo no ENEM com geração.

A âncora em texto da H21 trouxe a perplexidade de volta, mas o ENEM por letras continuou −5,3. O que se perde é o
jeito de responder prova. Mesma âncora (β · KL para o Lumi original em cada token), trocando o texto da web por
questões de prova fora do ENEM com a resposta que o próprio Lumi deu: 1500 questões de Comvest, Fuvest, OAB, POSCOMP e
Revalida (VestBench-Jev v1.3), 300 de cada. Ficam fora `enem`, `enem_challenge` e `bluex`, além de 23 questões que
repetem 13-gramas do ENEM. 2/3 no pedido livre da H19 com a geração do Lumi, 1/3 no prompt de sempre com a letra que
ele escolhe. Ideia do SDFT (2402.13669), na versão com KL.

Braços, a partir do `n10e10` com β = 1 e 1024 tokens por documento: `h22_prova` (só prova) e `h22_misto` (metade
prova, metade o FineWeb da H21).

Critério, contra o Lumi com as 763 questões e w = 1: passa se o ENEM com geração sair "não degrada" (IC inteiro acima
de −2), com o BFCL até −1 do `n10e10` e vistas e ECE nos limites da H18. Pelo motivo certo? Se voltam as letras e não
a geração, a âncora pegou o formato e não o raciocínio. Se nada volta, o KL médio por posição dilui a letra.

### H22b: repetir com sementes e os decisores em português (plano de 15/12)

A H22 é uma semente só. Rodo o `h22_prova` com as sementes 1 e 2 (mesmos dados e passos), com H19 de 763 questões e
w = 1 e com o BFCL. Critério: a média das 3 sementes no ENEM com geração acima de −2 e nenhuma semente "degrada". Se
passar, a receita congela e só então rodo a metade "confirmar" do ENEM (819 questões, intocada), uma vez.

Junto, o `decider-4b` e o `d1-2B` no BFCL em português. Se eles caírem mais que o Lumi com a tradução, reforça a
suspeita de que viram o BFCL em inglês.

E, só com análise: um limite de confiança para o "nenhuma" (abaixo dele, passa adiante em vez de recusar), para ver
quanto do "diz nenhuma sem ser" de 4,2% some.

### Confirmação final: a metade intocada do ENEM (16/12)

Rodado em 17/12: passou (média +0,2 nas 3 sementes). Resultados em `Experimentos.md`.

A H22b passou e a receita congelou (`n10e10` + âncora nas respostas do Lumi, β = 1). Rodo uma vez só a metade
"confirmar" do ENEM (819 questões, nunca usada até aqui) no Lumi e nas 3 sementes, w = 1, pasta `runs/h19c819_*`. Mesma
regra: média das 3 sementes no ENEM com geração acima de −2 e nenhuma "degrada". Sai o que sair, é o número do
relatório; não volto a ajustar nada olhando para ele.

### Um benchmark de ferramenta que ele nunca viu (plano de 17/12)

Rodado em 17–18/12, resultado em `Experimentos.md`: a H22 perde para o `decider-4b` porque recusa demais.

O BFCL é o único teste de ferramenta até aqui. Para saber se o ganho é de "decidir ferramenta" e não do BFCL, preciso
de outro. O When2Call (NVIDIA) não serve: a parte de múltipla escolha sai inteira do BFCL v2 Live.

Uso o MetaTool (ICLR 2024, MIT, revisão fixada): pedidos de usuário com as ferramentas dos plugins do ChatGPT, só
avaliação. Duas tarefas com as mesmas 995 perguntas, 10 ferramentas e "nenhuma" no menu:
- `similares`: a certa está entre 9 parecidas;
- `confiabilidade`: a certa foi tirada, a resposta é "nenhuma".

No arquivo a certa vem sempre em 1º; sorteio a ordem por caso (hash fixo). Antes de rodar, confiro 13-gramas contra o
ToolACE e o glaive.

Rodo o `lumi`, o `lumi_h4`, as 3 sementes da H22, o `decider-4b` e o `d1-2B`. Leitura, escrita antes: se a H22 ficar
à frente do `decider-4b` nas duas tarefas, como no BFCL, o ganho é de decidir ferramenta. Se ficar atrás, era do BFCL.

### H20: muitas tarefas (plano de 17/12)

Rodado em 17–18/12, resultado em `Experimentos.md`: não passou.

Os decision models treinam com muitos datasets (o `decider-4b`, uns 120); nós, com três fontes. Pergunta: com o mesmo
total, muitas famílias ensinam mais que poucas?

Dados: a parte `decider` do DecisionBank (79 famílias). A curadoria do Palhares (`e5_dados.md`) usou a `j11_generator`,
que tem só 6 famílias. Da dele mantenho a revisão, os sha256 e a lista de licenças. Saem:
- as famílias de ferramenta, roteamento e agente, que são a H18 e o BFCL;
- as de checagem de fatos (`fever`, `liar2`), parecidas com a reservada `factck_veracidade`;
- as linhas em que o rótulo original e o do Qwen discordam (alvo com menos de 0,75 numa opção);
- textos que aparecem em avaliação (como na H18).

Braços, a receita da H22 (`n10e10`, âncora nas respostas do Lumi, β = 1) com 10 mil exemplos de decisão a mais:
- `h20_poucas`: 10 famílias × 1000;
- `h20_muitas`: todas as que passarem, cota igual.

Depois dos filtros (job 39674) passam 32 famílias: a licença tira 159 mil linhas, a discordância com o Qwen 26 mil e o
texto em avaliação 27. O `h20_muitas` fica com 32 famílias × ~312 e o `h20_poucas` com 10 delas × 1000 (as 10 estão
dentro das 32). O contraste é 3× em famílias, menor do que eu queria.

Critério, semente 0: passa se o `h20_muitas` ganhar do `h20_poucas` nas reservadas do Felhen com IC pareado acima de
zero, sem perder na Telepatia reservada. Também sem perder BFCL (até −1 da H22) nem ENEM (não "degrada", 763
questões). Se passar, repito com as sementes 1 e 2 antes de concluir, porque na H22b as reservadas variaram muito entre
sementes. Pelo motivo certo? Olho o ganho por família reservada: se vier todo de uma família parecida com alguma
do DecisionBank, é transferência de tarefa vizinha e não de diversidade.

Ressalva: isso treina o Lumi com parte dos dados do próprio `decider-4b`.

### H23: mais dados de ferramenta (plano de 17/12)

Rodado em 17–18/12, resultado em `Experimentos.md`: não passou.

A H22 usa 10 mil exemplos de ferramenta (5 mil do ToolACE, 5 mil do glaive). Depois da descontaminação sobram 28 mil.
Braço `h23_todas`: a mesma receita com os 28 mil.

Critério: passa se o BFCL subir pelo menos +1 sobre a média das 3 sementes da H22 (89,4%), mais que a variação entre
elas (0,8), sem cair no MetaTool nem "degradar" no ENEM. Se não subir, 10 mil já é o teto desta receita.

### H24: ele recusa demais fora do BFCL (plano de 18/12)

Rodado em 18–20/12, resultado em `Experimentos.md`: nenhum braço passou; é uma troca entre BFCL e MetaTool.

No MetaTool a H22 diz "nenhuma" em 30% dos pedidos que tinham ferramenta certa (o `decider-4b`, 19%; o `lumi_h4`,
7%). Quando escolhe uma ferramenta, acerta mais que todos. Falta consertar só a recusa.

Duas explicações:
- a fração de "nenhuma" no treino (20%);
- os distratores fáceis: no treino nenhuma ferramenta errada parece com a certa (cosseno < 0,4) nem com o pedido.
  A regra aprendida seria "se uma bate com o pedido, é ela; se nenhuma bate claro, é 'nenhuma'". No `similares` as
  10 parecem com o pedido.

Daqui pra frente o MetaTool também serve para escolher, então divido por hash da pergunta: metade A para escolher,
metade B só no fim, uma vez (`metatool_a` / `metatool_b`).

**Passo 1, sem treino:** o MetaTool nos braços da H18 que já existem (`n0`, `n10`, `n20`, `n10e10`, sem âncora).
Leitura na metade A: se o `n0` também recusa bem mais que o `lumi_h4` no `similares`, são os distratores; se a recusa
cresce com a fração, é a fração.

**Passo 1, resultado (19/12), metade A do MetaTool:**

| Braço (sem âncora) | Diz "nenhuma" com ferramenta certa | Similares | Confiabilidade | BFCL |
|---|---:|---:|---:|---:|
| `lumi_h4` | 8,2% | 74,1 | 88,3 | 79,6 |
| `n0` | 0,6% | 79,0 | 21,2 | 70,0 |
| `n10` | 12,4% | 73,7 | 97,0 | 83,9 |
| `n20` | 15,3% | 71,5 | 97,7 | 84,6 |
| `n10e10` | 32,9% | 57,5 | 98,0 | 89,7 |
| `decider-4b` | 19,4% | 69,3 | 97,5 | 87,2 |

Nenhuma das duas explicações. O `n0` não recusa (então não são os distratores) e a fração fabricada mexe pouco
(12% → 15% de 10 para 20). O salto vem do "nenhuma" natural (`e10`): 12% → 33%. Nele há os casos `falta_info`, com a
ferramenta certa no menu e gabarito "nenhuma" (o assistente pediu mais informação). Isso ensina a recusar mesmo
quando a ferramenta serve. Só que é o `e10` que dá +6 no BFCL.

**Passo 2, trocado pelo resultado:** dois braços na receita da H22 (âncora nas respostas do Lumi, β = 1):
- `h24_semchamada`: `n10e10` com o "nenhuma" natural só do tipo `sem_chamada` (conversas sem chamada), sem o
  `falta_info` (`--ferramentas-tipos-naturais sem_chamada`);
- `h24_n10`: `n10`, sem "nenhuma" natural (controle).

**Critério**, semente 0, metade A: passa se o `similares` ficar em pelo menos 67,3 (até −2 do `decider-4b`), o
`confiabilidade` em pelo menos 95,8 (até −2 da H22), o BFCL em pelo menos 88,4 (até −1 da H22) e o ENEM não
"degradar". Se passar, sementes 1 e 2 e então a metade B. Pelo motivo certo? No BFCL, o "acerta nenhuma" tem que
ficar perto dos 85% da H22; se cair, o BFCL se manteve por outro caminho.

### H24b: o ponto do meio (plano de 20/12)

Na H24, com 10% de "nenhuma" natural ganha o BFCL e perde o MetaTool; sem nenhum, o contrário. Testo 3%
(`h24_n10e3`, os dois tipos de natural), na receita da H22 (âncora nas respostas do Lumi, β = 1), semente 0.

Mesmo critério da H24, metade A do MetaTool: passa se o `similares` ficar em pelo menos 67,3, o `confiabilidade` em pelo
menos 95,8, o BFCL em pelo menos 88,4 e o ENEM não "degradar". Se passar, sementes 1 e 2 e então a metade B. Se não
passar, a troca não tem ponto do meio nesta receita e fica escrita como resultado.

**Rodou (22/12): não passou**, só pelo ENEM (−2,1, "degrada"). Nas três medidas de ferramenta passou. Está em
`Experimentos.md`.

### H25: pares near-miss, como o decider e o Kev (plano de 21/12)

Os outros decision models tiveram o mesmo problema e documentaram a correção:
- o `decider` (v5 no `docs/HISTORY.md` dele): o caso "tira a certa, gabarito nenhuma" ensina a recusar quando falta a
  resposta exata; a correção é pôr a recusa também como opção errada;
- o Kev (`kev/data.py`): pares com o mesmo pedido, uma vez com a certa no menu e outra sem;
- arXiv 2610.35981 (Qwen3-4B com LoRA): recusas "near-miss", com ferramentas do mesmo assunto que não resolvem o
  pedido; o "nenhuma" tirado de conversas públicas sem chamada ensinou o modelo a não chamar.

No nosso treino os distratores nunca parecem com a certa e o mesmo pedido nunca aparece com e sem ela. A H25 é o
`h24_n10` (sem "nenhuma" natural, âncora da H22, β = 1) com uma coisa a mais: em 10% dos casos com chamada, o menu vira
distratores do mesmo assunto (cosseno com a certa entre 0,2 e 0,4) mais a certa, e entra um gêmeo com o mesmo pedido,
os mesmos tipos de distrator e gabarito "nenhuma" (`--ferramentas-pares 0.1`).

**Critério**, semente 0, metade A, o mesmo da H24: `similares` ≥ 67,3, `confiabilidade` ≥ 95,8, BFCL ≥ 88,4 e ENEM sem
"degradar". Se passar, sementes 1 e 2 e então a metade B. Pelo motivo certo? Contra o `h24_n10`, o ganho no BFCL tem
que vir do "acerta nenhuma" (70,7% no `h24_n10`) e o "nenhuma" no `similares` não pode subir para perto da H22 (30%).

**Rodou (22/12): não passou** (BFCL 84,3, `confiabilidade` 95,2). O teto por família separou os gêmeos e entraram poucos
pares. Está em `Experimentos.md`.

### H24c: o n10e3 com três sementes e a âncora certa (plano de 22/12)

**Erro meu:** a H22 usa 1024 tokens por texto da âncora, mas H20, H23, H24, H24b e H25 rodaram com 512 (o padrão;
esqueci o `--ancora-texto-tokens 1024`). Isso cortou o final de 325 dos 1497 textos, onde fica a resposta. Então esses
braços não são exatamente "a receita da H22". Pode ter pesado no ENEM, mas não sei: não medi.

A regra da H24b mandava parar, porque a semente 0 "degradou" no ENEM por 0,1. Rodo de novo, já sabendo esse resultado,
por dois motivos: a âncora estava cortada e a queda é do tamanho da oscilação entre sementes da H22 (−0,8 a −1,5). É
uma decisão nova, não a regra antiga. São três sementes (0, 1 e 2) do `n10e3`, todas com 1024 tokens. A semente 0
antiga, com 512, fica escrita e não entra na média.

**Critério**, média das três sementes, metade A do MetaTool: `similares` ≥ 67,3, `confiabilidade` ≥ 95,8, BFCL ≥ 88,4 e
a média do ENEM com geração (763 questões) sem "degradar" (queda maior que 2 com o IC todo abaixo de zero). Se passar,
a metade B do MetaTool e as 819 questões do ENEM, uma vez cada, e a receita congela. Se não passar, não rodo mais
sementes: escolho entre a H22 e o `h24_n10`.

**Rodou (22/12): não passou.** Média do `similares` 64,6; `confiabilidade` 97,7, BFCL 88,7 e ENEM −1,0 passaram. Está em
`Experimentos.md`, junto com a conta do limite igual para todos (o BFCL empata com o `decider-4b`).

### Congelado: o n10e3 vira a primeira versão (22/12)

Escolhi publicar o `n10e3` (H24c). É uma exceção: ele não passou no critério, e a regra mandava escolher entre a H22 e o
`h24_n10`. Escolhi porque, contra a H22, ele ganha 8 pontos no `similares`, perde 0,7 no BFCL e fica igual no ENEM. A
ficha do modelo vai dizer que ele não passou. O objetivo é um modelo usável, não ganhar do `decider-4b`.

Publico a **semente 0** (`lumi_h24c_s0`), fixada antes de ver a confirmação. Ela é a melhor das três no `similares` da
metade A, então os números da ficha são a média das três, não os dela.

**Confirmação, uma vez:** metade B do MetaTool e as 819 questões do ENEM, nas três sementes. Não escolho mais nada com
ela: o que sair vai para a ficha. Só paro a publicação se a média do ENEM "degradar".

**Confirmado (22/12):** MetaTool B 64,7 e 97,1; ENEM 0,0. Está em `Experimentos.md`. Agora: juntar o adaptador
(`scripts/juntar_adaptador.py`), converter para GGUF (`slurm/exportar_gguf.sbatch`) e conferir se responde igual.

**No PC (22/12):** o GGUF Q8 responde igual ao cluster e decide em 50 a 75 ms. O comando `decidir`
está pronto. Tudo em `Experimentos.md`. Próximo: testar num agente de verdade, com pedidos indiretos em português
("tô livre sexta?"), que ele recusou no teste rápido.

## Teste de pedidos indiretos em português (critério escrito em 22/12, antes de rodar)

**Pergunta:** ele recusa mais quando o pedido é indireto ("essa semana vai ser puxada pra mim?") do que quando é direto
("lista os eventos desta semana")? E isso veio do nosso treino?

**Teste:** `configs/pedidos_pt.json`, 8 assuntos, 48 ferramentas, 96 intenções ditas dos dois jeitos. Cada pedido também roda
sem a ferramenta certa no menu (aí a certa é "nenhuma"), e há 64 pedidos que nenhuma ferramenta atende. As frases foram
escritas pelo Claude, sem repetir as 15 do teste rápido. 4 assuntos agora (A); 4 ficam guardados (B) para confirmar um conserto.

**Leitura, com a média das 3 sementes do n10e3, na metade A:**
1. O problema existe se o acerto nos indiretos ficar 10 pontos ou mais abaixo dos diretos, com o IC fora do zero.
2. É recusa se mais da metade dos erros nos indiretos for "nenhuma".
3. Veio do nosso treino se ele disser "nenhuma" nos indiretos 10 pontos ou mais que o Lumi original, com o IC fora do zero.

Se 1 e 2 derem sim: tento primeiro um conserto sem treino (texto da opção "nenhuma" ou limite), escolhido na A e
confirmado uma vez na B, sem perder nos pedidos em que nenhuma ferramenta serve.

**Conserto sem treino (regra escrita em 22/12, antes de testar):** 5 textos novos para a pergunta e a opção "nenhuma"
(`scripts/conserto_nenhuma.py`), cada um com vários limites para a "nenhuma" ganhar. Na metade A, fica o que mais acerta nos
indiretos, desde que a média dos 4 tipos em que nenhuma serve caia no máximo 2 pontos e os diretos não caiam. Só vale a
pena se ganhar 10 pontos ou mais nos indiretos. Depois: BFCL (pode cair no máximo 1) e a metade B, uma vez.

**Resultado (22/12):** o problema existe, é recusa, e já vinha do Lumi original. O conserto sem treino ganhou 8,4 pontos e não
passou. Números em `Experimentos.md`. Falta decidir: publicar o n10e3 com esse limite no card, ou tentar antes um treino
com pedidos indiretos em português (a metade B está guardada para ele).

## H26: treinar com pedidos indiretos em português (critério escrito em 22/12, antes de gerar os dados)

**O que mudou o plano:** sem contar o "nenhuma", o `n10e3` já põe a ferramenta certa em 1º em 87,8% dos indiretos (acerta
48,3%). Ele entende o pedido e desiste. O `decider-4b` faz 96,9% e 81,2%.

**Dados:** um modelo professor (`Qwen/Qwen3.6-27B`, Apache-2.0) escreve menus e pedidos em português, e depois responde de
novo sem ver o gabarito, nas 2 ordens. Só fica o que ele acerta nas duas. É o método do `decider-4b`. "Nenhuma" é a certa em
uns 15% dos casos novos. Os assuntos dos testes ficam de fora. Leio 40 exemplos antes do treino: com mais de 4 errados ou
forçados, gero de novo.

**Braços**, na receita do `n10e3` (âncora de 1024 tokens), semente 0, mesmo tamanho e mesmas intenções:
- `h26_ind`: cada intenção dita de um jeito direto e de um indireto;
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

A 2ª tentativa também não passou (sem a certa indireto 79,2, meta 90; BFCL 86,9, meta 87,8), e a regra era não treinar mais.
**Mudei a regra a pedido do Felipe**, só para isto: a mesma receita e os mesmos dados com as sementes 1 e 2, e a média exata dos
três adaptadores ("sopa", como no DecisionBank). Nada é escolhido olhando a metade A.

**Publico a média se**, na metade A, ela continuar passando em tudo que a semente 0 passa (indireto ≥ 70, direto ≥ 93, sem a certa
direto e perto ≥ 90, MetaTool ≥ 65,3 e ≥ 95,3, ENEM não "degrada") e, nos dois itens que faltam, não ficar abaixo da média das
três sementes. Se não, publico a semente 0. Os cortes da tabela original não mudam: se ela não chegar neles, digo que não passou.

Depois, a metade B dos dois testes, uma vez, só no modelo escolhido. E acabou o treino para 31/12.

### H27: a mesma receita sem os `traces` (escrito em 23/12, antes de rodar)

Os 276 casos dos `traces` foram escritos pelo Llama 3.3, e a licença dele exige "Llama" no começo do nome de um modelo treinado
com esse texto e distribuído. O nome vai ser sem "Llama", então o modelo publicado precisa ser treinado sem eles. É a segunda
exceção à regra de não treinar mais, pelo mesmo motivo escrito aqui: licença, não resultado.

**O que muda:** só isto. Os `traces` saem do treino da H4 (`runs/h4_log_sem_traces`, 20.074 casos em vez de 20.350), do replay da H26
e do ajuste de temperatura do modelo final. A avaliação continua lendo o `dev` deles. Dados novos, âncora, passos e sementes (0, 1 e 2)
iguais aos do `h26_ind2`. O modelo é a média das três sementes, decidida antes.

**Metas:** a tabela da H26, sem mudar nenhum corte, na metade A. A escolha entre a média e a semente 0 segue a regra da seção anterior.

**Piorou por tirar os `traces`?** Comparo a média sem eles com a média com eles, nos mesmos casos. Piorou se o IC 95% da diferença
ficar inteiro abaixo de zero no indireto, no sem a certa indireto ou no BFCL, ou se o ENEM der "degrada". Aí o Felipe escolhe entre
esta versão e a outra com "Llama" no nome. Se não, publico esta.

A metade B dos dois testes roda uma vez, só no modelo escolhido aqui. A média com os `traces` não passa por ela.
