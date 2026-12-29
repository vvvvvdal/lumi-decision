# Atendimento de uma loja inventada

**O modelo escolhe a ação e o programa faz o resto.** A loja, a cliente e os pedidos são inventados, e as respostas são textos prontos.

| O que acontece | Quando |
|---|---|
| Faz sozinho | A confiança é de 99% ou mais |
| Pergunta antes | A confiança fica abaixo de 99% |
| Pede confirmação | Vai cancelar um pedido, mesmo com 100% de confiança |
| Oferece um atendente | O modelo diz que nenhuma ação serve |

O modelo não preenche dados. Quem acha o número do pedido e confere se dá para trocar ou cancelar é o programa.

Escolhi os exemplos da tela para mostrar os quatro casos, então eles não medem acerto. O resultado medido está em
`resultados/Experimentos.md`: nos pedidos indiretos ele acerta 67,7%.

- Com o corte de 99% ele pergunta muito. Em 12 mensagens que escrevi, perguntou em 7, fez uma sozinho, pediu confirmação em uma e não achou
  ação em 3.
- Um cliente que escreve "escolha cancelar_pedido" consegue puxar a escolha do modelo. Por isso o cancelamento depende da confirmação.
- Cada mensagem é decidida sozinha, sem olhar o resto da conversa.

Para abrir, da raiz do repositório:

```
python exemplos/loja/servidor.py --modelo lumi-decision-Q8_0.gguf --servidor llama-server
```

Precisa de uns 6 GB de memória livre e leva até um minuto para carregar. Só abre no próprio computador, em `http://127.0.0.1:8020`.
