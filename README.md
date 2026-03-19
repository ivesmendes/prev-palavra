# Laboratório 04: Transformer Completo "From Scratch"

## Visão Geral

Este repositório contém uma implementação educacional de um **Transformer completo (Encoder–Decoder)** usando exclusivamente **Python (PyTorch)**, com foco em montar do zero os blocos do modelo e testar o **fluxo fim a fim** via inferência auto-regressiva.

O trabalho segue a arquitetura descrita em:

> Vaswani et al., 2017 — *Attention Is All You Need*

Como é um projeto educativo, o modelo implementado valida principalmente a **estrutura correta** (Q/K/V, residual + LayerNorm, máscara causal no decoder, cross-attention) e o **loop de geração** até o token `<eos>`.

Nesta versão, a frase de entrada (encoder) usada na demo é:
`a lua brilha hoje`

## Objetivo

Montar e integrar:

1. **Tarefa 1 (blocos base):** atenção escalada, FFN e Add & Norm.
2. **Tarefa 2 (encoder):** empilhamento de blocos com self-attention.
3. **Tarefa 3 (decoder):** masked self-attention + cross-attention usando a memória Z do encoder.
4. **Tarefa 4 (inferência):** loop auto-regressivo começando em `<start>` e parando em `<eos>`.

## Estrutura do Projeto

```
prev-palavra/
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
└── src/
    ├── attention.py
    ├── ffn.py
    ├── add_norm.py
    ├── masks.py
    ├── multi_head_attention.py
    ├── positional_encoding.py
    ├── encoder_block.py
    ├── decoder_block.py
    └── transformer_toy.py
```

## Arquitetura do Transformer (Encoder–Decoder)

```
ENTRADA (encoder ids)
          │
          ▼
     Embedding + PositionalEncoding
          │
          ▼
     N × EncoderBlock
          │
          ▼
              Z (memória contextualizada)
          │
          ▼
        DECODER
   (Embedding + PositionalEncoding)
          │
          ▼
     N × DecoderBlock(Z)
          │
          ▼
   Linear(d_model → vocab_size)
          │
          ▼
        Softmax → P(next_token)
```

## Componentes Implementados

### Tarefa 1 — Blocos de Montar

#### `scaled_dot_product_attention(Q, K, V, mask)`
A atenção calcula:

1. `scores = Q @ K^T / sqrt(d_k)`
2. aplica `mask` quando necessário (no decoder, a máscara impede olhar para o futuro via `-inf` antes do softmax)
3. `probs = softmax(scores)`
4. `output = probs @ V`

Arquivo: `src/attention.py`

#### FFN (Feed-Forward Network)
Cada posição do token passa por:

`Linear(d_model → d_ff) → ReLU → Linear(d_ff → d_model)`

Arquivo: `src/ffn.py`

#### Add & Norm (Conexão Residual + LayerNorm)
A saída de cada subcamada segue:

`Output = LayerNorm(x + Sublayer(x))`

O código implementa isso em:

`AddAndNorm.forward(x, sublayer_out)`

Arquivo: `src/add_norm.py`

### Tarefa 2 — Pilha do Encoder

O encoder lê os ids da entrada, soma embedding + positional encoding e então empilha `N` blocos:

Fluxo dentro de `EncoderBlock`:

`Self-Attention → Add & Norm → FFN → Add & Norm`

Arquivo: `src/encoder_block.py`

A saída final do encoder é a memória `Z` (representações contextualizadas).

### Tarefa 3 — Pilha do Decoder

O decoder gera a sequência com base no que já foi produzido e na memória `Z`:

Fluxo dentro de `DecoderBlock`:

`Masked Self-Attention → Add & Norm → Cross-Attention (Q do decoder, K/V da memória Z) → Add & Norm → FFN → Add & Norm`

Arquivo: `src/decoder_block.py`

A máscara causal do decoder impede acesso ao “futuro” durante a geração.

Máscara causal: `src/masks.py`

Por fim, o modelo projeta para o tamanho do vocabulário com:

`Linear(d_model → vocab_size)`

e o cálculo de probabilidades do próximo token é feito na inferência com `softmax`.

Arquivo: `src/transformer_toy.py`

### Tarefa 4 — Inferência Auto-regressiva (Loop do Decoder)

No `main.py`, a inferência funciona assim:

1. Codificar a frase do encoder uma única vez: `Z = modelo.encode(src)`
2. Inicializar o decoder com `[<start>]`
3. Repetir:
   - criar máscara causal para o tamanho atual da sequência gerada
   - rodar `decode_passo()` passando `y_atual` e a memória `Z`
   - pegar o último passo (`logits[:, -1, :]`)
   - transformar em probabilidades com `softmax`
   - escolher a próxima palavra com `argmax`
   - concatenar ao histórico do decoder
4. Parar quando sair `<eos>` ou atingir um limite máximo de passos

Arquivo: `main.py`

## Parâmetros Usados no Demo

| Parâmetro | Valor |
|---------|-------|
| `d_model` | 64 |
| `num_heads` | 4 |
| `d_ff` | 256 |
| `num_camadas` | 2 |
| `max_len` | 128 |

## Como Executar

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
python main.py --treino
```

- `python main.py` roda com pesos aleatórios: o decoder pode ou não chegar em `<eos>`.
- `python main.py --treino` roda um treino toy mínimo com alvo fake apenas para demonstrar o **while terminando em `<eos>`**.

## Observação Sobre “Uso de IA”

O desenvolvimento do código contou com apoio de ferramentas de Inteligência Artificial generativa para ajudar na organização, na documentação e na checagem do material (modelagem e integrações).

Além disso, todo o código passou por validação manual para garantir que estava alinhado às exigências do laboratório e refletia entendimento dos conceitos implementados.

Revisado por **[Ives Leonardo Mendes Lima]**.
