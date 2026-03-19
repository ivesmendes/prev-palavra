import sys
import os

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
import torch.nn as nn

from src.masks import mascara_causal
from src.transformer_toy import TransformerToy

PAD_IDX = 0
START_IDX = 1
EOS_IDX = 2

PALAVRAS = [
    "<pad>",
    "<start>",
    "<eos>",
    "a",
    "lua",
    "brilha",
    "hoje",
    "noite",
    "estrela",
    "ceu",
    "claro",
]
palavra_para_id = {p: i for i, p in enumerate(PALAVRAS)}
id_para_palavra = {i: p for i, p in enumerate(PALAVRAS)}

TAM_VOCAB = len(PALAVRAS)


def frase_para_ids(texto):
    partes = texto.lower().strip().split()
    ids = []
    for p in partes:
        if p not in palavra_para_id:
            raise ValueError(f"palavra fora do vocab toy: {p}")
        ids.append(palavra_para_id[p])
    return ids


def treino_bem_simples(modelo, device, ids_src, epocas=1200):
    modelo.train()
    otim = torch.optim.Adam(modelo.parameters(), lr=0.002)
    perda_fn = nn.CrossEntropyLoss()

    src = torch.tensor([ids_src], dtype=torch.long, device=device)
    id_ceu = palavra_para_id["ceu"]
    tgt_entrada = torch.tensor([[START_IDX, id_ceu]], dtype=torch.long, device=device)
    alvo = torch.tensor([[id_ceu, EOS_IDX]], dtype=torch.long, device=device)

    for i in range(epocas):
        otim.zero_grad()
        Z = modelo.encode(src)
        mask = mascara_causal(tgt_entrada.size(1), device=device)
        logits = modelo.decode_passo(tgt_entrada, Z, mask)
        loss = perda_fn(logits.reshape(-1, TAM_VOCAB), alvo.reshape(-1))
        loss.backward()
        otim.step()
        if (i + 1) % 400 == 0:
            print("  treino passo", i + 1, "loss=", round(loss.item(), 4))
    modelo.eval()


def main():
    com_treino = "--treino" in sys.argv

    torch.manual_seed(42)

    texto_fonte = "a lua brilha hoje"
    ids_encoder = frase_para_ids(texto_fonte)
    print("Frase de entrada (encoder):", texto_fonte)
    print("IDs:", ids_encoder)

    device = torch.device("cpu")
    modelo = TransformerToy(
        vocab_size=TAM_VOCAB,
        d_model=64,
        num_heads=4,
        d_ff=256,
        num_camadas=2,
        pad_idx=PAD_IDX,
    ).to(device)

    if com_treino:
        print("\nRodando treino toy (alvo: <start> -> ceu -> <eos>)...")
        treino_bem_simples(modelo, device, ids_encoder)
    else:
        modelo.eval()

    src = torch.tensor([ids_encoder], dtype=torch.long, device=device)
    with torch.no_grad():
        Z = modelo.encode(src)
    print("Memoria Z (encoder) shape:", Z.shape)

    gerados = [START_IDX]
    max_passos = 20

    print("\n--- Geracao (decoder) ---")
    with torch.no_grad():
        passo = 0
        while passo < max_passos:
            tgt = torch.tensor([gerados], dtype=torch.long, device=device)
            tam = tgt.size(1)
            mask = mascara_causal(tam, device=device)
            logits = modelo.decode_passo(tgt, Z, mask)
            ultimo = logits[:, -1, :]
            probs = torch.softmax(ultimo, dim=-1)
            proximo = int(probs.argmax(dim=-1).item())

            if proximo == EOS_IDX:
                print(f"passo {passo + 1}: <eos> (fim)")
                break

            gerados.append(proximo)
            pal = id_para_palavra.get(proximo, "?")
            print(f"passo {passo + 1}: id={proximo} -> '{pal}'")
            passo += 1

        if passo >= max_passos:
            print(
                "(parou no limite de passos; tente: python main.py --treino para ver <eos> mais cedo)"
            )

    tokens_finais = [id_para_palavra[i] for i in gerados if i not in (PAD_IDX, START_IDX)]
    print("\nSequencia gerada (ids):", gerados)
    print("Como texto:", " ".join(tokens_finais))


if __name__ == "__main__":
    main()
