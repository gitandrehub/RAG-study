"""Late chunking (Günther et al., 2409.04701): prima si codifica il documento
intero, poi si fa mean pooling dei token di ogni chunk.

Per i documenti più lunghi del contesto del modello si usa il "long late
chunking" (Algoritmo 2): macro-finestre che ripetono `overlap` token della
finestra precedente come contesto, tenendo solo i token nuovi.
"""

import numpy as np

from chunking.embedder import normalizza
from chunking.tipi import Chunk, Documento


def macro_finestre(n: int, l_max: int, overlap: int) -> list[tuple[int, int, int]]:
    """(inizio, fine, primo_da_tenere) sui token di contenuto. `l_max` comprende
    [CLS] e [SEP], quindi ogni finestra ha al più `l_max - 2` token."""
    contenuto = l_max - 2
    if not 0 <= overlap < contenuto:
        raise ValueError("serve 0 <= overlap < l_max - 2")
    finestre: list[tuple[int, int, int]] = []
    fine = 0
    while fine < n:
        inizio = max(fine - overlap, 0)
        primo = fine  # i token prima di `fine` sono già stati tenuti
        fine = min(inizio + contenuto, n)
        finestre.append((inizio, fine, primo))
    return finestre


def pool_span(offsets: list[tuple[int, int]], emb: np.ndarray, inizio: int, fine: int) -> np.ndarray:
    """Media normalizzata dei token interamente contenuti in [inizio, fine)."""
    maschera = np.array([inizio <= a and b <= fine for a, b in offsets], dtype=bool)
    if not maschera.any():
        return np.zeros(emb.shape[1], dtype=np.float32)
    return normalizza(emb[maschera].mean(axis=0, keepdims=True))[0]


class EncoderLate:
    """Embedding contestuali di token con un modello a mean pooling e contesto lungo."""

    def __init__(self, nome: str, l_max: int = 8192, overlap: int = 512, dispositivo: str = "cpu") -> None:
        """`dispositivo`: "cpu" (default, come nel piano 01) o "cuda"; i calcoli restano in fp32."""
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self._dev = torch.device(dispositivo)
        self._tok = AutoTokenizer.from_pretrained(nome)
        self._tok.model_max_length = 10**9  # tokenizziamo documenti interi
        self._modello = AutoModel.from_pretrained(nome, trust_remote_code=True).to(self._dev).eval()
        self.l_max, self.overlap = l_max, overlap

    def _avanti(self, ids: list[int]) -> np.ndarray:
        """Stati nascosti di [CLS] + ids + [SEP], token speciali compresi."""
        x = self._torch.tensor([[self._tok.cls_token_id, *ids, self._tok.sep_token_id]], device=self._dev)
        with self._torch.no_grad():
            h = self._modello(input_ids=x, attention_mask=self._torch.ones_like(x)).last_hidden_state
        return h[0].float().cpu().numpy()

    def token_embeddings(self, testo: str) -> tuple[list[tuple[int, int]], np.ndarray]:
        enc = self._tok(testo, add_special_tokens=False, return_offsets_mapping=True)
        coppie = [(i, o) for i, o in zip(enc["input_ids"], enc["offset_mapping"]) if o[1] > o[0]]
        ids = [i for i, _ in coppie]
        offsets = [tuple(o) for _, o in coppie]
        pezzi = []
        for inizio, fine, primo in macro_finestre(len(ids), self.l_max, self.overlap):
            h = self._avanti(ids[inizio:fine])[1:-1]  # [CLS] e [SEP] scartati
            pezzi.append(h[primo - inizio :])
        emb = np.concatenate(pezzi) if pezzi else np.zeros((0, 0), dtype=np.float32)
        return offsets, emb

    def embedding_testo(self, testo: str) -> np.ndarray:
        """Embedding "naive" di un testo da solo (mean pooling su tutti i token,
        come fa il modello di default): il termine di confronto del late."""
        ids = self._tok(testo, add_special_tokens=False)["input_ids"]
        return normalizza(self._avanti(ids).mean(axis=0, keepdims=True))[0]


def embedding_late(doc: Documento, chunks: list[Chunk], enc: EncoderLate) -> np.ndarray:
    """Un embedding late per chunk, nello stesso ordine di `chunks`."""
    offsets, emb = enc.token_embeddings(doc.testo)
    if not chunks:
        return np.zeros((0, emb.shape[1]), dtype=np.float32)
    return np.stack([pool_span(offsets, emb, c.inizio, c.fine) for c in chunks])
