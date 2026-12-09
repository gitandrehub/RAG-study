"""Embedder di frasi usati dal semantic chunking e dal giudice di coerenza.

Tutti restituiscono vettori normalizzati L2: così il coseno è un prodotto
scalare e i tre modelli si confrontano con la stessa formula.
"""

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def encode(self, testi: list[str]) -> np.ndarray:
        """Matrice (n, d) con righe di norma 1."""
        ...


def normalizza(m: np.ndarray) -> np.ndarray:
    norme = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norme == 0, 1.0, norme)


def lotti_per_budget(lunghezze: list[int], budget: int) -> list[list[int]]:
    """Indici raggruppati in lotti con (n. testi x lunghezza massima) <= budget.

    Con lotti a numero fisso, le unità più lunghe finiscono insieme e il padding
    fa esplodere la memoria dell'attention (O(lotto x L^2)). Un testo oltre il
    budget sta da solo."""
    ordine = sorted(range(len(lunghezze)), key=lambda i: -lunghezze[i])
    lotti: list[list[int]] = []
    for i in ordine:
        if lotti and (len(lotti[-1]) + 1) * lunghezze[lotti[-1][0]] <= budget:
            lotti[-1].append(i)
        else:
            lotti.append([i])
    return lotti


class EmbedderST:
    """Modelli sentence-transformers (MiniLM, e5, jina come giudice).

    `modello` serve ai test per iniettare un finto senza scaricare nulla."""

    def __init__(
        self,
        nome: str,
        prefisso: str = "",
        trust_remote_code: bool = False,
        batch_size: int = 64,
        modello=None,
        budget_token: int | None = None,
    ) -> None:
        if modello is None:
            from sentence_transformers import SentenceTransformer

            modello = SentenceTransformer(nome, device="cpu", trust_remote_code=trust_remote_code)
        self._modello = modello
        self._prefisso = prefisso
        self._batch_size = batch_size
        self._budget = budget_token

    def _lunghezze(self, testi: list[str]) -> list[int]:
        tok = getattr(self._modello, "tokenizer", None)
        if tok is None:  # modelli finti nei test: basta una misura monotona
            return [len(t) for t in testi]
        return [len(x) for x in tok(testi, add_special_tokens=True)["input_ids"]]

    def encode(self, testi: list[str]) -> np.ndarray:
        if not testi:
            return np.zeros((0, 0), dtype=np.float32)
        testi = [self._prefisso + t for t in testi]
        if self._budget is None:
            return normalizza(self._encode(testi, self._batch_size))
        risultato: np.ndarray | None = None
        for lotto in lotti_per_budget(self._lunghezze(testi), self._budget):
            emb = self._encode([testi[i] for i in lotto], len(lotto))
            if risultato is None:
                risultato = np.zeros((len(testi), emb.shape[1]), dtype=np.float32)
            risultato[lotto] = emb
        return normalizza(risultato)

    def _encode(self, testi: list[str], batch_size: int) -> np.ndarray:
        emb = self._modello.encode(
            testi, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(emb, dtype=np.float32)
