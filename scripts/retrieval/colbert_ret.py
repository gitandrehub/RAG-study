"""ColBERTv2 con la libreria ufficiale (stanford-futuredata/colbert, colbert-ai).

Codifica con `Checkpoint` e punteggio esatto con `colbert_score` (MaxSim: per
ogni token della domanda il massimo prodotto scalare con i token del chunk,
sommato), su tutti i chunk e senza indice PLAID.

Su Windows l'estensione C++ della libreria (`segmented_maxsim.cpp`) non si
compila, perché usa pthread. Serve solo al punteggio "packed" dell'indice
PLAID, che qui non si usa: la si salta con il flag di classe che la libreria
stessa controlla (`ColBERT.loaded_extensions`).

- naive: ogni chunk passa da solo nel doc encoder (al più `doc_maxlen` token,
  [CLS] [D] ... [SEP]); si tengono i vettori dei token non di punteggiatura,
  come fa la libreria.
- late: il documento intero passa nel doc encoder a finestre da `doc_maxlen`
  token; ogni chunk tiene i vettori dei propri token, contestualizzati sul
  documento (senza [CLS], [D] e [SEP]).

Su GPU (CUDA) la libreria codifica in precisione mista e restituisce i
vettori in fp16, come nel suo uso normale; su CPU resta in fp32.
"""

import numpy as np

from chunking.tipi import Chunk
from retrieval.dispositivo import scegli
from retrieval.finestre import token_a_finestre, token_nello_span


class ColBERTRet:
    def __init__(self, checkpoint: str, doc_maxlen: int = 512, query_maxlen: int = 32, late_overlap: int = 128,
                 dispositivo: str = "auto") -> None:
        import torch
        from colbert.infra import ColBERTConfig
        from colbert.modeling.checkpoint import Checkpoint
        from colbert.modeling.colbert import ColBERT, colbert_score

        ColBERT.loaded_extensions = True  # niente compilazione di segmented_maxsim.cpp
        self._torch, self._score = torch, colbert_score
        if dispositivo == "dml":
            raise ValueError("ColBERT: la libreria supporta solo CPU e CUDA")
        self._dev = scegli(dispositivo)
        self.cfg = ColBERTConfig(doc_maxlen=doc_maxlen, query_maxlen=query_maxlen)
        # la libreria decide CPU/GPU da total_visible_gpus (di default: le GPU visibili)
        self.cfg.total_visible_gpus = 1 if self._dev.type == "cuda" else 0
        self._ck = Checkpoint(checkpoint, colbert_config=self.cfg)
        # Checkpoint fonde la config con quella del checkpoint: riallinea il dispositivo anche lì
        self._ck.colbert_config.total_visible_gpus = self.cfg.total_visible_gpus
        self._ck.use_gpu = self._dev.type == "cuda"
        if self._ck.use_gpu:
            self._ck = self._ck.cuda()
        self._tok = self._ck.doc_tokenizer.tok
        self.doc_maxlen, self.late_overlap = doc_maxlen, late_overlap

    def codifica_domande(self, testi: list[str]):
        with self._torch.no_grad():
            return self._ck.queryFromText(testi)

    def n_token(self, testo: str) -> int:
        """Token di contenuto del testo, senza troncare."""
        return len(self._tok(testo, add_special_tokens=False, truncation=False)["input_ids"])

    def codifica_chunk(self, testi: list[str], batch: int = 16) -> tuple[list[np.ndarray], int]:
        """Vettori dei token di ogni chunk e numero di chunk troncati
        (oltre `doc_maxlen` - 3 token di contenuto)."""
        lunghezze = [self.n_token(t) for t in testi]
        ordine = np.argsort(lunghezze)[::-1]
        out: list[np.ndarray] = [np.zeros((0, 128), dtype=np.float32)] * len(testi)
        for i in range(0, len(ordine), batch):
            idx = ordine[i : i + batch]
            ids, am = self._ck.doc_tokenizer.tensorize([testi[j] for j in idx])
            with self._torch.no_grad():
                D, mask = self._ck.doc(ids, am, keep_dims="return_mask")
            for riga, j in enumerate(idx):
                out[j] = D[riga][mask[riga, :, 0].bool()].float().cpu().numpy()
        return out, sum(n > self.doc_maxlen - 3 for n in lunghezze)

    def _avanti(self, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        dt = self._ck.doc_tokenizer
        x = self._torch.tensor([[dt.cls_token_id, dt.D_marker_token_id, *ids, dt.sep_token_id]])
        with self._torch.no_grad():
            D = self._ck.doc(x, self._torch.ones_like(x), keep_dims=True)
        tenere = np.array(self._ck.mask(x, skiplist=self._ck.skiplist)[0], dtype=bool)
        return D[0, 2:-1].float().cpu().numpy(), tenere[2:-1]

    def token_embeddings(self, testo: str) -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray]:
        """Offset, vettori e maschera "non punteggiatura" di ogni token del documento."""
        enc = self._tok(testo, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        coppie = [(i, tuple(o)) for i, o in zip(enc["input_ids"], enc["offset_mapping"]) if o[1] > o[0]]
        ids = [i for i, _ in coppie]
        offsets = [o for _, o in coppie]

        def avanti(finestra: list[int]) -> np.ndarray:
            h, t = self._avanti(finestra)
            return np.concatenate([h, t[:, None].astype(np.float32)], axis=1)  # la maschera viaggia con i vettori

        misto = token_a_finestre(ids, avanti, self.doc_maxlen, 3, self.late_overlap)
        if len(misto) == 0:
            return offsets, np.zeros((0, 128), dtype=np.float32), np.zeros(0, dtype=bool)
        return offsets, misto[:, :-1], misto[:, -1] > 0.5

    def vettori_late(self, testo_doc: str, chunks: list[Chunk]) -> list[np.ndarray]:
        offsets, emb, tenere = self.token_embeddings(testo_doc)
        return [emb[token_nello_span(offsets, c.inizio, c.fine) & tenere] for c in chunks]

    def prepara(self, vettori: list[np.ndarray], batch: int = 256) -> list[tuple[np.ndarray, object, object]]:
        """Lotti di chunk di lunghezza simile, già imbottiti per `colbert_score`.
        Un chunk senza vettori riceve un vettore nullo, così il suo punteggio è 0."""
        vettori = [v if len(v) else np.zeros((1, 128), dtype=np.float32) for v in vettori]
        ordine = np.argsort([len(v) for v in vettori])
        lotti = []
        for i in range(0, len(ordine), batch):
            idx = ordine[i : i + batch]
            L = max(len(vettori[j]) for j in idx)
            D = np.zeros((len(idx), L, 128), dtype=np.float32)
            M = np.zeros((len(idx), L, 1), dtype=np.float32)
            for r, j in enumerate(idx):
                D[r, : len(vettori[j])] = vettori[j]
                M[r, : len(vettori[j])] = 1
            lotti.append((idx, self._torch.from_numpy(D).to(self._dev), self._torch.from_numpy(M).to(self._dev)))
        return lotti

    def punteggi(self, Q, lotti: list, n: int) -> np.ndarray:
        """Punteggi MaxSim di una domanda (Q: 1 × query_maxlen × 128) su tutti i chunk."""
        out = np.zeros(n, dtype=np.float64)
        with self._torch.no_grad():
            for idx, D, M in lotti:
                out[idx] = self._score(Q, D, M, self.cfg).double().cpu().numpy()
        return out
