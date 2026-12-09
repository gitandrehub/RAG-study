"""DPR (Karpukhin et al. 2020) con i checkpoint addestrati su Natural Questions.

- naive: ogni chunk passa da solo nel context encoder; il vettore è il [CLS]
  (pooler_output), come in DPR. Testi oltre `max_token` vengono troncati.
- late: il documento intero passa nel context encoder a finestre da
  `max_token` token; il vettore di un chunk è la media normalizzata dei vettori
  dei suoi token. Limite: DPR è addestrato sul [CLS], non sulla media dei token.

Il punteggio è il prodotto scalare tra domanda e chunk. `dispositivo`: vedi
`retrieval.dispositivo.scegli` (auto, cpu, cuda, dml). Sempre in fp32.
"""

import numpy as np

from chunking.late import pool_span
from chunking.tipi import Chunk
from retrieval.dispositivo import scegli
from retrieval.finestre import token_a_finestre


class DPR:
    def __init__(self, nome_domanda: str, nome_contesto: str, max_token: int = 512, late_overlap: int = 128,
                 dispositivo: str = "auto") -> None:
        import torch
        from transformers import (BertTokenizerFast, DPRContextEncoder,
                                  DPRQuestionEncoder)

        self._torch = torch
        # stesso vocabolario BERT uncased per i due encoder
        self._tok_q = BertTokenizerFast.from_pretrained(nome_domanda)
        self._tok_c = BertTokenizerFast.from_pretrained(nome_contesto)
        self._dev = scegli(dispositivo)
        self._q = DPRQuestionEncoder.from_pretrained(nome_domanda).eval().to(self._dev)
        self._c = DPRContextEncoder.from_pretrained(nome_contesto).eval().to(self._dev)
        self.max_token, self.late_overlap = max_token, late_overlap

    def codifica_domande(self, testi: list[str]) -> np.ndarray:
        x = self._tok_q(testi, return_tensors="pt", padding=True, truncation=True, max_length=self.max_token)
        with self._torch.no_grad():
            return self._q(**x.to(self._dev)).pooler_output.float().cpu().numpy()

    def n_token(self, testo: str) -> int:
        """Token del testo con [CLS] e [SEP], senza troncare."""
        return len(self._tok_c(testo, add_special_tokens=True, truncation=False)["input_ids"])

    def codifica_chunk(self, testi: list[str], batch: int = 16) -> tuple[np.ndarray, int]:
        """Vettori [CLS] dei chunk e numero di chunk troncati."""
        lunghezze = [self.n_token(t) for t in testi]
        ordine = np.argsort(lunghezze)[::-1]  # lotti di lunghezza simile
        out = np.zeros((len(testi), 768), dtype=np.float32)
        for i in range(0, len(ordine), batch):
            idx = ordine[i : i + batch]
            x = self._tok_c([testi[j] for j in idx], return_tensors="pt", padding=True,
                            truncation=True, max_length=self.max_token)
            with self._torch.no_grad():
                out[idx] = self._c(**x.to(self._dev)).pooler_output.float().cpu().numpy()
        return out, sum(n > self.max_token for n in lunghezze)

    def _avanti(self, ids: list[int]) -> np.ndarray:
        x = self._torch.tensor([[self._tok_c.cls_token_id, *ids, self._tok_c.sep_token_id]]).to(self._dev)
        with self._torch.no_grad():
            h = self._c.ctx_encoder.bert_model(input_ids=x, attention_mask=self._torch.ones_like(x)).last_hidden_state
        return h[0, 1:-1].float().cpu().numpy()

    def token_embeddings(self, testo: str) -> tuple[list[tuple[int, int]], np.ndarray]:
        enc = self._tok_c(testo, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        coppie = [(i, tuple(o)) for i, o in zip(enc["input_ids"], enc["offset_mapping"]) if o[1] > o[0]]
        ids = [i for i, _ in coppie]
        offsets = [o for _, o in coppie]
        return offsets, token_a_finestre(ids, self._avanti, self.max_token, 2, self.late_overlap)

    def embedding_late(self, testo_doc: str, chunks: list[Chunk]) -> np.ndarray:
        """Un vettore late per chunk dello stesso documento, nello stesso ordine."""
        offsets, emb = self.token_embeddings(testo_doc)
        return np.stack([pool_span(offsets, emb, c.inizio, c.fine) for c in chunks])
