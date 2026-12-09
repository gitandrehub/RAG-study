"""Reranker: riassegnano un punteggio ai candidati di un retriever
leggendo insieme domanda e testo.

Tre famiglie, con la stessa interfaccia `punteggi(domanda, testi) -> np.ndarray`
(un punteggio per testo, nell'ordine dei testi; più alto = più rilevante):
- `RerankerSeqCls`: cross-encoder con una testa di classificazione (ms-marco,
  bge-reranker-v2-m3, nemotron); il logit è il punteggio;
- `RerankerQwen3`: Qwen3-Reranker, un LLM a cui si chiede "yes" o "no" con il
  prompt della pagina del modello; il punteggio è P("yes");
- `RerankerJina`: jina-reranker-v3, che legge i documenti insieme (listwise)
  con il metodo `rerank` del suo codice.

`troncati` conta le coppie domanda + testo tagliate dalla lunghezza massima
(cumulativo tra le chiamate); None se il codice del modello non lo dice.
Solo calcolo, nessun file.
"""

import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from retrieval.dispositivo import scegli

ISTRUZIONE_QWEN3 = "Given a web search query, retrieve relevant passages that answer the query"
_PREFISSO_QWEN3 = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
                   "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
_SUFFISSO_QWEN3 = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def riordina(candidati: Sequence[int], punteggi: np.ndarray) -> list[tuple[int, float]]:
    """(chunk, punteggio) in ordine decrescente di punteggio; a parità resta
    davanti il chunk che era più in alto tra i candidati."""
    p = np.asarray(punteggi, dtype=float)
    if len(p) != len(candidati):
        raise ValueError(f"{len(p)} punteggi per {len(candidati)} candidati")
    if not np.all(np.isfinite(p)):
        raise ValueError(f"punteggi non finiti (NaN o infiniti) in posizione {np.flatnonzero(~np.isfinite(p)).tolist()}")
    ordine = sorted(range(len(p)), key=lambda i: (-p[i], i))
    return [(candidati[i], float(p[i])) for i in ordine]


def testo_nemotron(domanda: str, testo: str) -> str:
    """Ingresso di llama-nemotron-rerank-1b-v2, come nella pagina del modello."""
    return f"question:{domanda} \n \n passage:{testo}"


def prompt_qwen3(istruzione: str, domanda: str, documento: str) -> tuple[str, str, str]:
    """Prefisso, contenuto e suffisso del prompt di Qwen3-Reranker (pagina del modello).
    Il contenuto è la parte che si tronca se la coppia è troppo lunga."""
    return _PREFISSO_QWEN3, f"<Instruct>: {istruzione}\n<Query>: {domanda}\n<Document>: {documento}", _SUFFISSO_QWEN3


def punteggi_da_rerank(risultati: list[dict], n: int) -> np.ndarray:
    """Riporta nell'ordine dei testi di ingresso i risultati di `rerank` di jina
    (ordinati per punteggio, ciascuno con il suo `index`)."""
    p = np.full(n, np.nan)
    for r in risultati:
        p[int(r["index"])] = float(r["relevance_score"])
    mancanti = np.flatnonzero(np.isnan(p)).tolist()
    if mancanti:
        raise ValueError(f"rerank non ha restituito i testi in posizione {mancanti}")
    return p


def _dtype(nome: str, dev):
    import torch

    if getattr(dev, "type", "") != "cuda":
        return torch.float32  # fp16 su CPU è lento o non supportato
    return {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}[nome]


class RerankerSeqCls:
    """Cross-encoder con testa di classificazione; `formato` = "coppia" (domanda e
    testo come coppia del tokenizer) o "nemotron" (un solo testo, `testo_nemotron`)."""

    def __init__(self, repo: str, max_token: int, formato: str = "coppia", dispositivo: str = "auto",
                 dtype: str = "fp16", trust_remote_code: bool = False, padding_sinistra: bool = False,
                 lotto: int = 16, modello=None, tokenizer=None) -> None:
        import torch

        if formato not in ("coppia", "nemotron"):
            raise ValueError(f"formato sconosciuto: {formato}")
        self._torch = torch
        self._dev = scegli(dispositivo)
        self.repo, self.max_token, self.formato, self.lotto = repo, max_token, formato, lotto
        self.troncati: int | None = 0
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=trust_remote_code)
            if padding_sinistra:
                tokenizer.padding_side = "left"
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
        if modello is None:
            from transformers import AutoModelForSequenceClassification

            modello = AutoModelForSequenceClassification.from_pretrained(
                repo, trust_remote_code=trust_remote_code, torch_dtype=_dtype(dtype, self._dev)).eval().to(self._dev)
            if getattr(modello.config, "pad_token_id", None) is None:
                modello.config.pad_token_id = tokenizer.pad_token_id
        self._tok, self._modello = tokenizer, modello

    def _ingresso(self, domanda: str, testi: list[str]) -> tuple[list[str], list[str] | None]:
        if self.formato == "nemotron":
            return [testo_nemotron(domanda, t) for t in testi], None
        return [domanda] * len(testi), list(testi)

    def punteggi(self, domanda: str, testi: list[str]) -> np.ndarray:
        a, b = self._ingresso(domanda, testi)
        for i in range(len(a)):
            n = len(self._tok(a[i], b[i] if b else None, add_special_tokens=True)["input_ids"])
            self.troncati += n > self.max_token
        out = []
        for i in range(0, len(a), self.lotto):
            x = self._tok(a[i : i + self.lotto], b[i : i + self.lotto] if b else None, padding=True,
                          truncation=True, max_length=self.max_token, return_tensors="pt")
            with self._torch.no_grad():
                out.append(self._modello(**x.to(self._dev)).logits.view(-1).float().cpu().numpy())
        return np.concatenate(out)


class RerankerQwen3:
    """Qwen3-Reranker: P("yes") contro "no" sull'ultimo token, con il prompt della pagina."""

    def __init__(self, repo: str, max_token: int, istruzione: str = ISTRUZIONE_QWEN3, dispositivo: str = "auto",
                 dtype: str = "fp16", lotto: int = 8) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self._dev = scegli(dispositivo)
        self.repo, self.max_token, self.istruzione, self.lotto = repo, max_token, istruzione, lotto
        self.troncati: int | None = 0
        self._tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
        self._modello = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=_dtype(dtype, self._dev)).eval().to(self._dev)
        self._si = self._tok.convert_tokens_to_ids("yes")
        self._no = self._tok.convert_tokens_to_ids("no")
        pre, _, suf = prompt_qwen3(istruzione, "", "")
        self._pre = self._tok.encode(pre, add_special_tokens=False)
        self._suf = self._tok.encode(suf, add_special_tokens=False)

    def punteggi(self, domanda: str, testi: list[str]) -> np.ndarray:
        spazio = self.max_token - len(self._pre) - len(self._suf)
        seq = []
        for t in testi:
            ids = self._tok.encode(prompt_qwen3(self.istruzione, domanda, t)[1], add_special_tokens=False)
            if len(ids) > spazio:
                self.troncati += 1
                ids = ids[:spazio]
            seq.append(self._pre + ids + self._suf)
        out = []
        for i in range(0, len(seq), self.lotto):
            x = self._tok.pad({"input_ids": seq[i : i + self.lotto]}, padding=True, return_tensors="pt")
            with self._torch.no_grad():
                logit = self._modello(**x.to(self._dev)).logits[:, -1, :]
                due = self._torch.stack([logit[:, self._no], logit[:, self._si]], dim=1).float()
                out.append(self._torch.nn.functional.log_softmax(due, dim=1)[:, 1].exp().cpu().numpy())
        return np.concatenate(out)


class RerankerJina:
    """jina-reranker-v3 con il suo `rerank` (codice del modello, trust_remote_code).
    La lunghezza massima la gestisce il codice del modello: i troncati non si conoscono."""

    def __init__(self, repo: str, dispositivo: str = "auto", dtype: str = "fp16", modello=None) -> None:
        self._dev = scegli(dispositivo)
        self.repo = repo
        self.troncati: int | None = None
        if modello is None:
            from transformers import AutoModel

            modello = AutoModel.from_pretrained(repo, trust_remote_code=True,
                                                torch_dtype=_dtype(dtype, self._dev)).eval().to(self._dev)
        self._modello = modello

    def punteggi(self, domanda: str, testi: list[str]) -> np.ndarray:
        import torch

        with torch.no_grad():
            risultati = self._modello.rerank(domanda, list(testi))
        return punteggi_da_rerank(risultati, len(testi))


class RerankerOpenRouter:
    """Reranker via API (endpoint /rerank di OpenRouter): una richiesta per domanda con tutti i candidati.
    Tiene il costo dichiarato da OpenRouter (`usage.cost`) e il numero di richieste. La lunghezza dei
    testi la gestisce il fornitore: `troncati` non è misurabile da qui."""

    URL = "https://openrouter.ai/api/v1/rerank"
    troncati = None

    def __init__(self, modello: str, chiave: str, sessione=None, tentativi: int = 5,
                 attendi: Callable[[float], None] = time.sleep) -> None:
        if sessione is None:
            import requests

            sessione = requests.Session()
        self._modello_api, self._chiave, self._sessione = modello, chiave, sessione
        self._tentativi, self._attendi = tentativi, attendi
        self._dev = f"api OpenRouter ({modello})"
        self.costo, self.richieste, self.fornitore = 0.0, 0, None

    def punteggi(self, domanda: str, testi: list[str]) -> np.ndarray:
        corpo = {"model": self._modello_api, "query": domanda, "documents": testi, "top_n": len(testi)}
        intestazioni = {"Authorization": f"Bearer {self._chiave}", "Content-Type": "application/json"}
        for tentativo in range(self._tentativi):
            try:
                r = self._sessione.post(self.URL, headers=intestazioni, json=corpo, timeout=120)
            except OSError:  # errori di rete (requests.ConnectionError deriva da OSError)
                r = None
            if r is not None and r.status_code == 200:
                j = r.json()
                self.costo += float(j.get("usage", {}).get("cost", 0.0))
                self.richieste += 1
                self.fornitore = j.get("provider", self.fornitore)
                return punteggi_da_rerank(j["results"], len(testi))
            if r is not None and r.status_code not in (408, 429) and r.status_code < 500:
                raise RuntimeError(f"OpenRouter rerank: HTTP {r.status_code}: {r.text[:300]}")
            self._attendi(2.0 ** tentativo)
        stato = "errore di rete" if r is None else f"HTTP {r.status_code}"
        raise RuntimeError(f"OpenRouter rerank: {stato} dopo {self._tentativi} tentativi")


def chiave_env(percorso_env: Path, voce: str = "open-router") -> str:
    """Valore della voce `voce` nel file .env (non va mai stampato)."""
    for riga in percorso_env.read_text(encoding="utf-8").splitlines():
        nome, sep, valore = riga.partition("=")
        if sep and nome.strip() == voce:
            return valore.strip().strip('"').strip("'")
    raise KeyError(f"manca la voce '{voce}' in {percorso_env.name}")


def crea(nome: str, cfg: dict, dispositivo: str = "auto"):
    """Reranker descritto dalla sezione [reranker.<nome>] di config/reranking.toml."""
    if nome not in cfg["reranker"]:
        raise KeyError(f"reranker sconosciuto: {nome} (sezioni: {', '.join(cfg['reranker'])})")
    s = cfg["reranker"][nome]
    max_token = s.get("max_token", cfg.get("max_token", 1024))
    if s["tipo"] == "seqcls":
        return RerankerSeqCls(s["repo"], max_token, s.get("formato", "coppia"), dispositivo, s.get("dtype", "fp16"),
                              s.get("trust_remote_code", False), s.get("padding_sinistra", False), cfg.get("lotto", 16))
    if s["tipo"] == "qwen3":
        return RerankerQwen3(s["repo"], max_token, s.get("istruzione", ISTRUZIONE_QWEN3), dispositivo,
                             s.get("dtype", "fp16"), s.get("lotto", 8))
    if s["tipo"] == "jina":
        return RerankerJina(s["repo"], dispositivo, s.get("dtype", "fp16"))
    if s["tipo"] == "openrouter":
        return RerankerOpenRouter(s["modello"], chiave_env(Path(__file__).resolve().parent.parent.parent / ".env"))
    raise ValueError(f"tipo di reranker sconosciuto: {s['tipo']}")
