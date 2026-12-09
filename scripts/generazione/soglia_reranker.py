"""Soglia del filtro sui chunk dati all'LLM.

Uso:
    python scripts/generazione/soglia_reranker.py

Divide i punteggi di nemotron dei primi k chunk (config/generazione.toml) in
rilevanti e non rilevanti (stessa rilevanza delle metriche di retrieval) e scrive
la distribuzione in risultati/generazione/soglia.txt. La soglia proposta è il
punteggio più basso di un chunk rilevante, arrotondato per difetto al decimo:
sotto di lì non è mai finito un chunk utile.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))


def punteggi_per_rilevanza(righe: list[dict], ril: dict[str, set[int]], k: int) -> tuple[list[float], list[float]]:
    """Punteggi dei chunk rilevanti e dei non rilevanti tra i primi `k` di ogni riga."""
    rilevanti, altri = [], []
    for r in righe:
        for c, p in zip(r["chunk"][:k], r["punteggi"][:k]):
            (rilevanti if c in ril[r["id"]] else altri).append(p)
    return rilevanti, altri


def soglia_da_rilevanti(rilevanti: list[float]) -> float:
    return math.floor(min(rilevanti) * 10) / 10


def _riassunto(nome: str, v: list[float]) -> str:
    a = np.array(v)
    return (f"{nome:<14} n={len(a):>4}  min={a.min():8.3f}  p5={np.percentile(a, 5):8.3f}  "
            f"mediana={np.median(a):8.3f}  max={a.max():8.3f}")


def main() -> None:
    from generazione.contesto import config
    from retrieval import dati
    from retrieval.rilevanza import IndiceChunk, rilevanza_domanda

    cfg = config()
    cfg_ret = dati.config()
    k = cfg["k"]
    righe = [json.loads(r) for r in (RADICE / cfg["ranking"]).read_text(encoding="utf-8").splitlines() if r.strip()]
    indice = IndiceChunk(dati.chunks(cfg_ret, cfg["chunking"]))
    soglia_ril = cfg_ret["valutazione"]["soglia_rilevanza"]
    ril = {d["id"]: rilevanza_domanda(d, indice, soglia_ril)[1] for d in dati.domande(cfg_ret)}

    rilevanti, altri = punteggi_per_rilevanza(righe, ril, k)
    soglia = soglia_da_rilevanti(rilevanti)
    tolti = sum(1 for p in altri if p < soglia)
    sotto_k = sum(1 for r in righe if sum(1 for p in r["punteggi"][:k] if p >= soglia) < k)
    vuote = sum(1 for r in righe if not any(p >= soglia for p in r["punteggi"][:k]))
    senza_ril = sum(1 for r in righe if not ril[r["id"]] & set(r["chunk"][:k]))

    righe_out = [
        f"Punteggi di nemotron dei primi {k} chunk ({cfg['ranking']}, {len(righe)} domande)",
        _riassunto("rilevanti", rilevanti),
        _riassunto("non rilevanti", altri),
        f"domande senza chunk rilevanti tra i primi {k}: {senza_ril}",
        "",
        f"soglia (min dei rilevanti, per difetto al decimo): {soglia}",
        f"chunk non rilevanti tolti dal filtro: {tolti} su {len(altri)}",
        f"domande che ricevono meno di {k} chunk: {sotto_k}; senza nessun chunk: {vuote}",
    ]
    uscita = RADICE / cfg["uscita"] / "soglia.txt"
    uscita.parent.mkdir(parents=True, exist_ok=True)
    uscita.write_text("\n".join(righe_out) + "\n", encoding="utf-8")
    print("\n".join(righe_out))


if __name__ == "__main__":
    main()
