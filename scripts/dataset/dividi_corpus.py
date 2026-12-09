"""Divide il corpus in parti per i sotto-agenti che scrivono le domande e scrive
data/dataset/lavoro/parti.json (documenti, token e domande specifiche per parte).

Uso:
    python scripts/dataset/dividi_corpus.py
"""

import json
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

from chunking.config import carica_config  # noqa: E402
from chunking.corpus import carica_corpus  # noqa: E402
from chunking.tokenizzatore import TokenizzatoreHF  # noqa: E402
from dataset.parti import dividi_in_parti, quote_domande  # noqa: E402

MAX_TOKEN = 100_000
N_SPECIFICHE = 40


def main() -> None:
    cfg = carica_config(RADICE / "config" / "chunking.toml")
    docs = carica_corpus(RADICE / cfg["corpus"]["radice"], cfg["corpus"]["pattern"])
    tok = TokenizzatoreHF(cfg["tokenizer"]["nome"])
    token = {d.percorso: len(tok.offsets(d.testo)) for d in docs}
    parti = dividi_in_parti([(d.percorso, token[d.percorso]) for d in docs], MAX_TOKEN)
    token_parti = [sum(token[d] for d in p) for p in parti]
    quote = quote_domande(token_parti, N_SPECIFICHE)
    uscita = [
        {"indice": i, "documenti": p, "token": t, "n_domande": q}
        for i, (p, t, q) in enumerate(zip(parti, token_parti, quote), 1)
    ]
    percorso = RADICE / "data" / "dataset" / "lavoro" / "parti.json"
    percorso.parent.mkdir(parents=True, exist_ok=True)
    percorso.write_text(json.dumps(uscita, indent=2, ensure_ascii=False), encoding="utf-8")
    for p in uscita:
        print(f"parte {p['indice']:2}: {len(p['documenti']):2} doc, {p['token']:6} token, {p['n_domande']} domande")
    print(f"totale: {sum(len(p['documenti']) for p in uscita)} documenti, {sum(quote)} domande")


if __name__ == "__main__":
    main()
