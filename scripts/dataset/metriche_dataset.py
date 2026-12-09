"""Metriche del dataset di domande: domande per tipo, evidenze per
domanda e token per evidenza (tokenizer del config di chunking).

Uso:
    python scripts/dataset/metriche_dataset.py

Scrive data/dataset/metriche_db.txt.
"""

import json
import statistics
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

from chunking.config import carica_config  # noqa: E402
from chunking.tokenizzatore import TokenizzatoreHF  # noqa: E402

TIPI = ("specifica", "sparsa", "generale_lunga", "generale_breve")


def _riga(nome: str, domande: list[dict], tok: TokenizzatoreHF) -> list[str]:
    ev_per_domanda = [sum(len(g) for g in d["gruppi"]) for d in domande]
    doc_per_domanda = [len({e["doc"] for g in d["gruppi"] for e in g}) for d in domande]
    token = [len(tok.offsets(e["testo"])) for d in domande for g in d["gruppi"] for e in g]
    return [
        nome,
        str(len(domande)),
        str(sum(ev_per_domanda)),
        f"{min(ev_per_domanda)} / {statistics.mean(ev_per_domanda):.1f} / {max(ev_per_domanda)}",
        f"{min(doc_per_domanda)} / {max(doc_per_domanda)}",
        f"{min(token)} / {statistics.mean(token):.1f} / {statistics.median(token):g} / {max(token)}",
    ]


def _tabella(intestazione: list[str], righe: list[list[str]]) -> str:
    larghezze = [max(len(r[i]) for r in [intestazione] + righe) for i in range(len(intestazione))]
    fmt = lambda r: " | ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, larghezze)))  # noqa: E731
    sep = "-+-".join("-" * w for w in larghezze)
    return "\n".join([fmt(intestazione), sep] + [fmt(r) for r in righe[:-1]] + [sep, fmt(righe[-1])])


def main() -> None:
    righe_file = (RADICE / "data" / "dataset" / "domande.jsonl").read_text(encoding="utf-8").splitlines()
    domande = [json.loads(r) for r in righe_file if r.strip()]
    nome_tok = carica_config(RADICE / "config" / "chunking.toml")["tokenizer"]["nome"]
    tok = TokenizzatoreHF(nome_tok)

    intestazione = ["Tipo", "Domande", "Evidenze", "Evidenze per domanda (min / media / max)",
                    "Documenti per domanda (min / max)", "Token per evidenza (min / media / mediana / max)"]
    righe = [_riga(t, [d for d in domande if d["tipo"] == t], tok) for t in TIPI]
    righe.append(_riga("totale", domande, tok))
    documenti = {e["doc"] for d in domande for g in d["gruppi"] for e in g}

    testo = "\n".join([
        "METRICHE DEL DATASET DI DOMANDE (data/dataset/domande.jsonl)",
        f"Token contati con il tokenizer {nome_tok}, senza token speciali.",
        "",
        _tabella(intestazione, righe),
        "",
        f"Documenti del corpus con almeno un'evidenza: {len(documenti)}",
        "",
    ])
    (RADICE / "data" / "dataset" / "metriche_db.txt").write_text(testo, encoding="utf-8")
    print(testo)


if __name__ == "__main__":
    main()
