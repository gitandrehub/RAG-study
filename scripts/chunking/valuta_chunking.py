"""Calcola le metriche di qualità sui chunk in risultati/chunking/ e scrive
metriche.json, report.md e un istogramma dei token per tecnica.

Uso:
    python scripts/chunking/valuta_chunking.py

Coerenza: giudice unico (config [giudice]). Per fixed e semantic ogni unità è
codificata da sola; per late gli embedding delle unità vengono dal pooling sulla
codifica del documento intero. Gli embedding delle unità sono messi in cache in
risultati/chunking/cache/ perché sono la parte lenta.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

from chunking.archivio import leggi_chunks  # noqa: E402
from chunking.config import carica_config  # noqa: E402
from chunking.corpus import carica_corpus  # noqa: E402
from chunking.frasi import segmenta  # noqa: E402
from chunking.metriche import (  # noqa: E402
    coerenza,
    distribuzione_token,
    duplicati,
    frasi_interrotte,
    vuoti,
)
from chunking.tipi import Chunk, Documento  # noqa: E402

TECNICHE = ["fixed", "fixed_450", "fixed_400", "fixed_300", "fixed_256", "fixed_128", "semantic_minilm", "semantic_e5", "semantic_sent2vec", "late", "late_256", "late_128", "contextual"]
COLORE = "#257de0"  # slot 1 della palette di riferimento (skill dataviz)


# late a dimensioni diverse da 500: confini del fixed della stessa dimensione,
# embedding late delle frasi (gli stessi del late a 500, non dipendono dai chunk)
LATE_SU = {"late_256": "fixed_256", "late_128": "fixed_128"}


# contextual: chunk di fixed_450 con davanti il contesto scritto dall'LLM (piano 04)
CONTEXTUAL_SU = {"contextual": "fixed_450"}


def cartella_chunk(tecnica: str) -> str:
    return {**LATE_SU, **CONTEXTUAL_SU}.get(tecnica, tecnica)


def usa_late(tecnica: str) -> bool:
    return tecnica == "late" or tecnica in LATE_SU


class Unita:
    """Unità di tutto il corpus con un indice globale, per allineare gli embedding."""

    def __init__(self, docs: list[Documento]) -> None:
        self.span: dict[str, list[tuple[int, int]]] = {}
        self.base: dict[str, int] = {}
        self.testi: list[str] = []
        for d in docs:
            self.base[d.percorso] = len(self.testi)
            self.span[d.percorso] = segmenta(d.testo)
            self.testi += [d.testo[a:b] for a, b in self.span[d.percorso]]

    def nel_chunk(self, c: Chunk) -> np.ndarray:
        """Indici globali delle unità interamente dentro il chunk."""
        span = self.span[c.doc]
        if not span:
            return np.zeros(0, dtype=int)
        inizi = np.fromiter((a for a, _ in span), int, len(span))
        fini = np.fromiter((b for _, b in span), int, len(span))
        locali = np.flatnonzero((inizi >= c.inizio) & (fini <= c.fine))
        return locali + self.base[c.doc]


def con_cache(percorso: Path, n_atteso: int, calcola) -> np.ndarray:
    if percorso.exists():
        emb = np.load(percorso)
        if len(emb) == n_atteso:
            return emb
    t0 = time.perf_counter()
    emb = calcola()
    percorso.parent.mkdir(parents=True, exist_ok=True)
    np.save(percorso, emb.astype(np.float32))
    print(f"  calcolato {percorso.name} in {time.perf_counter() - t0:.0f} s", flush=True)
    return emb


def embedding_naive(unita: Unita, nome: str) -> np.ndarray:
    from chunking.embedder import EmbedderST

    # Budget di token per lotto: l'unità più lunga ha ~3300 token e un lotto fisso
    # da 32 unità lunghe saturava la RAM (prima run interrotta, vedi piano 01).
    return EmbedderST(nome, trust_remote_code=True, budget_token=8192).encode(unita.testi)


def embedding_late_unita(docs: list[Documento], unita: Unita, cfg: dict) -> np.ndarray:
    from chunking.late import EncoderLate, pool_span

    l = cfg["late"]
    enc = EncoderLate(l["nome"], l["l_max"], l["overlap"])
    parti = []
    for i, d in enumerate(docs, 1):
        span = unita.span[d.percorso]
        if span:
            offsets, emb = enc.token_embeddings(d.testo)
            parti.append(np.stack([pool_span(offsets, emb, a, b) for a, b in span]))
        print(f"  late unità {i}/{len(docs)}", flush=True)
    return np.concatenate(parti)


def tempi(tecnica: str, n_chunk: int, uscita: Path) -> dict:
    """Tempo di chunking misurato da esegui_chunking.py (CPU, caricamento del modello
    compreso). Il late riusa i confini del fixed, quindi il suo totale include
    anche il tempo del fixed."""
    if tecnica in LATE_SU or tecnica in CONTEXTUAL_SU:  # GPU su Colab / API: non confrontabili
        return {"totale_s": None, "ms_per_chunk": None}
    durata = lambda t: json.loads((uscita / t / "info.json").read_text(encoding="utf-8"))["durata_s"]
    totale = durata(tecnica) + (durata("fixed") if tecnica == "late" else 0.0)
    return {"totale_s": totale, "ms_per_chunk": 1000 * totale / n_chunk if n_chunk else None}


def valuta(tecnica: str, docs: list[Documento], unita: Unita, emb_unita: np.ndarray, uscita: Path) -> dict:
    chunks, n_token = leggi_chunks(uscita / cartella_chunk(tecnica) / "chunks.jsonl")
    per_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        per_doc.setdefault(c.doc, []).append(c)

    interrotte = {"n_chunk": 0, "chunk_con_confine_interrotto": 0, "unita_tagliate": 0}
    for d in docs:
        for k, v in frasi_interrotte(d, per_doc.get(d.percorso, [])).items():
            interrotte[k] += v
    interrotte["pct_chunk_con_confine_interrotto"] = (
        100 * interrotte["chunk_con_confine_interrotto"] / len(chunks) if chunks else 0.0
    )

    tempo = tempi(tecnica, len(chunks), uscita)

    valori = [coerenza(emb_unita[unita.nel_chunk(c)]) for c in chunks]
    definiti = [v for v in valori if v is not None]
    return {
        "n_chunk": len(chunks),
        "coerenza": {
            "media": float(np.mean(definiti)) if definiti else None,
            "mediana": float(np.median(definiti)) if definiti else None,
            "chunk_non_valutabili": len(valori) - len(definiti),
        },
        "frasi_interrotte": interrotte,
        "duplicati": duplicati(docs, chunks),
        "vuoti": vuoti(chunks),
        "distribuzione_token": distribuzione_token(n_token),
        "tempo": tempo,
        "_n_token": n_token,
    }


def istogrammi(risultati: dict, uscita: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    massimo = max(max(r["_n_token"], default=0) for r in risultati.values())
    bins = np.linspace(0, massimo, 60)
    for tecnica, r in risultati.items():
        fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
        ax.hist(r["_n_token"], bins=bins, color=COLORE, edgecolor="white", linewidth=0.5)
        ax.set_yscale("log")
        ax.set_title(f"Token per chunk — {tecnica} (n = {r['n_chunk']})", loc="left", fontsize=10, color="#191919")
        ax.set_xlabel("token per chunk (tokenizer jina-v2)", fontsize=9, color="#666666")
        ax.set_ylabel("chunk (scala log)", fontsize=9, color="#666666")
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
        for lato in ("top", "right"):
            ax.spines[lato].set_visible(False)
        ax.tick_params(labelsize=8, colors="#666666")
        fig.tight_layout()
        fig.savefig(uscita / f"istogramma_token_{tecnica}.png")
        plt.close(fig)


def _f(x, cifre: int = 1) -> str:
    if x is None:
        return "–"
    return f"{x:.{cifre}f}" if isinstance(x, float) else str(x)


def report(risultati: dict, saltate: list[str], cfg: dict) -> str:
    t = list(risultati)
    righe = [
        ("Chunk", lambda r: _f(r["n_chunk"])),
        ("Coerenza media", lambda r: _f(r["coerenza"]["media"], 3)),
        ("Coerenza mediana", lambda r: _f(r["coerenza"]["mediana"], 3)),
        ("Chunk con < 2 unità (coerenza non definita)", lambda r: _f(r["coerenza"]["chunk_non_valutabili"])),
        ("Chunk con confine a metà unità", lambda r: _f(r["frasi_interrotte"]["chunk_con_confine_interrotto"])),
        ("% chunk con confine a metà unità", lambda r: _f(r["frasi_interrotte"]["pct_chunk_con_confine_interrotto"])),
        ("Unità tagliate", lambda r: _f(r["frasi_interrotte"]["unita_tagliate"])),
        ("Chunk identici (copie)", lambda r: _f(r["duplicati"]["chunk_identici"])),
        ("% caratteri ridondanti", lambda r: _f(r["duplicati"]["pct_caratteri_ridondanti"])),
        ("% frasi ripetute (≥ 5 parole)", lambda r: _f(r["duplicati"]["pct_frasi_ripetute"])),
        ("Tempo totale di chunking (s)", lambda r: _f(r["tempo"]["totale_s"])),
        ("Tempo medio per chunk (ms)", lambda r: _f(r["tempo"]["ms_per_chunk"])),
        ("Chunk vuoti", lambda r: _f(r["vuoti"]["vuoti"])),
        ("Chunk senza contenuto", lambda r: _f(r["vuoti"]["senza_contenuto"])),
    ]
    for k in ["min", "p5", "p25", "mediana", "p75", "p95", "max", "media", "dev_std"]:
        righe.append((f"Token: {k}", lambda r, k=k: _f(r["distribuzione_token"][k], 0)))

    out = ["# Piano 01 — confronto delle tecniche di chunking", ""]
    out.append(
        f"Corpus: {risultati[t[0]]['_n_doc']} documenti `.md`. Tokenizer: `{cfg['tokenizer']['nome']}`. "
        f"Giudice di coerenza: `{cfg['giudice']['nome']}`. Fixed {cfg['fixed']['dimensione']}/"
        f"{cfg['fixed']['overlap']}, semantic al percentile {cfg['semantic']['percentile']}, "
        f"late con l_max {cfg['late']['l_max']} e overlap {cfg['late']['overlap']} sui confini del fixed."
    )
    out += ["", "| Metrica | " + " | ".join(t) + " |", "|---|" + "---:|" * len(t)]
    for nome, f in righe:
        out.append(f"| {nome} | " + " | ".join(f(risultati[x]) for x in t) + " |")
    out += ["", "## Note per leggere i numeri", ""]
    out.append("- `late` ha gli stessi confini di `fixed` (scelta A del piano): tutte le metriche di testo "
               "coincidono per costruzione. Cambia solo la coerenza, misurata con embedding contestuali.")
    out.append("- La coerenza di `late` è gonfiata per costruzione: le unità condividono il contesto del documento, "
               "quindi i coseni salgono. Si legge come \"quanto la rappresentazione late vede le frasi come legate\", "
               "non come un chunking migliore.")
    out.append("- Per il semantic le frasi interrotte valgono 0 per costruzione (i chunk sono fatti di unità intere): "
               "è un controllo di correttezza.")
    out.append("- La coerenza considera solo le unità interamente dentro il chunk; le unità tagliate ai bordi "
               "del fixed sono escluse.")
    out.append("- Ridondanza in caratteri, non in token. Le frasi ripetute includono le descrizioni delle immagini "
               "che Datalab scrive due volte e i loghi ripetuti in ogni slide.")
    if saltate:
        out.append(f"- Tecniche non valutate (output assente): {', '.join(saltate)}.")
    out += ["", "## Istogrammi", ""]
    out += [f"![{x}](istogramma_token_{x}.png)" for x in t]
    return "\n".join(out) + "\n"


def _tabella(titolo: str, intestazioni: list[str], righe: list[list[str]]) -> list[str]:
    """Tabella in testo semplice con colonne allineate."""
    larg = [max(len(r[i]) for r in [intestazioni, *righe]) for i in range(len(intestazioni))]
    riga = lambda r: "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, larg)))
    sep = "-" * len(riga(intestazioni))
    return [titolo, sep, riga(intestazioni), sep, *[riga(r) for r in righe], sep, ""]


def evaluation_txt(risultati: dict, saltate: list[str], cfg: dict) -> str:
    t = list(risultati)
    out = [
        "VALUTAZIONE DEL CHUNKING - piano 01",
        "=" * 35,
        "",
        f"Corpus: {risultati[t[0]]['_n_doc']} documenti .md",
        f"Token contati con il tokenizer di {cfg['tokenizer']['nome']}",
        f"fixed: {cfg['fixed']['dimensione']} token, overlap {cfg['fixed']['overlap']}",
        "fixed_450 / fixed_400 / fixed_300 / fixed_256 / fixed_128: stesso chunker, overlap 10%",
        "late_256 / late_128: confini di fixed_256 / fixed_128, frasi con embedding late (come il late a 500)",
        "contextual: confini di fixed_450; token e coerenza sul testo indicizzato (contesto dell'LLM + chunk)",
        f"semantic: taglio dove la distanza tra frasi vicine supera il percentile {cfg['semantic']['percentile']} del documento",
        f"late: confini del fixed, embedding con {cfg['late']['nome']} (l_max {cfg['late']['l_max']}, overlap {cfg['late']['overlap']})",
        "",
    ]
    d = lambda r, k: _f(r["distribuzione_token"][k], 0)
    out += _tabella(
        "1. NUMERO DI CHUNK E TOKEN PER CHUNK",
        ["Metodo", "Chunk", "min", "p5", "p25", "mediana", "p75", "p95", "max", "media", "dev.std"],
        [[x, _f(risultati[x]["n_chunk"])] + [d(risultati[x], k) for k in
         ["min", "p5", "p25", "mediana", "p75", "p95", "max", "media", "dev_std"]] for x in t],
    )
    out += _tabella(
        "2. TEMPI DI CHUNKING (CPU, caricamento del modello compreso)",
        ["Metodo", "tempo totale (s)", "tempo medio per chunk (ms)"],
        [[x, _f(risultati[x]["tempo"]["totale_s"]), _f(risultati[x]["tempo"]["ms_per_chunk"])] for x in t],
    )
    out += _tabella(
        "3. SIMILARITA' DEL CHUNK (coerenza: coseno medio tra le coppie di frasi del chunk)",
        ["Metodo", "media", "mediana", "chunk con < 2 frasi (non valutabili)"],
        [[x, _f(risultati[x]["coerenza"]["media"], 3), _f(risultati[x]["coerenza"]["mediana"], 3),
          _f(risultati[x]["coerenza"]["chunk_non_valutabili"])] for x in t],
    )
    out += _tabella(
        "4. FRASI INTERROTTE (confine del chunk che cade a meta' di una frase)",
        ["Metodo", "chunk con confine interrotto", "% chunk", "frasi tagliate"],
        [[x, _f(risultati[x]["frasi_interrotte"]["chunk_con_confine_interrotto"]),
          _f(risultati[x]["frasi_interrotte"]["pct_chunk_con_confine_interrotto"]),
          _f(risultati[x]["frasi_interrotte"]["unita_tagliate"])] for x in t],
    )
    out += _tabella(
        "5. PARTI DUPLICATE",
        ["Metodo", "chunk identici (copie)", "% caratteri in piu' chunk", "% frasi ripetute (>= 5 parole)"],
        [[x, _f(risultati[x]["duplicati"]["chunk_identici"]),
          _f(risultati[x]["duplicati"]["pct_caratteri_ridondanti"]),
          _f(risultati[x]["duplicati"]["pct_frasi_ripetute"])] for x in t],
    )
    out += _tabella(
        "6. CHUNK VUOTI",
        ["Metodo", "vuoti (solo spazi)", "senza contenuto (niente lettere/numeri, tag immagine esclusi)"],
        [[x, _f(risultati[x]["vuoti"]["vuoti"]), _f(risultati[x]["vuoti"]["senza_contenuto"])] for x in t],
    )
    out += [
        "NOTE",
        "- La similarita' e' calcolata con un giudice unico e neutrale: " + cfg["giudice"]["nome"] + ".",
        "  fixed e semantic: ogni frase codificata da sola. late: frasi codificate dentro il documento intero.",
        "  La similarita' del late e' alta per costruzione (contesto condiviso): non e' confrontabile alla pari.",
        "- late ha gli stessi confini di fixed (late_256 e late_128 di fixed_256 e fixed_128): le tabelle 1, 4, 5 e 6",
        "  coincidono per costruzione. Il tempo di late_256 e late_128 non c'e': i loro embedding sono stati calcolati su GPU.",
        "- Il tempo del late comprende quello del fixed (i confini vengono da li') e la codifica dei documenti interi.",
        "- I tempi sono di una sola run, sulla stessa macchina, mentre altri processi leggeri potevano essere attivi.",
        "- Nel semantic le frasi interrotte valgono 0 per costruzione (controllo di correttezza).",
        "- La similarita' usa solo le frasi interamente dentro il chunk; per contextual anche le frasi del contesto.",
        "- contextual ha gli stessi confini di fixed_450: le tabelle 4, 5 e 6 coincidono per costruzione.",
        "- Le frasi ripetute includono le descrizioni delle immagini che Datalab scrive due volte e i loghi delle slide.",
    ]
    if saltate:
        out.append(f"- Metodi non valutati (chunk non prodotti): {', '.join(saltate)}.")
    out += [
        "- Effetto sul retrieval: risultati/retrieval/ablation.txt. Il late è confrontato con il fixed in due modi: adattato a",
        "  DPR e ColBERT (sezioni 1-3, late ≈ fixed) e come nel paper, con jina-v2 come retriever a 500 / 256 / 128 token",
        "  (sezione 4: late meglio del naive solo a 500 token).",
    ]
    return "\n".join(out) + "\n"


def valuta_contextual(tecnica: str, docs: list[Documento], unita: Unita, naive: np.ndarray,
                      uscita: Path, cfg: dict) -> dict:
    """Come `valuta` sui chunk della base, ma token e coerenza sul testo indicizzato:
    i token contano contesto + riga vuota + chunk; la coerenza mette insieme le frasi
    del chunk e quelle del contesto (embedding naive del giudice, in cache)."""
    from chunking.contestuale import leggi_contesti, testo_contestuale
    from chunking.tokenizzatore import TokenizzatoreHF

    r = valuta(tecnica, docs, unita, naive, uscita)
    chunks, _ = leggi_chunks(uscita / cartella_chunk(tecnica) / "chunks.jsonl")
    contesti = leggi_contesti(uscita / tecnica / "contesti.jsonl")
    testi_ctx = [contesti[i].contesto if i in contesti else "" for i in range(len(chunks))]

    tok = TokenizzatoreHF(cfg["tokenizer"]["nome"])
    n_token = [len(tok.offsets(testo_contestuale(t, c.testo))) for t, c in zip(testi_ctx, chunks)]
    frasi = [[t[a:b] for a, b in segmenta(t)] for t in testi_ctx]
    piatte = [f for fs in frasi for f in fs]
    emb_ctx = con_cache(uscita / "cache" / f"giudice_contesti_{tecnica}.npy", len(piatte),
                        lambda: embedding_naive(_Testi(piatte), cfg["giudice"]["nome"]))
    inizio, valori = 0, []
    for c, fs in zip(chunks, frasi):
        e = np.concatenate([naive[unita.nel_chunk(c)], emb_ctx[inizio:inizio + len(fs)]])
        inizio += len(fs)
        valori.append(coerenza(e))
    definiti = [x for x in valori if x is not None]
    r["coerenza"] = {"media": float(np.mean(definiti)), "mediana": float(np.median(definiti)),
                     "chunk_non_valutabili": len(valori) - len(definiti)}
    r["distribuzione_token"] = distribuzione_token(n_token)
    r["_n_token"] = n_token
    r["chunk_senza_contesto"] = sum(1 for t in testi_ctx if not t)
    return r


class _Testi:
    """Solo `testi`, quello che serve a embedding_naive."""

    def __init__(self, testi: list[str]) -> None:
        self.testi = testi


def main() -> None:
    cfg = carica_config(RADICE / "config" / "chunking.toml")
    docs = carica_corpus(RADICE / cfg["corpus"]["radice"], cfg["corpus"]["pattern"])
    uscita = RADICE / cfg["uscita"]["cartella"]
    presenti = [t for t in TECNICHE if (uscita / cartella_chunk(t) / "chunks.jsonl").exists()]
    saltate = [t for t in TECNICHE if t not in presenti]

    unita = Unita(docs)
    print(f"{len(unita.testi)} unità nel corpus", flush=True)
    naive = con_cache(uscita / "cache" / "giudice_naive.npy", len(unita.testi),
                      lambda: embedding_naive(unita, cfg["giudice"]["nome"]))
    late = None
    if "late" in presenti:
        late = con_cache(uscita / "cache" / "giudice_late.npy", len(unita.testi),
                         lambda: embedding_late_unita(docs, unita, cfg))

    risultati = {}
    for t in presenti:
        print(f"VALUTO {t}", flush=True)
        if t in CONTEXTUAL_SU:
            risultati[t] = valuta_contextual(t, docs, unita, naive, uscita, cfg)
        else:
            risultati[t] = valuta(t, docs, unita, late if usa_late(t) else naive, uscita)
        risultati[t]["_n_doc"] = len(docs)

    istogrammi(risultati, uscita)
    (uscita / "report.md").write_text(report(risultati, saltate, cfg), encoding="utf-8")
    (uscita / "evaluation.txt").write_text(evaluation_txt(risultati, saltate, cfg), encoding="utf-8")
    pulito = {t: {k: v for k, v in r.items() if not k.startswith("_")} for t, r in risultati.items()}
    (uscita / "metriche.json").write_text(json.dumps(pulito, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"scritti evaluation.txt, report.md, metriche.json e {len(risultati)} istogrammi in {uscita}")


if __name__ == "__main__":
    main()
