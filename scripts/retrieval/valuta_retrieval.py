"""Valutazione dei ranking e ablation study.

Uso:
    python scripts/retrieval/valuta_retrieval.py                               # tutti i chunking
    python scripts/retrieval/valuta_retrieval.py --chunking fixed_450 contextual

Legge risultati/retrieval/<chunking>__<retriever>/{ranking.jsonl,info.json} e
scrive risultati/retrieval/ablation.txt e metriche.json. Con una parte dei
chunking scrive ablation__<chunking>...txt e metriche__<chunking>...json, così
l'ablation completa non viene sovrascritta.
"""

import argparse
import json
import sys
import tomllib
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

from retrieval import dati  # noqa: E402
from retrieval.rilevanza import IndiceChunk  # noqa: E402
from retrieval.valutazione import METRICHE, TIPI, aggrega, valuta_domande  # noqa: E402

RETRIEVER = ("bm25", "dpr", "colbert", "ibrido")  # ibrido: piano 05, fusione RRF
NOMI = {"hit": "hit@5", "failed": "failed@5", "ndcg": "nDCG@5", "mrr": "MRR@5"}
ETICHETTE_CHUNKING = {"late": "late (paper)"}  # piano 04: il late del paper si distingue dal contextual


def etichetta(nome: str) -> str:
    """"fixed__bm25" -> "fixed × bm25", con i nomi leggibili dei chunking."""
    chunking, retriever = nome.split("__")
    return f"{ETICHETTE_CHUNKING.get(chunking, chunking)} × {retriever}"


def _tabella(intestazione: list[str], righe: list[list[str]], sinistra: int = 1) -> str:
    larghezze = [max(len(r[i]) for r in [intestazione] + righe) for i in range(len(intestazione))]

    def fmt(r: list[str]) -> str:
        return " | ".join(c.ljust(w) if i < sinistra else c.rjust(w) for i, (c, w) in enumerate(zip(r, larghezze)))

    return "\n".join([fmt(intestazione), "-+-".join("-" * w for w in larghezze)] + [fmt(r) for r in righe])


def _md(coppia: tuple[float, float]) -> str:
    return f"{coppia[0]:.3f} ± {coppia[1]:.3f}"


def note_fixed(cfg: dict, chunking: dict) -> list[str]:
    """Dimensione e overlap dei chunking a finestre fisse, da config/chunking.toml."""
    fissi = [t for t in cfg["chunking"]["tecniche"] if t in chunking and "dimensione" in chunking[t]]
    if not fissi:
        return []
    voci = ", ".join(f"{t} {chunking[t]['dimensione']} token (overlap {chunking[t]['overlap']})" for t in fissi)
    return [f"- Finestre fisse (stesso chunker, token del tokenizer jina): {voci}."]


def note_contextual(cfg: dict) -> list[str]:
    """Note sul contextual retrieval (piano 04) e sulle sue varianti (es. contextual_400), con costo
    e parametri se c'è info.json dei contesti."""
    note = []
    c = cfg["contextual"]
    for tecnica in cfg["chunking"]["tecniche"]:
        sez = dati.contestuale(cfg, tecnica)
        if not sez:
            continue
        note.append(f"- {tecnica}: chunk di {sez['base']}, ciascuno preceduto da un contesto generato da {c['modello']}"
                    f" (fornitore {c['fornitore']}, senza ragionamento) con il prompt dell'articolo di Anthropic sul"
                    " contextual retrieval; testo indicizzato = contesto + riga vuota + chunk, per BM25, DPR e ColBERT."
                    f" La rilevanza usa gli offset del chunk, quindi è quella di {sez['base']}.")
        info = (RADICE / sez["contesti"]).parent / "info.json"
        if info.exists():
            i = json.loads(info.read_text(encoding="utf-8"))
            e, tk = i["ultima_esecuzione"], i.get("token_contesti_bert") or {}
            note.append(f"- Contesti di {tecnica}: {e['con_contesto']}/{e['chunk_totali']} chunk con contesto, {e['errori']}"
                        f" errori, costo totale ${e['costo_totale']:.2f}, {e['quota_token_da_cache']:.0%} dei token di"
                        f" prompt dalla cache. Token BERT dei contesti: mediana {tk.get('mediana')}, p90 {tk.get('p90')},"
                        f" max {tk.get('max')}.")
    return note


def nome_uscita(cfg: dict, tecniche: list[str], retriever: list[str] | None = None) -> str:
    """"ablation" con tutti i chunking e retriever; con una parte, i nomi scelti
    dopo "ablation__" (prima i chunking, poi i retriever)."""
    parti_t = [] if list(tecniche) == list(cfg["chunking"]["tecniche"]) else list(tecniche)
    parti_r = [] if retriever is None or list(retriever) == list(RETRIEVER) else list(retriever)
    return "__".join(["ablation", *parti_t, *parti_r])


def celle_info(info: dict) -> list[str]:
    """Colonne troncati, indicizzazione e ms/query; "—" per l'ibrido, che non ha tempi propri."""
    if info.get("retriever") == "ibrido":
        return ["—", "—", "—"]
    return [f"{info['quota_troncati']:.1%}", f"{info['tempo_indicizzazione_s']}", f"{info['tempo_medio_query_ms']}"]


def riga_dettaglio(info: dict) -> str:
    if info.get("retriever") == "ibrido":
        return (f"Chunk: {info['n_chunk']}. Ibrido: fusione RRF (k = {info['k_rrf']}) dei ranking "
                f"{' e '.join(info['fonti'])}.")
    return (f"Chunk: {info['n_chunk']}, troncati: {info['chunk_troncati']} ({info['quota_troncati']:.1%}), "
            f"caricamento modello {info['tempo_caricamento_s']} s, indicizzazione {info['tempo_indicizzazione_s']} s, "
            f"{info['tempo_medio_query_ms']} ms/query, picco di memoria {info['picco_memoria_mb']} MB.")


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunking", nargs="+", metavar="CHUNKING", help="solo questi chunking (default: tutti)")
    ap.add_argument("--retriever", nargs="+", choices=RETRIEVER, help="solo questi retriever (default: tutti)")
    args = ap.parse_args(argv)
    cfg = dati.config()
    tecniche = args.chunking or cfg["chunking"]["tecniche"]
    retrievers = args.retriever or list(RETRIEVER)
    uscita = nome_uscita(cfg, tecniche, retrievers)
    k = cfg["valutazione"]["k"]
    soglia = cfg["valutazione"]["soglia_rilevanza"]
    domande = dati.domande(cfg)
    base = RADICE / cfg["uscita"]["cartella"]

    risultati = {}
    for tecnica in tecniche:
        indice = IndiceChunk(dati.chunks(cfg, tecnica))
        for retriever in retrievers:
            cartella = base / f"{tecnica}__{retriever}"
            if not (cartella / "ranking.jsonl").exists():
                print(f"manca {cartella.name}, salto")
                continue
            ranking = {}
            for riga in (cartella / "ranking.jsonl").read_text(encoding="utf-8").splitlines():
                r = json.loads(riga)
                ranking[r["id"]] = r["chunk"]
            righe = valuta_domande(domande, ranking, indice, k, soglia)
            info = json.loads((cartella / "info.json").read_text(encoding="utf-8"))
            risultati[cartella.name] = {"info": info, "domande": righe, "aggregati": aggrega(righe)}

    out = [
        "ABLATION STUDY — RETRIEVAL (piani 03, 04 e 05)",
        "",
        f"Domande: {len(domande)} ({', '.join(f'{t} {sum(d['tipo'] == t for d in domande)}' for t in TIPI)}). k = {k}.",
        f"Chunk rilevante: contiene almeno il {soglia:.0%} dei caratteri di un'evidenza, oppure almeno il {soglia:.0%} del chunk è evidenza.",
        "hit@5 = quota delle evidenze della domanda con almeno un chunk rilevante nei primi 5; failed@5 = 1 - hit@5.",
        "nDCG@5 e MRR@5 con rilevanza binaria dei chunk (rilevante per almeno un'evidenza della domanda).",
        "Valori: media ± deviazione standard di popolazione sulle domande.",
        "",
        "=" * 100,
        "1. RIEPILOGO PER COMBINAZIONE (tutte le domande)",
        "=" * 100,
        "",
    ]
    intest = ["chunking × retriever"] + [NOMI[m] for m in METRICHE] + ["troncati", "indicizz. (s)", "ms/query"]
    righe_tab = []
    for nome, r in risultati.items():
        a, info = r["aggregati"]["totale"], r["info"]
        nota = " (= fixed)" if info.get("copia_di") else ""
        righe_tab.append([etichetta(nome) + nota] + [_md(a[m]) for m in METRICHE]
                         + celle_info(info))
    out += [_tabella(intest, righe_tab), ""]

    out += ["=" * 100, "2. RIEPILOGO PER CATEGORIA (media ± deviazione standard)", "=" * 100, ""]
    for m in METRICHE:
        out.append(f"--- {NOMI[m]} ---")
        intest = ["chunking × retriever"] + [f"{t} (n={sum(d['tipo'] == t for d in domande)})" for t in TIPI]
        righe_tab = [[etichetta(nome)] + [_md(r["aggregati"]["per_tipo"][t][m]) for t in TIPI]
                     for nome, r in risultati.items()]
        out += [_tabella(intest, righe_tab), ""]

    out += ["=" * 100, "3. DETTAGLIO PER COMBINAZIONE", "=" * 100, ""]
    for nome, r in risultati.items():
        info = r["info"]
        out += ["#" * 100, f"# {etichetta(nome)}", "#" * 100]
        if info.get("copia_di"):
            out.append(f"Copia di {info['copia_di']}: {info['nota']}.")
        out.append(riga_dettaglio(info))
        out.append("")
        intest = ["id", "tipo", "evidenze", "chunk ril."] + [NOMI[m] for m in METRICHE]
        righe_tab = [[d["id"], d["tipo"], str(d["n_evidenze"]), str(d["n_rilevanti"])] + [f"{d[m]:.3f}" for m in METRICHE]
                     for d in r["domande"]]
        out += [_tabella(intest, righe_tab, sinistra=2), ""]
        agg = r["aggregati"]
        intest = ["insieme", "n"] + [f"{NOMI[m]} media" for m in METRICHE] + [f"{NOMI[m]} dev. std" for m in METRICHE]
        righe_tab = [["totale", str(agg["totale"]["n"])] + [f"{agg['totale'][m][0]:.3f}" for m in METRICHE]
                     + [f"{agg['totale'][m][1]:.3f}" for m in METRICHE]]
        for t in TIPI:
            s = agg["per_tipo"][t]
            righe_tab.append([t, str(s["n"])] + [f"{s[m][0]:.3f}" for m in METRICHE] + [f"{s[m][1]:.3f}" for m in METRICHE])
        out += [_tabella(intest, righe_tab), ""]

    out += [
        "=" * 100, "NOTE", "=" * 100,
        "- Domande non trovabili (nessun chunk rilevante): 0 in tutti i chunking (risultati/retrieval/rilevanza.txt).",
        "- late (paper) = late chunking (Günther et al. 2024, arXiv 2409.04701). BM25 × late (paper) è identico a BM25 × fixed:"
        " late cambia solo gli embedding, non il testo dei chunk.",
        *note_fixed(cfg, tomllib.loads((RADICE / "config" / "chunking.toml").read_text(encoding="utf-8"))),
        *note_contextual(cfg),
        *([f"- Ibrido (piano 05): fusione RRF (Cormack et al. 2009, k = {cfg['ibrido']['k_rrf']}) dei ranking di BM25 e ColBERT sullo stesso"
           " chunking: punteggio = somma di 1/(k + posizione) sulle liste in cui il chunk compare. I ranking di partenza"
           " hanno i primi 100 chunk, quindi un chunk oltre il 100° di una lista non prende nulla da quella."
           " Troncati e tempi non sono indicati: l'ibrido eredita i troncati di ColBERT e costa la somma dei due retriever."]
          if any(n.endswith("__ibrido") for n in risultati) else []),
        "- DPR × late: il documento passa nel context encoder a finestre da 512 token (overlap 128) e il vettore di un chunk"
        " è la media normalizzata dei suoi token. DPR è addestrato sul [CLS], non sulla media dei token: è un adattamento.",
        "- ColBERT × late: i vettori dei token vengono dalla lettura a finestre del documento (512 token, overlap 128);"
        " ogni chunk tiene i propri token, senza [CLS], [D] e [SEP].",
        "- ColBERT: libreria ufficiale colbert-ai, punteggio esatto con colbert_score su tutti i chunk, senza indice PLAID"
        " (l'estensione C++ della libreria usa pthread e non si compila su Windows).",
        "- Troncati: chunk oltre il contesto di DPR (512 token) o di ColBERT (doc_maxlen 512), contati con i loro tokenizer."
        " Il late non tronca.",
        "",
    ]
    testo = "\n".join(out)
    (base / f"{uscita}.txt").write_text(testo, encoding="utf-8")
    (base / f"{uscita.replace('ablation', 'metriche', 1)}.json").write_text(json.dumps(risultati, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(out[: out.index("3. DETTAGLIO PER COMBINAZIONE") - 1]))


if __name__ == "__main__":
    main(sys.argv[1:])
