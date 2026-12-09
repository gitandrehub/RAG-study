"""Valutazione del reranking.

Uso:
    python scripts/reranking/valuta_reranking.py

Legge il ranking di partenza (risultati/retrieval/<partenza>/, config/reranking.toml)
e i ranking riordinati in risultati/reranking/<modello>/; per ogni k di config calcola
hit, nDCG e MRR dell'ibrido senza reranker, di ogni reranker e del tetto (riordino
perfetto dei candidati: i rilevanti tra i primi `candidati` messi in cima).
Le [varianti] di config sono reranker eseguiti su meno candidati (es. nemotron sui primi 5);
la sezione [generazione] confronta le risposte di uno stesso modello con i diversi ranking.
Scrive risultati/reranking/ablation_reranking.txt.
"""

import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

from retrieval.valuta_retrieval import NOMI, _md, _tabella  # noqa: E402

RIFERIMENTO = "ibrido somma (senza reranker)"
TETTO = "tetto (riordino perfetto)"
METRICHE_R = ("hit", "ndcg", "mrr")
N_BOOT = 10_000


def tetto(ranking: dict[str, list[int]], ril: dict[str, set[int]], n: int) -> dict[str, list[int]]:
    """Riordino perfetto: tra i primi `n` i chunk rilevanti vanno in cima (nell'ordine che avevano),
    il resto non cambia."""
    out = {}
    for q, ch in ranking.items():
        cand = ch[:n]
        out[q] = [c for c in cand if c in ril[q]] + [c for c in cand if c not in ril[q]] + ch[n:]
    return out


def ranking_da_valutare(partenza: dict[str, list[int]], modelli: dict[str, dict[str, list[int]]],
                        ril: dict[str, set[int]], n: int) -> dict[str, dict[str, list[int]]]:
    """Riferimento (la partenza com'è), poi i reranker, poi il tetto."""
    return {RIFERIMENTO: partenza, **modelli, TETTO: tetto(partenza, ril, n)}


def metriche_per_k(valuta: Callable[[dict, int], list[dict]], ranking: dict, ks: list[int]) -> dict[int, list[dict]]:
    return {k: valuta(ranking, k) for k in ks}


def confronto(a: list[dict], b: list[dict], m: str, tipo: str | None = None) -> tuple:
    """Differenza media A − B sulla metrica m (stesse domande), IC 95% bootstrap e domande meglio / peggio / pari."""
    bb = {r["id"]: r for r in b}
    d = np.array([r[m] - bb[r["id"]][m] for r in a if tipo is None or r["tipo"] == tipo])
    boot = np.random.default_rng(0).choice(d, (N_BOOT, len(d))).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())


def controlla_riordino(partenza: dict[str, list[int]], r: dict[str, list[int]], n: int, nome: str) -> None:
    """Il ranking `r` deve avere gli stessi primi `n` candidati della partenza, solo in ordine diverso, e il resto invariato."""
    for q in partenza:
        if sorted(r[q][:n]) != sorted(partenza[q][:n]) or r[q][n:] != partenza[q][n:]:
            raise ValueError(f"{nome}, {q}: il ranking non è un riordino dei primi {n} candidati della partenza")


def coseni_appaiati(a: list[dict], b: list[dict], tipi: dict[str, str]) -> tuple[list[dict], list[dict]]:
    """Coseni per domanda di due giri di generazione, solo dove nessuno dei due si è astenuto (coseno None),
    nel formato di `confronto` (metrica "coseno")."""
    bb = {r["id"]: r["coseno"] for r in b}
    ids = [r["id"] for r in a if r["coseno"] is not None and bb.get(r["id"]) is not None]
    aa = {r["id"]: r["coseno"] for r in a}
    return ([{"id": q, "tipo": tipi[q], "coseno": aa[q]} for q in ids],
            [{"id": q, "tipo": tipi[q], "coseno": bb[q]} for q in ids])


def _leggi(f: Path) -> dict[str, list[int]]:
    return {x["id"]: x["chunk"] for x in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if x}


def main() -> None:
    from chunking.config import carica_config
    from retrieval import dati
    from retrieval.rilevanza import IndiceChunk, rilevanza_domanda
    from retrieval.valutazione import TIPI, aggrega, valuta_domande

    cfg = carica_config(RADICE / "config" / "reranking.toml")
    cfg_r = dati.config()
    soglia = cfg_r["valutazione"]["soglia_rilevanza"]
    domande = dati.domande(cfg_r)
    indice = IndiceChunk(dati.chunks(cfg_r, cfg["chunking"]))
    ril = {d["id"]: rilevanza_domanda(d, indice, soglia)[1] for d in domande}
    n, ks = cfg["candidati"], cfg["k"]
    partenza = _leggi(RADICE / cfg_r["uscita"]["cartella"] / cfg["partenza"] / "ranking.jsonl")
    uscita = RADICE / cfg["uscita"]

    varianti = cfg.get("varianti", {})
    candidati = {nome: n for nome in cfg["modelli"]} | varianti   # candidati riordinati da ogni ranking
    modelli, info, mancanti = {}, {}, []
    for nome in candidati:
        f = uscita / nome / "ranking.jsonl"
        if not f.exists():
            mancanti.append(nome)
            continue
        r = _leggi(f)
        controlla_riordino(partenza, r, candidati[nome], nome)
        modelli[nome] = r
        info[nome] = json.loads((uscita / nome / "info.json").read_text(encoding="utf-8"))
    tutti = ranking_da_valutare(partenza, modelli, ril, n)
    met = {nome: metriche_per_k(lambda rk, k: valuta_domande(domande, rk, indice, k, soglia), rk, ks)
           for nome, rk in tutti.items()}
    agg = {nome: {k: aggrega(met[nome][k]) for k in ks} for nome in tutti}
    tipi = [t for t in TIPI if any(d["tipo"] == t for d in domande)]
    n_tipo = {t: sum(d["tipo"] == t for d in domande) for t in tipi}

    out = ["ABLATION STUDY — RERANKING (piano 06)", "",
           f"Domande: {len(domande)} ({', '.join(f'{t} {n_tipo[t]}' for t in tipi)}). Chunking: {cfg['chunking']}.",
           f"Partenza: risultati/retrieval/{cfg['partenza']}; ogni reranker riordina i primi {n} candidati per domanda,"
           " dal successivo resta l'ordine dell'ibrido.",
           *[f"Variante {v}: riordina solo i primi {c} candidati (stessi chunk dell'ibrido nei primi {c}, cambia solo"
             " l'ordine)." for v, c in varianti.items()],
           "Metriche come in risultati/retrieval/ablation.txt, calcolate sui primi k chunk dopo il riordino.",
           "Valori: media ± deviazione standard di popolazione sulle domande.", ""]
    if mancanti:
        out += [f"Modelli senza risultati (non eseguiti o falliti): {', '.join(mancanti)}.", ""]

    out += ["=" * 100, "1. RIEPILOGO (tutte le domande)", "=" * 100, ""]
    for k in ks:
        out.append(f"--- k = {k} ---")
        righe = []
        for nome in tutti:
            i = info.get(nome, {})
            celle = [str(i.get("ms_per_domanda", "—")), "—" if i.get("troncati") is None else str(i["troncati"])] \
                if nome in info else ["—", "—"]
            righe.append([nome] + [_md(agg[nome][k]["totale"][m]) for m in METRICHE_R] + celle)
        intest = ["ranking"] + [NOMI[m].replace("@5", f"@{k}") for m in METRICHE_R] + ["ms/domanda", "troncati"]
        out += [_tabella(intest, righe), ""]

    out += ["=" * 100, "2. RIEPILOGO PER CATEGORIA (media ± deviazione standard)", "=" * 100, ""]
    for k in ks:
        for m in METRICHE_R:
            out.append(f"--- {NOMI[m].replace('@5', f'@{k}')} ---")
            intest = ["ranking"] + [f"{t} (n={n_tipo[t]})" for t in tipi]
            out += [_tabella(intest, [[nome] + [_md(agg[nome][k]["per_tipo"][t][m]) for t in tipi] for nome in tutti]), ""]

    out += ["=" * 100, "3. CONFRONTI APPAIATI CON L'IBRIDO SENZA RERANKER (differenza reranker − ibrido, IC 95% bootstrap)",
            "=" * 100, "", f"* = l'intervallo non contiene lo 0. Bootstrap percentile, {N_BOOT} ricampionamenti delle"
            " domande, seme 0.", "meglio / peggio / pari = domande in cui il reranker è sopra, sotto o uguale all'ibrido.", ""]
    for t in (None, *tipi):
        out.append(f"--- {'tutte le domande' if t is None else t} (n={len(domande) if t is None else n_tipo[t]}) ---")
        righe = []
        for nome in [x for x in tutti if x != RIFERIMENTO]:
            for k in ks:
                for m in METRICHE_R:
                    dm, lo, hi, p, mn, pa = confronto(met[nome][k], met[RIFERIMENTO][k], m, t)
                    sig = "*" if lo > 0 or hi < 0 else ""
                    righe.append([nome, str(k), NOMI[m].replace("@5", f"@{k}"), f"{dm:+.3f}{sig}",
                                  f"[{lo:+.3f}; {hi:+.3f}]", str(p), str(mn), str(pa)])
        out += [_tabella(["reranker", "k", "metrica", "differenza", "IC 95%", "meglio", "peggio", "pari"], righe,
                         sinistra=3), ""]

    out += ["=" * 100, "4. DETTAGLIO PER DOMANDA (k = 5)", "=" * 100, ""]
    k5 = 5 if 5 in ks else ks[0]
    for nome in tutti:
        out += ["#" * 100, f"# {nome}", "#" * 100]
        if nome in info:
            i = info[nome]
            out.append(f"{i.get('repo')} ({i.get('tipo')}), {i.get('dispositivo')}, {i.get('dtype')}, max_token"
                       f" {i.get('max_token')}; caricamento {i.get('tempo_caricamento_s')} s, {i.get('ms_per_domanda')}"
                       f" ms per domanda ({candidati[nome]} coppie), picco GPU {i.get('picco_gpu_mb')} MB, troncati {i.get('troncati')}.")
        out.append("")
        tab = [[r["id"], r["tipo"], str(r["n_evidenze"]), str(r["n_rilevanti"])] + [f"{r[m]:.3f}" for m in METRICHE_R]
               for r in met[nome][k5]]
        out += [_tabella(["id", "tipo", "evidenze", "chunk ril."] + [NOMI[m].replace("@5", f"@{k5}") for m in METRICHE_R],
                         tab, sinistra=2), ""]

    gen = cfg.get("generazione")
    if gen:
        out += sezione_generazione(gen, met, domande)

    out += ["=" * 100, "NOTE", "=" * 100,
            f"- Riferimento: {cfg['partenza']} (piano 05, task 6: somma degli z-score di BM25 e ColBERT per domanda).",
            f"- Tetto: i chunk rilevanti tra i primi {n} candidati messi in cima; è il massimo che un reranker può"
            " ottenere senza cambiare i candidati.",
            "- Testo dato ai reranker: quello indicizzato del chunking (per il contextual: contesto + riga vuota + chunk).",
            "- ms-marco-MiniLM-L12-v2 ha 512 posizioni: le coppie più lunghe perdono la coda del chunk (colonna troncati)."
            " Gli altri modelli leggono fino a max_token token per coppia; jina-reranker-v3 gestisce la lunghezza nel"
            " suo codice (troncati non misurabili, \"—\").",
            "- Qwen3-Reranker-4B: istruzione predefinita della pagina del modello, non scelta sulle domande di"
            " valutazione; punteggio = P(\"yes\") contro \"no\" sull'ultimo token.",
            "- jina-reranker-v3: licenza CC BY-NC 4.0 (solo uso non commerciale); legge i candidati insieme (listwise).",
            "- llama-nemotron-rerank-1b-v2: licenza OpenMDW-1.1 e Llama 3.2 Community License.",
            "- Su GPU T4 i modelli girano in fp16 (la T4 non ha il bf16), ms-marco in fp32.",
            "- amazon_rerank_v1: via API (OpenRouter, fornitore Amazon Bedrock), una richiesta per domanda, 0,001 $ a"
            " richiesta; contesto di 512 token dichiarato da OpenRouter, il troncamento lo fa il fornitore (\"—\")."
            " I ms per domanda includono la rete e non sono confrontabili con i tempi su GPU.",
            *[f"- {v}: stesso modello e impostazioni di nemotron_rerank_1b, ma riordina solo i primi {c} candidati"
              f" dell'ibrido (piano 10). hit@{c} è per costruzione uguale all'ibrido; cambiano solo nDCG e MRR."
              for v, c in varianti.items()], ""]
    uscita.mkdir(parents=True, exist_ok=True)
    (uscita / "ablation_reranking.txt").write_text("\n".join(out), encoding="utf-8")
    for k in ks:
        print(f"k = {k}:", {nome: [round(agg[nome][k]["totale"][m][0], 3) for m in METRICHE_R] for nome in tutti})


def sezione_generazione(gen: dict, met: dict, domande: list[dict]) -> list[str]:
    """Sezione 5: lo stesso modello con i diversi ranking (similarità coseno con le risposte di riferimento)."""
    modello, giri = gen["modello"], gen["giri"]
    tipi = {d["id"]: d["tipo"] for d in domande}
    categorie = [t for t in dict.fromkeys(tipi.values())]
    sim, chunk_medi, meno_di_5 = {}, {}, {}
    for etichetta, cartella in giri:
        c = RADICE / cartella
        sim[etichetta] = json.loads((c / "similarita.json").read_text(encoding="utf-8"))["modelli"][modello]
        risposte = [json.loads(x) for x in (c / modello / "risposte.jsonl").read_text(encoding="utf-8").splitlines() if x]
        chunk_medi[etichetta] = sum(len(r["chunk_dati"]) for r in risposte) / len(risposte)
        meno_di_5[etichetta] = sum(len(r["chunk_dati"]) < 5 for r in risposte)
    k5 = 5
    out = ["=" * 100, f"5. EFFETTO SULLA GENERAZIONE ({modello}, piano 10)", "=" * 100, "",
           "Stesso modello e prompt (90 token, k = 5, temperature 0); cambia solo il ranking da cui si prendono i chunk.",
           "Cella: similarità coseno con astensione = 0 (similarità sulle sole risposte date, astenuti).", ""]
    righe = []
    for etichetta, cartella in giri:
        a = sim[etichetta]["aggregati"]
        hit = f"{np.mean([r['hit'] for r in met[etichetta][k5]]):.3f}" if etichetta in met else "—"
        cella = lambda x: f"{x['score']:.3f} ({x['score_risposte']:.3f}, ast {x['astenuti']})"  # noqa: E731
        righe.append([etichetta, cartella, hit, f"{chunk_medi[etichetta]:.2f}"]
                     + [cella(a[t]) for t in categorie] + [cella(a["totale"])])
    out += [_tabella(["ranking", "cartella", "hit@5", "chunk dati"] + categorie + ["totale"], righe, sinistra=2), ""]

    rif = giri[0][0]
    out += [f"Differenza appaiata del coseno con {rif} (solo domande a cui rispondono entrambi; IC 95% bootstrap):"]
    righe = []
    for etichetta, _ in giri[1:]:
        a, b = coseni_appaiati(sim[etichetta]["per_domanda"], sim[rif]["per_domanda"], tipi)
        dm, lo, hi, p, mn, pa = confronto(a, b, "coseno")
        sig = "*" if lo > 0 or hi < 0 else ""
        righe.append([etichetta, str(len(a)), f"{dm:+.3f}{sig}", f"[{lo:+.3f}; {hi:+.3f}]", str(p), str(mn), str(pa)])
    out += [_tabella(["ranking", "n", "differenza", "IC 95%", "meglio", "peggio", "pari"], righe, sinistra=1), ""]
    out += ["- chunk dati: media dei chunk passati all'LLM (al massimo 5). Meno di 5 quando la soglia sui punteggi del"
            " reranker (config/generazione.toml, piano 07) toglie chunk: "
            + "; ".join(f"{e}: {meno_di_5[e]} domande" for e, _ in giri) + ".",
            "- Un solo giro per ranking: il piano 08 ha misurato rumore tra giri anche con temperature 0.", ""]
    return out


if __name__ == "__main__":
    main()
