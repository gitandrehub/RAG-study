# RAG su materiale universitario: un ablation study

Progetto diviso in 3 parti:

| sezione | a cosa serve | test fatti |
|---|---|---|
| chunking | dividere il documento in pezzi | fixed, semantic, late chunking, contextual |
| retrieval | trovare i pezzi giusti per domanda | bm25, DPR, ColBERT, hybrid + reranker |
| generation | scrivere la risposta dai pezzi trovati | 4 llm open-weight |

```
PDF ─► Markdown ─► contextual chunking ─► retrieval ibrido ─► reranking (nemotron-rerank-1b) ─► primi 5 chunk ─► LLM
```

---

## Corpus e domande

Il corpus ha 78 documenti Markdown, circa 1,5 milioni di token, divisi in sei cartelle.

Per fare i test ho usato 75 domande in inglese. Ogni domanda ha le sue evidenze (i passaggi dei documenti che contengono la risposta) e una risposta di riferimento scritta solo a partire da quelle evidenze. Le domande sono state così divise:

| tipo | domande | cosa chiede |
|---|---|---|
| specifica | 40 | un fatto che sta in un solo passaggio |
| sparsa | 20 | una risposta in più parti, presa da 2-3 documenti diversi |
| generale lunga | 8 | un riassunto (es. "Summarize the ColBERT paper's abstract") |
| generale breve | 7 | un fatto secco (es. "Who proposed the HITS algorithm?") |

---

## Metriche

### Chunking
- **numero di chunk** e **token per chunk** per capire quanti chunk in totale andranno indicizzati e quanto lunghi saranno in media i chunk che arriveranno all'LLM
- **coerenza**: cosine similarity tra tutte le coppie di frasi dentro un chunk, con gli embedding di jina-embeddings-v2-small-en. Più è alta, più il chunk parla di una cosa sola.
- **chunk con confine a metà frase**: la quota dei chunk che iniziano o finiscono dentro una frase.

### Retrieval
Le metriche guardano solo i primi 5 chunk restituiti (k = 5):

- **hit@5**: conta le evidenze coperte, cioè la quota delle evidenze della domanda che hanno almeno un chunk rilevante nei primi 5. Se una domanda ha 2 evidenze e nei primi 5 ne trovo una, vale 0,5
- **nDCG@5**: valuta quanto è buona nel complessivo la classifica: la guarda tutta, assegna i pesi a ogni chunk contenente le evidenze e confronta il risultato con il valore DCG ideale (ideale = tutte le evidenze stanno in alto) 
- **MRR@5**: guarda solo il primo chunk rilevante; vale 1 / posizione(chunk_rilevante), quindi se in prima posizione vale 1

hit@5 dice se l'informazione arriva all'LLM. nDCG@5 e MRR@5 dicono anche quanto in alto arriva.

### Generazione
- **similarità coseno**: il coseno tra l'embedding della risposta del modello e quello della risposta di riferimento, sempre con jina-embeddings-v2-small-en.


---

## Fase 1: chunking

Ho provato quattro modi di dividere i documenti.

| metodo | come funziona | riferimento |
|---|---|---|
| fixed | finestre di 500, 450, 400, 300 token con 10% di overlap | - |
| semantic | apro un chunk nuovo quando la distanza tra due frasi vicine supera il 95° percentile; due modelli di embedding (all-MiniLM-L6-v2, multilingual-e5-small) | - |
| late chunking | codifico il documento intero con un modello a contesto lungo (jina-embeddings-v2-small-en, 8192 token) e poi faccio la media dei token di ogni chunk, così ogni chunk "vede" il resto del documento | Günther et al., *Late Chunking*, [arXiv:2409.04701](https://arxiv.org/abs/2409.04701) |
| contextual | un LLM legge il documento intero e scrive 50-70 token che spiegano dove sta il chunk; il contesto va davanti al chunk prima di indicizzarlo | Anthropic, [*Contextual Retrieval*](https://www.anthropic.com/research/contextual-retrieval) |

**Metriche sul testo**

| metodo | chunk | token mediana / max | coerenza | chunk con confine a metà frase |
|---|---:|---:|---:|---:|
| fixed 500 | 3.349 | 500 / 500 | 0,764 | 99,6% |
| fixed 450 | 3.720 | 450 / 450 | 0,766 | 99,4% |
| fixed 400 | 4.184 | 400 / 400 | 0,768 | 99,5% |
| fixed 300 | 5.560 | 300 / 300 | 0,771 | 99,6% |
| semantic MiniLM | 3.536 | 217 / 12.987 | 0,763 | 0% |
| semantic e5 | 3.503 | 185 / 15.455 | 0,770 | 0% |
| late 500 | 3.349 | 500 / 500 | 0,917 | 99,6% |
| late 256 | 6.524 | 256 / 256 | 0,940 | 99,6% |
| late 128 | 13.015 | 128 / 128 | 0,956 | 99,6% |
| contextual (450 + contesto) | 3.720 | 511 / 553 | 0,763 | 99,4% |

---

## Fase 2: retrieval

Ho provato tre retriever, tutti con checkpoint pubblici e senza fine-tuning.

| retriever | tipo | riferimento |
|---|---|---|
| BM25 | lessicale, conta le parole in comune | Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009) |
| DPR | denso, un vettore per testo | Karpukhin et al., *Dense Passage Retrieval* (2020), checkpoint `facebook/dpr-*-single-nq-base` |
| ColBERT | denso, un vettore per token e confronto token per token (MaxSim) | Khattab & Zaharia, *ColBERT* (2020); Santhanam et al., *ColBERTv2* (2022), checkpoint `colbert-ir/colbertv2.0` |

**Risultati per chunking e retriever**

<table>
  <tr><th rowspan="2">chunking</th><th colspan="3" align="center" style="border-left: 2px solid">BM25</th><th colspan="3" align="center" style="border-left: 2px solid">DPR</th><th colspan="3" align="center" style="border-left: 2px solid">ColBERT</th></tr>
  <tr><th align="center" style="border-left: 2px solid">hit@5</th><th align="center">nDCG@5</th><th align="center">MRR@5</th><th align="center" style="border-left: 2px solid">hit@5</th><th align="center">nDCG@5</th><th align="center">MRR@5</th><th align="center" style="border-left: 2px solid">hit@5</th><th align="center">nDCG@5</th><th align="center">MRR@5</th></tr>
  <tr><td>fixed 500</td><td align="center" style="border-left: 2px solid">0,687</td><td align="center">0,604</td><td align="center">0,642</td><td align="center" style="border-left: 2px solid">0,299</td><td align="center">0,245</td><td align="center">0,284</td><td align="center" style="border-left: 2px solid">0,691</td><td align="center">0,585</td><td align="center">0,628</td></tr>
  <tr><td>fixed 450</td><td align="center" style="border-left: 2px solid">0,710</td><td align="center">0,607</td><td align="center">0,654</td><td align="center" style="border-left: 2px solid">0,246</td><td align="center">0,201</td><td align="center">0,205</td><td align="center" style="border-left: 2px solid">0,719</td><td align="center">0,633</td><td align="center">0,692</td></tr>
  <tr><td>fixed 400</td><td align="center" style="border-left: 2px solid">0,671</td><td align="center">0,565</td><td align="center">0,598</td><td align="center" style="border-left: 2px solid">0,282</td><td align="center">0,216</td><td align="center">0,233</td><td align="center" style="border-left: 2px solid">0,673</td><td align="center">0,594</td><td align="center">0,660</td></tr>
  <tr><td>fixed 300</td><td align="center" style="border-left: 2px solid">0,661</td><td align="center">0,546</td><td align="center">0,605</td><td align="center" style="border-left: 2px solid">0,324</td><td align="center">0,227</td><td align="center">0,238</td><td align="center" style="border-left: 2px solid">0,682</td><td align="center">0,577</td><td align="center">0,636</td></tr>
  <tr><td>semantic MiniLM</td><td align="center" style="border-left: 2px solid">0,654</td><td align="center">0,538</td><td align="center">0,548</td><td align="center" style="border-left: 2px solid">0,278</td><td align="center">0,208</td><td align="center">0,199</td><td align="center" style="border-left: 2px solid">0,482</td><td align="center">0,429</td><td align="center">0,487</td></tr>
  <tr><td>late 500 (adattato a DPR e ColBERT)</td><td align="center" style="border-left: 2px solid">0,687</td><td align="center">0,604</td><td align="center">0,642</td><td align="center" style="border-left: 2px solid">0,084</td><td align="center">0,055</td><td align="center">0,054</td><td align="center" style="border-left: 2px solid">0,684</td><td align="center">0,597</td><td align="center">0,646</td></tr>
  <tr><td>contextual 450</td><td align="center" style="border-left: 2px solid"><b>0,788</b></td><td align="center"><b>0,676</b></td><td align="center"><b>0,708</b></td><td align="center" style="border-left: 2px solid"><b>0,363</b></td><td align="center"><b>0,280</b></td><td align="center"><b>0,293</b></td><td align="center" style="border-left: 2px solid"><b>0,765</b></td><td align="center"><b>0,711</b></td><td align="center"><b>0,754</b></td></tr>
  <tr><td>contextual 400</td><td align="center" style="border-left: 2px solid">0,714</td><td align="center">0,615</td><td align="center">0,640</td><td align="center" style="border-left: 2px solid">0,314</td><td align="center">0,248</td><td align="center">0,262</td><td align="center" style="border-left: 2px solid">0,764</td><td align="center">0,700</td><td align="center">0,753</td></tr>
</table>

Da cui ne esce che il metodo di chunking che da migliori risultati è il contextual con finestra da 450.

### Retrieval ibrido

Con il contextual, BM25 e ColBERT sono simili ma sbagliano su domande diverse: BM25 va meglio sulle sparse, ColBERT sulle generali brevi.

<table>
  <tr><th rowspan="2">tipo di domanda</th><th colspan="3" align="center" style="border-left: 2px solid">BM25</th><th colspan="3" align="center" style="border-left: 2px solid">ColBERT</th></tr>
  <tr><th align="center" style="border-left: 2px solid">hit@5</th><th align="center">nDCG@5</th><th align="center">MRR@5</th><th align="center" style="border-left: 2px solid">hit@5</th><th align="center">nDCG@5</th><th align="center">MRR@5</th></tr>
  <tr><td>specifica (40)</td><td align="center" style="border-left: 2px solid"><b>0,838</b></td><td align="center">0,706</td><td align="center">0,701</td><td align="center" style="border-left: 2px solid">0,821</td><td align="center"><b>0,725</b></td><td align="center"><b>0,720</b></td></tr>
  <tr><td>sparsa (20)</td><td align="center" style="border-left: 2px solid"><b>0,672</b></td><td align="center"><b>0,589</b></td><td align="center"><b>0,710</b></td><td align="center" style="border-left: 2px solid">0,559</td><td align="center">0,542</td><td align="center">0,688</td></tr>
  <tr><td>generale lunga (8)</td><td align="center" style="border-left: 2px solid">0,958</td><td align="center">0,807</td><td align="center">0,760</td><td align="center" style="border-left: 2px solid"><b>1,000</b></td><td align="center"><b>0,942</b></td><td align="center"><b>0,938</b></td></tr>
  <tr><td>generale breve (7)</td><td align="center" style="border-left: 2px solid">0,639</td><td align="center">0,601</td><td align="center">0,679</td><td align="center" style="border-left: 2px solid"><b>0,762</b></td><td align="center"><b>0,845</b></td><td align="center"><b>0,929</b></td></tr>
</table>

Ho provato a unirli in tre modi:

- RRF (Reciprocal Rank Fusion, k = 60), che unisce le due liste in base alla posizione in classifica dei chunk e non in base allo score.
- massimo degli z-score: normalizzo i punteggi dei due retriever e per ogni chunk tengo il più alto.
- somma degli z-score: stessa normalizzazione, ma sommo i due punteggi.

| metodo | hit@5 | nDCG@5 | MRR@5 |
|---|---|---|---|
| BM25 | 0,788 | 0,676 | 0,708 |
| ColBERT | 0,765 | 0,711 | 0,754 |
| ibrido RRF | 0,780 | 0,710 | 0,744 |
| ibrido massimo z | 0,788 | 0,721 | 0,766 |
| **ibrido somma z** | **0,798** | **0,733** | **0,774** |

---

## Fase 3: reranking

Ho provato sei reranker, dai cross-encoder classici a quelli basati su LLM:

| reranker | parametri | hit@5 | nDCG@5 | MRR@5 | s per domanda |
|---|---|---|---|---|---|
| baseline (nessun reranker) | - | 0,798 | 0,733 | 0,774 | - |
| ms-marco-MiniLM-L12-v2 | 33M | 0,735 | 0,663 | 0,724 | 0,39 |
| bge-reranker-v2-m3 | 0,6B | 0,867 | 0,776 | 0,786 | 0,93 |
| jina-reranker-v3 | 0,6B | 0,861 | 0,831 | 0,893 | 4,50 |
| **llama-nemotron-rerank-1b-v2** | 1B | **0,867** | **0,855** | **0,919** | 2,42 |
| Qwen3-Reranker-4B | 4B | 0,865 | 0,848 | 0,892 | 12,12 |
| Amazon Rerank 1.0 | n/d | 0,857 | 0,798 | 0,850 | n/d |

da cui si vede che nemotron, il modello di nvdia, è il migliore e non è neanche così tanto lento.

---

## Fase 4: generation

Ho confrontato 4 modelli open-weight, due ad uso "comune", due più grandi:

| modello | parametri | gruppo |
|---|---|---|
| DeepSeek V4.1 Flash | MoE 552B | grande |
| Kimi K3 | 2,8T, con ragionamento | grande |
| Inkling 2 Mini | MoE 26,4B (3,4B attivi) | locale |
| Qwen3.8 27B | 27B densi | locale |

Ogni modello riceve la domanda e 5 chunk, e deve rispondere solo con quelli; se non bastano, non risponde. Ho fatto prove con il reranker sui primi 5 chunk dell'ibrido e senza reranker:

<table>
  <tr><th rowspan="2">modello</th><th colspan="3" align="center" style="border-left: 2px solid">reranker sui primi 5</th><th colspan="3" align="center" style="border-left: 2px solid">senza reranker</th></tr>
  <tr><th align="center" style="border-left: 2px solid">similarità (tutte)</th><th align="center">similarità (considerando solo le risposte date)</th><th align="center">non risposte</th><th align="center" style="border-left: 2px solid">similarità (tutte)</th><th align="center">similarità (considerando solo le risposte date)</th><th align="center">non risposte</th></tr>
  <tr><td>DeepSeek V4.1 Flash</td><td align="center" style="border-left: 2px solid">0,885</td><td align="center">0,934</td><td align="center">4</td><td align="center" style="border-left: 2px solid">0,883</td><td align="center">0,933</td><td align="center">4</td></tr>
  <tr><td>Kimi K3</td><td align="center" style="border-left: 2px solid">0,910</td><td align="center">0,934</td><td align="center"><b>2</b></td><td align="center" style="border-left: 2px solid">0,911</td><td align="center">0,936</td><td align="center"><b>2</b></td></tr>
  <tr><td>Inkling 2 Mini</td><td align="center" style="border-left: 2px solid"><b>0,912</b></td><td align="center"><b>0,937</b></td><td align="center"><b>2</b></td><td align="center" style="border-left: 2px solid"><b>0,913</b></td><td align="center"><b>0,938</b></td><td align="center"><b>2</b></td></tr>
  <tr><td>Qwen3.8 27B</td><td align="center" style="border-left: 2px solid">0,885</td><td align="center">0,934</td><td align="center">4</td><td align="center" style="border-left: 2px solid">0,875</td><td align="center"><b>0,938</b></td><td align="center">5</td></tr>
</table>

da cui si nota che Inkling 2 Mini risulta il modello migliore, e che riordinare i 5 chunk con il reranker non cambia le risposte di nessuno dei 4 modelli.

### Reranker sui primi 5 o sui primi 30

Con Inkling 2 Mini ho provato tre modi di usare il reranker. In tutti e tre all'LLM arrivano al massimo 5 chunk; cambia solo da dove vengono:

| metodo | chunk dati all'LLM | hit@5 | similarità (tutte) | similarità (considerando solo le risposte date) | non risposte |
|---|---|---|---|---|---|
| senza reranker | i primi 5 dell'ibrido | 0,798 | 0,913 | 0,938 | 2 |
| reranker sui primi 5 | gli stessi 5 dell'ibrido, in un ordine diverso | 0,798 | 0,912 | 0,937 | 2 |
| reranker sui primi 30 | i 5 migliori tra i primi 30 dell'ibrido | **0,867** | **0,939** | **0,939** | **0** |

Usare il reranker sui primi 5 non cambia niente: all'LLM arrivano gli stessi chunk, solo in un ordine diverso, e le risposte restano le stesse (0,913 contro 0,912, con le stesse 2 non risposte). Per Inkling l'ordine dei chunk non conta.

---

## Struttura del repository

```
scripts/
  dataset/       conversione dei PDF e costruzione delle domande
  chunking/      fixed, semantic, late, contextual e metriche sul testo
  retrieval/     BM25, DPR, ColBERT, ibrido, late chunking con jina e metriche
  reranking/     i sei reranker e la loro valutazione
  generazione/   prompt, client OpenRouter e similarità delle risposte
  colab/         zip da caricare su Colab per le parti su GPU
config/          parametri di ogni fase (TOML)
data/
  corpus/        i documenti in Markdown (non sono nella repo: materiale dei corsi)
  dataset/       domande con evidenze e risposte di riferimento
risultati/       metriche, ablation e riepiloghi
```

Le ablation complete stanno in `risultati/chunking/evaluation.txt`, `risultati/retrieval/ablation.txt` e `risultati/reranking/ablation_reranking.txt`. Il late chunking con jina ha anche la sua cartella, `risultati/jina_dense/`.
