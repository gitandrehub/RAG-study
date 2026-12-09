# Piano 01 — confronto delle tecniche di chunking

Corpus: 78 documenti `.md`. Tokenizer: `jinaai/jina-embeddings-v2-small-en`. Giudice di coerenza: `jinaai/jina-embeddings-v2-small-en`. Fixed 500/50, semantic al percentile 95.0, late con l_max 8192 e overlap 512 sui confini del fixed.

| Metrica | fixed | fixed_450 | fixed_400 | fixed_300 | fixed_256 | fixed_128 | semantic_minilm | semantic_e5 | late | late_256 | late_128 | contextual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chunk | 3349 | 3720 | 4184 | 5560 | 6524 | 13015 | 3536 | 3503 | 3349 | 6524 | 13015 | 3720 |
| Coerenza media | 0.764 | 0.766 | 0.768 | 0.771 | 0.774 | 0.782 | 0.763 | 0.770 | 0.917 | 0.940 | 0.956 | 0.763 |
| Coerenza mediana | 0.757 | 0.758 | 0.760 | 0.763 | 0.765 | 0.771 | 0.757 | 0.758 | 0.918 | 0.941 | 0.959 | 0.759 |
| Chunk con < 2 unità (coerenza non definita) | 72 | 79 | 115 | 214 | 301 | 1913 | 468 | 630 | 72 | 301 | 1913 | 20 |
| Chunk con confine a metà unità | 3336 | 3699 | 4165 | 5539 | 6497 | 12965 | 0 | 0 | 3336 | 6497 | 12965 | 3699 |
| % chunk con confine a metà unità | 99.6 | 99.4 | 99.5 | 99.6 | 99.6 | 99.6 | 0.0 | 0.0 | 99.6 | 99.6 | 99.6 | 99.4 |
| Unità tagliate | 5740 | 6362 | 6991 | 8952 | 10273 | 17438 | 0 | 0 | 5740 | 10273 | 17438 | 6362 |
| Chunk identici (copie) | 3 | 4 | 10 | 18 | 23 | 107 | 112 | 221 | 3 | 23 | 107 | 4 |
| % caratteri ridondanti | 9.8 | 9.9 | 9.9 | 9.8 | 10.1 | 10.0 | 0.0 | 0.0 | 9.8 | 10.1 | 10.0 | 9.9 |
| % frasi ripetute (≥ 5 parole) | 17.6 | 17.5 | 17.1 | 16.4 | 15.9 | 14.1 | 12.6 | 12.6 | 17.6 | 15.9 | 14.1 | 17.5 |
| Tempo totale di chunking (s) | 3.5 | 3.6 | 3.2 | 3.7 | 3.5 | 3.4 | 302.4 | 603.9 | 1332.9 | – | – | – |
| Tempo medio per chunk (ms) | 1.0 | 1.0 | 0.8 | 0.7 | 0.5 | 0.3 | 85.5 | 172.4 | 398.0 | – | – | – |
| Chunk vuoti | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Chunk senza contenuto | 25 | 24 | 33 | 55 | 70 | 213 | 40 | 4 | 25 | 70 | 213 | 24 |
| Token: min | 55 | 51 | 41 | 36 | 31 | 15 | 1 | 1 | 55 | 31 | 15 | 112 |
| Token: p5 | 500 | 450 | 400 | 300 | 256 | 128 | 6 | 5 | 500 | 256 | 128 | 498 |
| Token: p25 | 500 | 450 | 400 | 300 | 256 | 128 | 59 | 48 | 500 | 256 | 128 | 506 |
| Token: mediana | 500 | 450 | 400 | 300 | 256 | 128 | 217 | 185 | 500 | 256 | 128 | 511 |
| Token: p75 | 500 | 450 | 400 | 300 | 256 | 128 | 541 | 516 | 500 | 256 | 128 | 517 |
| Token: p95 | 500 | 450 | 400 | 300 | 256 | 128 | 1568 | 1646 | 500 | 256 | 128 | 526 |
| Token: max | 500 | 450 | 400 | 300 | 256 | 128 | 12987 | 15455 | 500 | 256 | 128 | 553 |
| Token: media | 495 | 446 | 396 | 298 | 255 | 128 | 422 | 426 | 495 | 255 | 128 | 508 |
| Token: dev_std | 40 | 36 | 31 | 18 | 15 | 5 | 616 | 741 | 40 | 15 | 5 | 37 |

## Note per leggere i numeri

- `late` ha gli stessi confini di `fixed` (scelta A del piano): tutte le metriche di testo coincidono per costruzione. Cambia solo la coerenza, misurata con embedding contestuali.
- La coerenza di `late` è gonfiata per costruzione: le unità condividono il contesto del documento, quindi i coseni salgono. Si legge come "quanto la rappresentazione late vede le frasi come legate", non come un chunking migliore.
- Per il semantic le frasi interrotte valgono 0 per costruzione (i chunk sono fatti di unità intere): è un controllo di correttezza.
- La coerenza considera solo le unità interamente dentro il chunk; le unità tagliate ai bordi del fixed sono escluse.
- Ridondanza in caratteri, non in token. Le frasi ripetute includono le descrizioni delle immagini che Datalab scrive due volte e i loghi ripetuti in ogni slide.
- Tecniche non valutate (output assente): semantic_sent2vec.

## Istogrammi

![fixed](istogramma_token_fixed.png)
![fixed_450](istogramma_token_fixed_450.png)
![fixed_400](istogramma_token_fixed_400.png)
![fixed_300](istogramma_token_fixed_300.png)
![fixed_256](istogramma_token_fixed_256.png)
![fixed_128](istogramma_token_fixed_128.png)
![semantic_minilm](istogramma_token_semantic_minilm.png)
![semantic_e5](istogramma_token_semantic_e5.png)
![late](istogramma_token_late.png)
![late_256](istogramma_token_late_256.png)
![late_128](istogramma_token_late_128.png)
![contextual](istogramma_token_contextual.png)
