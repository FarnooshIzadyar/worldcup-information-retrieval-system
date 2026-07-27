# World Cup Information Retrieval System

A modular Information Retrieval (IR) system built over historical FIFA World Cup match data (1930–2022).

The project implements a complete retrieval pipeline—from structured data ingestion to indexing, boolean retrieval, ranked retrieval, and evaluation—following classical IR principles rather than relying on external search engines.

---

## Overview

The system indexes World Cup match documents and supports:

- Keyword retrieval
- Boolean retrieval (`AND`, `OR`, `NOT`)
- Field-scoped search
- TF–IDF ranking
- Document length normalization
- Standard IR evaluation metrics (Precision@K, Recall@K, AP, MAP)

The implementation is intentionally lightweight and educational, emphasizing algorithmic transparency and modular system design.

---

## Architecture

```
CSV Dataset
      │
      ▼
 Data Loader
      │
      ▼
 Document Builder
      │
      ▼
 Text Preprocessing
      │
      ▼
 Inverted Index
      │
      ▼
 Query Processor
      │
      ▼
 TF–IDF Ranker
      │
      ▼
 Evaluation / API / CLI
```

Each stage is implemented as an independent module with minimal coupling.

---

## Project Structure

```
worldcup_ir/
├── builder/
├── evaluation/
├── index/
├── loader/
├── preprocessing/
├── query/
├── ranking/
├── api/
└── main.py
```

The codebase follows a pipeline architecture where every component has a single responsibility.

---

## Retrieval Model

The ranking model uses:

- Inverted Index
- TF–IDF weighting
- Document-length normalization
- Surface-form normalization for player names
- Deterministic ranking

Query processing supports both free-text and structured retrieval through field-aware parsing.

---

## Evaluation

The retrieval system is evaluated using manually constructed relevance judgments.

Implemented metrics include:

- Precision@K
- Recall@K
- Average Precision (AP)
- Mean Average Precision (MAP)

---

## Design Goals

- Modular architecture
- Separation of indexing, retrieval and ranking
- Readable implementation
- Reproducible experiments
- Minimal external dependencies

---

## Technology Stack

- Python 3.11+
- Flask
- Standard Library
- HTML / CSS / JavaScript

No external search engine or database is required.

---

## Running

```bash
python -m worldcup_ir.main
```

or

```bash
python -m worldcup_ir.main --evaluate
```

API mode:

```bash
python app.py
```

---

## Repository Status

This project is actively developed as an academic Information Retrieval system. Future work includes retrieval optimization, richer field indexing, phrase queries, and advanced ranking models.

---

## License

MIT License.
