# RAG System for Pittsburgh/CMU Question Answering

## Project Structure

```
├── src/
│   ├── __init__.py            # Package exports
│   ├── document_processor.py  # HTML parsing, sentence-aware chunking
│   ├── retriever.py           # Dense (FAISS), Sparse (BM25), Hybrid (RRF) retrieval
│   ├── generator.py           # LLM answer generation (TinyLlama/Phi-3/Mistral)
│   ├── rag_pipeline.py        # End-to-end RAG pipeline
│   └── scraper.py             # Web scraper for data collection
├── additional_data/           # 17 curated HTML sources (CMU, Pittsburgh, events)
├── experiment_outputs/        # Generated answers for each configuration
├── run_rag.py                 # Main RAG pipeline script
├── run_experiments.py         # Ablation experiments runner
├── run_closed_book.py         # Closed-book evaluation (no retrieval)
├── requirements.txt           # Python dependencies
└── leaderboard_queries.json   # 157 evaluation queries
```

## Usage

```bash
pip install -r requirements.txt
python run_rag.py              # Run RAG pipeline
python run_experiments.py      # Run experiments
python run_closed_book.py      # Run closed-book baseline
```
