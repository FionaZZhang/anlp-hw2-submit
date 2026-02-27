#!/usr/bin/env python3
"""
Closed-book evaluation script.
Runs the LLM without any retrieved context to compare against RAG.
Uses same output format as run_rag.py for consistency.
"""
import os
import sys
import json
from pathlib import Path
from tqdm import tqdm

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.generator import SimpleGenerator

ANDREW_ID = "Magmar"


def main():
    QUERIES_PATH = "leaderboard_queries.json"
    OUTPUT_PATH = "experiment_outputs/closed_book.json"
    MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    # Load queries
    print("Closed-Book Evaluation")

    with open(QUERIES_PATH, 'r') as f:
        queries = json.load(f)
    print(f"Loaded {len(queries)} queries")

    # Initialize generator
    print(f"\nLoading model: {MODEL_NAME}")
    generator = SimpleGenerator(MODEL_NAME)

    # Process queries
    print("Generating closed-book answers...")

    results = {}
    if ANDREW_ID:
        results["andrewid"] = ANDREW_ID

    for query in tqdm(queries, desc="Answering questions"):
        qid = query['id']
        question = query['question']
        answer = generator.generate_answer(question, retrieved_docs=[])
        results[qid] = answer

    # Save results
    Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
