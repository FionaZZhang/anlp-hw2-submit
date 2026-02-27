#!/usr/bin/env python3
"""
Script to run RAG pipeline
"""
import os
import sys

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.document_processor import process_documents
from src.retriever import HybridRetriever
from src.generator import SimpleGenerator
import json
from pathlib import Path
from tqdm import tqdm


def main():
    # Configuration
    DATA_DIRS = ["baseline_data", "additional_data"]
    DOCUMENTS_PATH = "data/processed/documents.json"
    QUERIES_PATH = "leaderboard_queries.json"
    OUTPUT_PATH = "system_outputs/system_output_2.json"
    REPROCESS_DOCS = False
    ANDREW_ID = "Magmar" 
    MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"
    TOP_K = 5 

    # Step 1: Process documents if needed
    if REPROCESS_DOCS or not Path(DOCUMENTS_PATH).exists():
        print("Step 1: Processing documents...")
        Path(DOCUMENTS_PATH).parent.mkdir(parents=True, exist_ok=True)
        documents = process_documents(DATA_DIRS, DOCUMENTS_PATH)
    else:
        print("Documents already processed, loading...")
        with open(DOCUMENTS_PATH, 'r') as f:
            documents = json.load(f)

    print(f"Loaded {len(documents)} document chunks")

    # Step 2: Initialize retriever
    print("Step 2: Initializing hybrid retriever...")
    retriever = HybridRetriever()
    retriever.index_documents(documents)

    # Step 3: Initialize generator
    print("Step 3: Loading LLM for answer generation...")
    generator = SimpleGenerator(MODEL_NAME)

    # Step 4: Process queries
    print("Step 4: Processing queries...")

    with open(QUERIES_PATH, 'r') as f:
        queries = json.load(f)

    results = {}
    if ANDREW_ID:
        results["andrewid"] = ANDREW_ID

    for query in tqdm(queries, desc="Answering questions"):
        qid = query['id']
        question = query['question']

        # Retrieve documents
        retrieved = retriever.retrieve(question, top_k=TOP_K)

        # Generate answer
        answer = generator.generate_answer(question, retrieved)
        results[qid] = answer

    # Save results
    Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
