"""
BioSenseRAG Demo: Quick Start Example
Run this script to test the complete pipeline
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from biorag.data.loaders.synthetic_loader import SyntheticImpedanceGenerator
from biorag.data.preprocessing.features import extract_impedance_features, create_text_summary
from biorag.retrieval import BiomedicalRetriever, PubMedClient
from biorag.llm import BioRAGPipeline
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    print("\n" + "=" * 80)
    print("BioSenseRAG DEMO: Knowledge-Augmented Sensor Reasoning")
    print("=" * 80 + "\n")
    
    # Step 1: Generate synthetic sensor data
    print("Step 1: Generating synthetic impedance data...")
    generator = SyntheticImpedanceGenerator(fs=100.0, seed=42)
    data = generator.generate('dehydrated', duration=60.0)
    
    print(f"  Generated {len(data['impedance'])} samples at {data['fs']} Hz")
    print(f"  State: {data['state']} - {data['state_description']}")
    print(f"  Mean impedance: {np.mean(data['impedance']):.1f} Ω")
    print(f"  Mean temperature: {np.mean(data['temperature']):.2f} °C")
    
    # Step 2: Extract features
    print("\nStep 2: Extracting features...")
    features = extract_impedance_features(
        data['impedance'],
        data['temperature'],
        data['fs']
    )
    
    summary = create_text_summary(features, 'impedance')
    print(f"  {summary}")
    
    # Step 3: Initialize retrieval (PubMed only for demo)
    print("\nStep 3: Initializing retrieval system...")
    pubmed_client = PubMedClient(
        email="demo@example.com",
        cache_dir="cache/pubmed"
    )
    
    retriever = BiomedicalRetriever(
        pubmed_client=pubmed_client,
        umls_client=None,  # Skip UMLS for demo
        top_k=3
    )
    
    print("  Retrieval system ready")
    
    # Step 4: Retrieve knowledge
    print("\nStep 4: Retrieving biomedical knowledge...")
    retrieved_docs = retriever.retrieve(features, 'impedance')
    
    print(f"  Retrieved {len(retrieved_docs)} documents:")
    for i, doc in enumerate(retrieved_docs, 1):
        print(f"    [{i}] {doc.get('title', 'N/A')[:60]}... (similarity: {doc.get('similarity', 0):.2f})")
    
    # Step 5: LLM reasoning (requires GPU and model download)
    print("\nStep 5: LLM Reasoning")
    print("  NOTE: This step requires ~5GB GPU memory and will download Mistral-7B (~4GB)")
    response = input("  Do you want to proceed with LLM inference? (y/n): ")
    
    if response.lower() == 'y':
        print("  Loading LLM (this may take a few minutes)...")
        pipeline = BioRAGPipeline(
            model_name="mistralai/Mistral-7B-Instruct-v0.2",
            retriever=retriever,
            quantization="4bit"
        )
        
        print("  Generating response...")
        result = pipeline.reason(
            sensor_features=features,
            sensor_type='impedance',
            question="What is the likely hydration state? Explain your reasoning.",
            use_retrieval=True
        )
        
        print("\n" + "=" * 80)
        print("LLM RESPONSE:")
        print("=" * 80)
        print(result['response'])
        print("=" * 80)
    else:
        print("  Skipped LLM inference.")
    
    print("\n✅ Demo complete!")
    print("Next steps:")
    print("  - Run full experiments: python experiments/run_baseline.py")
    print("  - Run RAG experiments: python experiments/run_proposed.py")
    print("  - Explore PhysioNet data loaders for real ECG/PPG data")
    print()


if __name__ == "__main__":
    main()
