"""
Proposed experiment: Sensor data + RAG (PubMed + UMLS)
"""

import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from biorag.data.loaders.synthetic_loader import SyntheticImpedanceGenerator
from biorag.data.preprocessing.features import extract_impedance_features
from biorag.retrieval import BiomedicalRetriever, PubMedClient, UMLSClient, BiomedicalEmbedder
from biorag.llm import BioRAGPipeline
from biorag.evaluation import evaluate_pipeline
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 80)
    logger.info("PROPOSED EXPERIMENT: Sensor + RAG (PubMed + UMLS)")
    logger.info("=" * 80)
    
    # Generate synthetic test data
    logger.info("Generating synthetic impedance data...")
    generator = SyntheticImpedanceGenerator(fs=100.0, seed=42)
    
    states = ['normal_hydration', 'dehydrated', 'overhydrated']
    samples = []
    ground_truth = []
    
    for state in states:
        for i in range(10):
            data = generator.generate(state, duration=60.0)
            features = extract_impedance_features(
                data['impedance'],
                data['temperature'],
                data['fs']
            )
            samples.append({
                'sensor_features': features,
                'sensor_type': 'impedance',
                'question': 'What is the hydration state based on these readings?'
            })
            ground_truth.append(state)
    
    logger.info(f"Generated {len(samples)} samples across {len(states)} states")
    
    # Initialize retrieval components
    logger.info("Initializing retrieval system...")
    embedder = BiomedicalEmbedder(
        model_name="emilyalsentzer/Bio_ClinicalBERT",
        device="cuda"
    )
    
    pubmed_client = PubMedClient(
        email="your-email@example.com",
        cache_dir="cache/pubmed"
    )
    
    umls_client = UMLSClient()  # Will use UMLS_API_KEY env variable if set
    
    retriever = BiomedicalRetriever(
        embedder=embedder,
        pubmed_client=pubmed_client,
        umls_client=umls_client,
        top_k=5,
        similarity_threshold=0.5
    )
    
    # Initialize pipeline with retriever
    logger.info("Loading LLM...")
    pipeline = BioRAGPipeline(
        model_name="mistralai/Mistral-7B-Instruct-v0.2",
        retriever=retriever,
        quantization="4bit"
    )
    
    # Run proposed (with retrieval)
    logger.info("Running RAG reasoning (with retrieval)...")
    results = pipeline.batch_reason(samples[:5], use_retrieval=True)  # Run on subset for speed
    
    # Evaluate
    logger.info("Evaluating results...")
    metrics = evaluate_pipeline(
        results,
        ground_truth=ground_truth[:5],
        categories=states
    )
    
    # Save results
    output_dir = Path(__file__).parent.parent / "results"
    output_dir.mkdir(exist_ok=True)
    
    with open(output_dir / "proposed_results.json", 'w') as f:
        json.dump({
            'experiment': 'proposed_rag',
            'num_samples': len(results),
            'metrics': metrics,
            'results': results
        }, f, indent=2)
    
    logger.info("\n" + "=" * 80)
    logger.info("PROPOSED RAG METRICS:")
    logger.info(json.dumps(metrics, indent=2))
    logger.info("=" * 80)
    logger.info(f"Results saved to {output_dir / 'proposed_results.json'}")


if __name__ == "__main__":
    main()
