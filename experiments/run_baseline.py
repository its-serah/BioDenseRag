"""
Baseline experiment: Sensor data only (no retrieval)
"""

import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from biorag.data.loaders.synthetic_loader import SyntheticImpedanceGenerator
from biorag.data.preprocessing.features import extract_impedance_features
from biorag.llm import BioRAGPipeline
from biorag.evaluation import evaluate_pipeline
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 80)
    logger.info("BASELINE EXPERIMENT: Sensor-only (no retrieval)")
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
    
    # Initialize pipeline (no retriever for baseline)
    logger.info("Loading LLM...")
    pipeline = BioRAGPipeline(
        model_name="mistralai/Mistral-7B-Instruct-v0.2",
        retriever=None,
        quantization="4bit"
    )
    
    # Run baseline (no retrieval)
    logger.info("Running baseline reasoning (no retrieval)...")
    results = pipeline.batch_reason(samples[:5], use_retrieval=False)  # Run on subset for speed
    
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
    
    with open(output_dir / "baseline_results.json", 'w') as f:
        json.dump({
            'experiment': 'baseline',
            'num_samples': len(results),
            'metrics': metrics,
            'results': results
        }, f, indent=2)
    
    logger.info("\n" + "=" * 80)
    logger.info("BASELINE METRICS:")
    logger.info(json.dumps(metrics, indent=2))
    logger.info("=" * 80)
    logger.info(f"Results saved to {output_dir / 'baseline_results.json'}")


if __name__ == "__main__":
    main()
