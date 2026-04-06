"""
Baseline+ experiment: Sensor data + generic medical context (no dynamic retrieval)

This serves as an intermediate baseline between:
- Baseline: Sensor-only (no medical knowledge)
- Proposed: Sensor + dynamically retrieved knowledge (PubMed + UMLS)

Baseline+ uses static, hand-crafted medical knowledge to test whether
dynamic retrieval provides value over generic domain knowledge.
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from biorag.data.loaders.synthetic_loader import SyntheticImpedanceGenerator
from biorag.data.preprocessing.features import extract_impedance_features
from biorag.llm import BioRAGPipeline
from biorag.evaluation import evaluate_pipeline
from biorag.evaluation.reasoning import evaluate_reasoning_quality
import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 80)
    logger.info("BASELINE+ EXPERIMENT: Sensor + Generic Medical Context")
    logger.info("=" * 80)

    # Generate synthetic test data
    logger.info("Generating synthetic impedance data...")
    generator = SyntheticImpedanceGenerator(fs=100.0, seed=42)

    states = ["normal_hydration", "dehydrated", "overhydrated"]
    samples = []
    ground_truth = []

    for state in states:
        for i in range(10):
            data = generator.generate(state, duration=60.0)
            features = extract_impedance_features(
                data["impedance"], data["temperature"], data["fs"]
            )
            samples.append(
                {
                    "sensor_features": features,
                    "sensor_type": "impedance",
                    "question": "What is the hydration state based on these readings?",
                }
            )
            ground_truth.append(state)

    logger.info(f"Generated {len(samples)} samples across {len(states)} states")

    # Initialize pipeline (no retriever — uses baseline_plus prompt)
    logger.info("Loading LLM...")
    pipeline = BioRAGPipeline(
        model_name="mistralai/Mistral-7B-Instruct-v0.2",
        retriever=None,
        quantization="4bit",
    )

    # Run with baseline_plus style (includes generic medical context in prompt)
    logger.info("Running baseline+ reasoning (generic medical context)...")
    results = []
    for i, sample in enumerate(samples[:5]):
        logger.info(f"Processing sample {i+1}/5")
        result = pipeline.reason(
            sensor_features=sample["sensor_features"],
            sensor_type=sample["sensor_type"],
            question=sample["question"],
            use_retrieval=False,
            prompt_style="baseline_plus",
        )
        result["sample_id"] = i
        results.append(result)

    # Evaluate — classification + hallucination + reasoning quality
    logger.info("Evaluating results...")
    metrics = evaluate_pipeline(
        results, ground_truth=ground_truth[:5], categories=states
    )

    # Add reasoning quality metrics
    reasoning_metrics = evaluate_reasoning_quality(results)
    metrics["reasoning_quality"] = {
        k: v for k, v in reasoning_metrics.items() if k != "per_sample"
    }

    # Save results
    output_dir = Path(__file__).parent.parent / "results"
    output_dir.mkdir(exist_ok=True)

    with open(output_dir / "baseline_plus_results.json", "w") as f:
        json.dump(
            {
                "experiment": "baseline_plus",
                "description": "Sensor data + generic medical context (no dynamic retrieval)",
                "num_samples": len(results),
                "metrics": metrics,
            },
            f,
            indent=2,
            default=str,
        )

    logger.info("\n" + "=" * 80)
    logger.info("BASELINE+ METRICS:")
    logger.info(json.dumps(metrics, indent=2, default=str))
    logger.info("=" * 80)
    logger.info(f"Results saved to {output_dir / 'baseline_plus_results.json'}")


if __name__ == "__main__":
    main()
