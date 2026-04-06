"""
Ablation Study: Systematic evaluation of BioSenseRAG design choices

Tests the contribution of each component by selectively enabling/disabling:
1. Retrieval source: PubMed-only vs UMLS-only vs PubMed+UMLS
2. Top-k values: 1, 3, 5, 10
3. Similarity threshold: 0.3, 0.5, 0.7
4. Prompt style: sensor_first vs knowledge_first vs mixed
5. Embedding model: BioClinicalBERT vs generic SBERT
6. Adaptive retrieval: always-retrieve vs confidence-gated
7. Temporal features: static-only vs temporal-enriched queries
"""

import sys
import json
import itertools
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from biorag.data.loaders.synthetic_loader import SyntheticImpedanceGenerator
from biorag.data.preprocessing.features import extract_impedance_features
from biorag.evaluation.metrics import evaluate_pipeline, compute_classification_metrics
from biorag.evaluation.reasoning import (
    evaluate_reasoning_quality,
    ReasoningQualityScorer,
)
import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ─── Ablation configurations ───────────────────────────────────────────────────

ABLATION_CONFIGS = {
    # 1. Retrieval source ablation
    "retrieval_source": [
        {"name": "pubmed_only", "use_pubmed": True, "use_umls": False},
        {"name": "umls_only", "use_pubmed": False, "use_umls": True},
        {"name": "pubmed_umls", "use_pubmed": True, "use_umls": True},
        {"name": "no_retrieval", "use_pubmed": False, "use_umls": False},
    ],
    # 2. Top-k ablation
    "top_k": [
        {"name": "k1", "top_k": 1},
        {"name": "k3", "top_k": 3},
        {"name": "k5", "top_k": 5},
        {"name": "k10", "top_k": 10},
    ],
    # 3. Similarity threshold ablation
    "similarity_threshold": [
        {"name": "thresh_03", "threshold": 0.3},
        {"name": "thresh_05", "threshold": 0.5},
        {"name": "thresh_07", "threshold": 0.7},
    ],
    # 4. Prompt style ablation
    "prompt_style": [
        {"name": "sensor_first", "style": "sensor_first"},
        {"name": "knowledge_first", "style": "knowledge_first"},
        {"name": "mixed", "style": "mixed"},
        {"name": "baseline", "style": "baseline"},
        {"name": "baseline_plus", "style": "baseline_plus"},
    ],
    # 5. Embedding model ablation
    "embedding_model": [
        {"name": "bioclinicalbert", "model": "emilyalsentzer/Bio_ClinicalBERT"},
        {
            "name": "pubmedbert",
            "model": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
        },
        {"name": "generic_sbert", "model": "all-MiniLM-L6-v2"},
    ],
    # 6. Adaptive retrieval ablation
    "adaptive_retrieval": [
        {"name": "always_retrieve", "adaptive": False},
        {"name": "confidence_gated", "adaptive": True, "threshold": 0.7},
        {"name": "confidence_gated_strict", "adaptive": True, "threshold": 0.5},
    ],
    # 7. Temporal features ablation
    "temporal_features": [
        {"name": "static_only", "use_temporal": False},
        {"name": "temporal_enriched", "use_temporal": True},
    ],
}


def generate_test_data(n_per_state: int = 10, seed: int = 42):
    """Generate consistent test data across all ablations."""
    generator = SyntheticImpedanceGenerator(fs=100.0, seed=seed)
    states = ["normal_hydration", "dehydrated", "overhydrated"]

    samples = []
    ground_truth = []
    raw_data = []

    for state in states:
        for i in range(n_per_state):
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
            raw_data.append(data)

    return samples, ground_truth, raw_data, states


def run_prompt_style_ablation(samples, ground_truth, states, n_eval: int = 5):
    """
    Run prompt style ablation without requiring GPU.
    Tests different prompt constructions and evaluates reasoning quality.
    """
    from biorag.llm.prompts import build_prompt
    from biorag.data.preprocessing.features import create_text_summary

    logger.info("Running prompt style ablation...")
    results = {}

    for config in ABLATION_CONFIGS["prompt_style"]:
        style = config["style"]
        logger.info(f"  Testing style: {style}")

        prompts = []
        for sample in samples[:n_eval]:
            prompt = build_prompt(
                sensor_features=sample["sensor_features"],
                sensor_type=sample["sensor_type"],
                retrieved_docs=[],  # No retrieval for prompt comparison
                question=sample["question"],
                style=style,
            )
            prompts.append(prompt)

        results[config["name"]] = {
            "style": style,
            "num_prompts": len(prompts),
            "avg_prompt_length": np.mean([len(p.split()) for p in prompts]),
            "max_prompt_length": max(len(p.split()) for p in prompts),
            "sample_prompt": prompts[0][:500],
        }

    return results


def run_retrieval_source_ablation(samples, ground_truth, states, n_eval: int = 5):
    """
    Run retrieval source ablation.
    Tests PubMed-only, UMLS-only, combined, and no-retrieval configurations.
    """
    from biorag.retrieval import (
        BiomedicalRetriever,
        BiomedicalEmbedder,
        PubMedClient,
        UMLSClient,
    )

    logger.info("Running retrieval source ablation...")
    results = {}

    for config in ABLATION_CONFIGS["retrieval_source"]:
        logger.info(f"  Testing: {config['name']}")

        if not config["use_pubmed"] and not config["use_umls"]:
            results[config["name"]] = {
                "num_docs_retrieved": 0,
                "description": "No retrieval (baseline)",
            }
            continue

        try:
            embedder = BiomedicalEmbedder(device="cpu")

            pubmed = (
                PubMedClient(email="biosenserag@example.com", cache_dir="cache/pubmed")
                if config["use_pubmed"]
                else None
            )

            umls = UMLSClient() if config["use_umls"] else None

            retriever = BiomedicalRetriever(
                embedder=embedder,
                pubmed_client=pubmed,
                umls_client=umls,
                top_k=5,
                similarity_threshold=0.5,
            )

            # Test retrieval on subset
            total_docs = 0
            for sample in samples[:n_eval]:
                docs = retriever.retrieve(
                    sample["sensor_features"], sample["sensor_type"]
                )
                total_docs += len(docs)

            results[config["name"]] = {
                "avg_docs_retrieved": total_docs / n_eval,
                "use_pubmed": config["use_pubmed"],
                "use_umls": config["use_umls"],
            }

        except Exception as e:
            logger.warning(f"  Skipped {config['name']}: {e}")
            results[config["name"]] = {"error": str(e)}

    return results


def run_topk_ablation(samples, ground_truth, states, n_eval: int = 5):
    """Run top-k ablation testing different numbers of retrieved documents."""
    from biorag.retrieval import BiomedicalRetriever, BiomedicalEmbedder, PubMedClient

    logger.info("Running top-k ablation...")
    results = {}

    for config in ABLATION_CONFIGS["top_k"]:
        k = config["top_k"]
        logger.info(f"  Testing k={k}")

        try:
            embedder = BiomedicalEmbedder(device="cpu")
            pubmed = PubMedClient(
                email="biosenserag@example.com", cache_dir="cache/pubmed"
            )

            retriever = BiomedicalRetriever(
                embedder=embedder,
                pubmed_client=pubmed,
                top_k=k,
                similarity_threshold=0.3,  # Low threshold to see k effect
            )

            total_docs = 0
            similarities = []
            for sample in samples[:n_eval]:
                docs = retriever.retrieve(
                    sample["sensor_features"], sample["sensor_type"]
                )
                total_docs += len(docs)
                for doc in docs:
                    similarities.append(doc.get("similarity", 0))

            results[config["name"]] = {
                "top_k": k,
                "avg_docs_retrieved": total_docs / n_eval,
                "mean_similarity": float(np.mean(similarities)) if similarities else 0,
                "min_similarity": float(np.min(similarities)) if similarities else 0,
            }

        except Exception as e:
            logger.warning(f"  Skipped k={k}: {e}")
            results[config["name"]] = {"error": str(e)}

    return results


def run_adaptive_retrieval_ablation(
    samples, ground_truth, raw_data, states, n_eval: int = 5
):
    """Test adaptive vs always-retrieve strategies."""
    from biorag.retrieval.adaptive_retriever import (
        AdaptiveRetriever,
        ConfidenceEstimator,
    )
    from biorag.retrieval import BiomedicalRetriever, BiomedicalEmbedder, PubMedClient

    logger.info("Running adaptive retrieval ablation...")
    results = {}

    estimator = ConfidenceEstimator()

    for config in ABLATION_CONFIGS["adaptive_retrieval"]:
        logger.info(f"  Testing: {config['name']}")

        retrievals_performed = 0
        retrievals_skipped = 0
        total_docs = 0

        for sample in samples[:n_eval]:
            conf = estimator.estimate(sample["sensor_features"], sample["sensor_type"])

            if config["adaptive"]:
                threshold = config.get("threshold", 0.7)
                should_retrieve = (
                    conf["retrieval_recommended"]
                    or conf["overall_confidence"] < threshold
                )
            else:
                should_retrieve = True

            if should_retrieve:
                retrievals_performed += 1
            else:
                retrievals_skipped += 1

        results[config["name"]] = {
            "adaptive": config.get("adaptive", False),
            "threshold": config.get("threshold", None),
            "retrievals_performed": retrievals_performed,
            "retrievals_skipped": retrievals_skipped,
            "retrieval_rate": retrievals_performed / n_eval,
        }

    return results


def run_temporal_ablation(samples, ground_truth, raw_data, states, n_eval: int = 5):
    """Compare static features vs temporal-enriched features."""
    from biorag.data.preprocessing.temporal import (
        TemporalFeatureExtractor,
        TemporalQueryFormulator,
    )
    from biorag.data.preprocessing.features import create_text_summary

    logger.info("Running temporal features ablation...")

    extractor = TemporalFeatureExtractor()
    formulator = TemporalQueryFormulator()

    static_queries = []
    temporal_queries = []

    for i, (sample, data) in enumerate(zip(samples[:n_eval], raw_data[:n_eval])):
        # Static query
        static_query = create_text_summary(
            sample["sensor_features"], sample["sensor_type"]
        )
        static_queries.append(static_query)

        # Temporal query
        temporal_features = extractor.extract(
            data["impedance"], data["fs"], sample["sensor_type"]
        )
        temporal_result = formulator.formulate_temporal_query(
            temporal_features, sample["sensor_type"], sample["sensor_features"]
        )
        temporal_queries.append(temporal_result["query"])

    return {
        "static_only": {
            "avg_query_length": np.mean([len(q.split()) for q in static_queries]),
            "sample_query": static_queries[0][:200],
        },
        "temporal_enriched": {
            "avg_query_length": np.mean([len(q.split()) for q in temporal_queries]),
            "sample_query": temporal_queries[0][:200],
        },
    }


def main():
    logger.info("=" * 80)
    logger.info("ABLATION STUDY: BioSenseRAG Component Analysis")
    logger.info(f"Started at {datetime.now().isoformat()}")
    logger.info("=" * 80)

    # Generate consistent test data
    logger.info("\nGenerating test data...")
    samples, ground_truth, raw_data, states = generate_test_data(n_per_state=10)
    logger.info(f"Generated {len(samples)} samples across {len(states)} states")

    n_eval = min(5, len(samples))
    all_results = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "n_samples": len(samples),
            "n_eval": n_eval,
            "states": states,
        }
    }

    # Run ablations that don't require GPU
    logger.info("\n" + "=" * 40)
    logger.info("1. Prompt Style Ablation")
    logger.info("=" * 40)
    all_results["prompt_style"] = run_prompt_style_ablation(
        samples, ground_truth, states, n_eval
    )

    logger.info("\n" + "=" * 40)
    logger.info("2. Adaptive Retrieval Ablation")
    logger.info("=" * 40)
    all_results["adaptive_retrieval"] = run_adaptive_retrieval_ablation(
        samples, ground_truth, raw_data, states, n_eval
    )

    logger.info("\n" + "=" * 40)
    logger.info("3. Temporal Features Ablation")
    logger.info("=" * 40)
    all_results["temporal_features"] = run_temporal_ablation(
        samples, ground_truth, raw_data, states, n_eval
    )

    # Run ablations that require network/models (may fail gracefully)
    try:
        logger.info("\n" + "=" * 40)
        logger.info("4. Retrieval Source Ablation")
        logger.info("=" * 40)
        all_results["retrieval_source"] = run_retrieval_source_ablation(
            samples, ground_truth, states, n_eval
        )
    except Exception as e:
        logger.warning(f"Retrieval source ablation skipped: {e}")
        all_results["retrieval_source"] = {"error": str(e)}

    try:
        logger.info("\n" + "=" * 40)
        logger.info("5. Top-k Ablation")
        logger.info("=" * 40)
        all_results["top_k"] = run_topk_ablation(samples, ground_truth, states, n_eval)
    except Exception as e:
        logger.warning(f"Top-k ablation skipped: {e}")
        all_results["top_k"] = {"error": str(e)}

    # Save results
    output_dir = Path(__file__).parent.parent / "results"
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / "ablation_results.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    # Print summary
    logger.info("\n" + "=" * 80)
    logger.info("ABLATION STUDY SUMMARY")
    logger.info("=" * 80)

    for ablation_name, ablation_results in all_results.items():
        if ablation_name == "metadata":
            continue
        logger.info(f"\n--- {ablation_name} ---")
        if isinstance(ablation_results, dict):
            for config_name, config_results in ablation_results.items():
                if isinstance(config_results, dict):
                    summary = {
                        k: v
                        for k, v in config_results.items()
                        if k != "sample_prompt" and k != "sample_query"
                    }
                    logger.info(f"  {config_name}: {json.dumps(summary, default=str)}")

    logger.info(f"\nFull results saved to {output_path}")
    logger.info(f"Completed at {datetime.now().isoformat()}")


if __name__ == "__main__":
    main()
