# BioSenseRAG

**Knowledge-Augmented LLM Framework for Non-Invasive Sensor-Based Health Monitoring**

Master's Thesis Project: Enhancing Large Language Models with Biomedical Knowledge for physiological state assessment using sensor data.

## Overview

BioSenseRAG integrates non-invasive biomedical sensor measurements (ECG, PPG, impedance, temperature) with retrieved knowledge from PubMed and UMLS to improve LLM-based health reasoning. The framework combines:

- **Sensor Data Processing**: PhysioNet datasets (MIT-BIH, MIMIC-III) + simulated physiological signals
- **Adaptive Knowledge Retrieval**: Confidence-gated retrieval with hierarchical UMLS-guided queries
- **Cross-Modal Sensor Encoding**: CNN+Attention encoder aligned to BioClinicalBERT embedding space
- **Temporal Reasoning**: Time-aware feature extraction capturing signal dynamics and state transitions
- **LLM Reasoning**: LLaMA-3 or Mistral-7B with structured prompts + LoRA fine-tuning support
- **Comprehensive Evaluation**: NLI-based faithfulness checking, clinical accuracy scoring, reasoning quality assessment

## Novel Contributions

1. **Adaptive Retrieval with Confidence Gating** — Estimates sensor reading confidence against clinical reference ranges; only retrieves when readings are ambiguous or abnormal, reducing noise from irrelevant documents.

2. **Hierarchical Query Formulation** — Grounds sensor features in UMLS concepts first, then uses concept relationships to build targeted PubMed queries, producing more clinically relevant retrievals than flat text queries.

3. **Cross-Modal Sensor Encoder** — 1D CNN + temporal attention network that maps raw sensor signals directly to BioClinicalBERT's embedding space via contrastive learning, enabling true signal-level retrieval.

4. **Temporal Reasoning** — Extracts signal dynamics (trends, change points, stationarity, periodicity, anomalies) and generates temporally-aware retrieval queries that capture physiological state _transitions_, not just static snapshots.

5. **NLI-based Faithfulness Evaluation** — Uses cross-encoder NLI models to verify whether LLM claims are entailed by retrieved evidence, replacing simplistic word-overlap hallucination scores.

6. **LoRA Fine-Tuning** — Domain-specific adapter training on synthetic sensor-interpretation data, addressing the limitation of off-the-shelf LLMs lacking biomedical sensor knowledge.

## Architecture

```
biorag/
├── data/                          # Data loaders & preprocessing
│   ├── loaders/
│   │   ├── physionet_loader.py    # PhysioNet ECG/PPG loaders
│   │   └── synthetic_loader.py    # Synthetic impedance/temperature generators
│   └── preprocessing/
│       ├── ecg_preprocessor.py    # ECG filtering, normalization, R-peak detection
│       ├── features.py            # Feature extraction (ECG, PPG, impedance)
│       ├── temporal.py            # Temporal dynamics extraction & query formulation
│       └── sensor_encoder.py      # Cross-modal CNN+Attention encoder
├── retrieval/                     # Knowledge retrieval module
│   ├── pubmed_client.py           # PubMed E-utilities API client
│   ├── umls_client.py             # UMLS REST API client
│   ├── retriever.py               # BioClinicalBERT embeddings + FAISS retrieval
│   └── adaptive_retriever.py      # Confidence-gated adaptive retrieval
├── llm/                           # LLM integration
│   ├── pipeline.py                # End-to-end RAG reasoning pipeline
│   ├── prompts.py                 # Structured prompt templates (6 styles)
│   └── finetuning.py              # LoRA fine-tuning with PEFT
└── evaluation/                    # Evaluation framework
    ├── metrics.py                 # Classification metrics, basic hallucination
    ├── hallucination.py           # NLI faithfulness, citation accuracy, clinical scoring
    └── reasoning.py               # Reasoning quality (structure, depth, coherence)

experiments/
├── run_baseline.py                # Sensor-only (no retrieval)
├── run_baseline_plus.py           # Sensor + generic medical context
├── run_proposed.py                # Sensor + dynamic RAG (PubMed + UMLS)
└── ablation_study.py              # Systematic component ablation

configs/
├── model_config.yaml              # LLM parameters
└── retrieval_config.yaml          # Retrieval settings
```

## Installation

```bash
pip install -e .
pip install -e .[dev]        # Development tools
pip install -e .[finetune]   # LoRA fine-tuning (peft, datasets)
```

## Usage

### 1. Data Preparation

```python
from biorag.data.loaders import PhysioNetECGLoader

loader = PhysioNetECGLoader(dataset='mitdb')
data = loader.load(record='100', duration=60)
```

### 2. Temporal Feature Extraction

```python
from biorag.data import TemporalFeatureExtractor

extractor = TemporalFeatureExtractor()
temporal = extractor.extract(data['signal'][:, 0], fs=360.0, sensor_type='ecg')
print(temporal['narrative'])  # Human-readable temporal description
print(temporal['trend']['trend_type'])  # 'stable', 'increasing', 'decreasing'
```

### 3. Adaptive Knowledge Retrieval

```python
from biorag.retrieval import AdaptiveRetriever, BiomedicalRetriever, PubMedClient

pubmed = PubMedClient(email="your-email@example.com")
base_retriever = BiomedicalRetriever(pubmed_client=pubmed)
adaptive = AdaptiveRetriever(base_retriever, confidence_threshold=0.7)

result = adaptive.retrieve(sensor_features=features, sensor_type='ecg')
print(f"Retrieval performed: {result['retrieval_performed']}")
print(f"Confidence: {result['confidence']['overall_confidence']:.2f}")
```

### 4. LLM Reasoning

```python
from biorag.llm import BioRAGPipeline

pipeline = BioRAGPipeline(model='mistral-7b-instruct', quantization='4bit')
result = pipeline.reason(sensor_data=data, context=context)
```

### 5. NLI-based Evaluation

```python
from biorag.evaluation import NLIFaithfulnessChecker, ReasoningQualityScorer

# Faithfulness check
checker = NLIFaithfulnessChecker()
faith = checker.check_faithfulness(result['response'], result['retrieved_docs'])
print(f"Faithfulness: {faith['faithfulness_score']:.2f}")
print(f"Contradictions: {faith['contradiction_score']:.2f}")

# Reasoning quality
scorer = ReasoningQualityScorer()
quality = scorer.score(result['response'], result['retrieved_docs'], features, 'ecg')
print(f"Overall quality: {quality['overall_score']:.2f}")
print(f"Depth: {quality['reasoning_depth']['depth_level']}")
```

### 6. LoRA Fine-Tuning

```python
from biorag.llm import BioSenseLoRATrainer, TrainingDataGenerator

# Generate training data
gen = TrainingDataGenerator(seed=42)
data = gen.generate_training_data(n_samples_per_state=50)

# Train
trainer = BioSenseLoRATrainer(model_name="mistralai/Mistral-7B-Instruct-v0.2")
result = trainer.train(data)
print(f"Adapter saved to: {result['adapter_path']}")
```

## Experiments

Four experimental conditions:

1. **Baseline**: Sensor-only input (no retrieval)
2. **Baseline+**: Sensor + generic medical context
3. **Proposed**: Sensor + dynamic retrieved knowledge (PubMed + UMLS)
4. **Ablation**: Systematic component analysis

```bash
python experiments/run_baseline.py
python experiments/run_baseline_plus.py
python experiments/run_proposed.py
python experiments/ablation_study.py
```

### Ablation Study Dimensions

- Retrieval source: PubMed-only vs UMLS-only vs combined
- Top-k: 1, 3, 5, 10
- Similarity threshold: 0.3, 0.5, 0.7
- Prompt style: sensor_first, knowledge_first, mixed
- Embedding model: BioClinicalBERT vs PubMedBERT vs generic SBERT
- Adaptive retrieval: always-retrieve vs confidence-gated
- Temporal features: static-only vs temporal-enriched

## Datasets

### PhysioNet (Real-world)

- **MIT-BIH Arrhythmia Database**: ECG recordings
- **MIMIC-III Waveforms**: Multi-parameter ICU data
- **BIDMC**: PPG and impedance signals

### Simulated

- Python-based impedance models (hydration states)
- Temperature variation generators (stress, fatigue)

## Citation

```bibtex
@mastersthesis{biosenserag2026,
  title={Enhancing Large Language Models with Biomedical Knowledge for Non-Invasive Sensor-Based Health Monitoring},
  author={Serah},
  year={2026},
  school={University}
}
```

## License

MIT License - Open Source for Research
