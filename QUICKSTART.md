# BioSenseRAG Quick Start Guide

## Installation

```bash
cd biosenserag
pip install -e .
```

## Basic Usage

### 1. Generate Synthetic Sensor Data

```python
from biorag.data.loaders.synthetic_loader import SyntheticImpedanceGenerator

generator = SyntheticImpedanceGenerator(fs=100.0, seed=42)
data = generator.generate('dehydrated', duration=60.0)

print(f"Mean impedance: {data['impedance'].mean():.1f} Ω")
print(f"Mean temperature: {data['temperature'].mean():.2f} °C")
```

### 2. Load Real PhysioNet Data

```python
from biorag.data.loaders import PhysioNetECGLoader

loader = PhysioNetECGLoader(dataset='mitdb')
ecg_data = loader.load(record='100', duration=60)

print(f"Sampling frequency: {ecg_data['fs']} Hz")
print(f"Signal shape: {ecg_data['signal'].shape}")
```

### 3. Extract Features

```python
from biorag.data.preprocessing import ECGPreprocessor, extract_ecg_features

# Preprocess
preprocessor = ECGPreprocessor(fs=360.0)
processed = preprocessor.preprocess(ecg_data['signal'][:, 0])

# Detect R-peaks
r_peaks = preprocessor.detect_r_peaks(processed['signal'])

# Extract features
features = extract_ecg_features(processed['signal'], fs=360.0, r_peaks=r_peaks)
print(f"Mean heart rate: {features['mean_hr']:.1f} BPM")
```

### 4. Knowledge Retrieval

```python
from biorag.retrieval import BiomedicalRetriever, PubMedClient

# Initialize PubMed client
pubmed = PubMedClient(email="your-email@example.com", cache_dir="cache/pubmed")

# Initialize retriever
retriever = BiomedicalRetriever(pubmed_client=pubmed, top_k=5)

# Retrieve knowledge
docs = retriever.retrieve(sensor_features=features, sensor_type='ecg')

for doc in docs:
    print(f"Title: {doc['title']}")
    print(f"Similarity: {doc['similarity']:.2f}\n")
```

### 5. End-to-End RAG Pipeline

```python
from biorag.llm import BioRAGPipeline
from biorag.retrieval import BiomedicalRetriever, PubMedClient

# Initialize components
pubmed = PubMedClient(email="your-email@example.com")
retriever = BiomedicalRetriever(pubmed_client=pubmed)

# Initialize pipeline (requires GPU)
pipeline = BioRAGPipeline(
    model_name="mistralai/Mistral-7B-Instruct-v0.2",
    retriever=retriever,
    quantization="4bit"
)

# Reason about sensor data
result = pipeline.reason(
    sensor_features=features,
    sensor_type='ecg',
    question="What physiological state do these readings indicate?",
    use_retrieval=True
)

print("Response:", result['response'])
print(f"Retrieved {len(result['retrieved_docs'])} documents")
```

## Running Experiments

### Baseline (No Retrieval)
```bash
python experiments/run_baseline.py
```

### Proposed RAG Approach
```bash
# Set email for PubMed (required)
export PUBMED_EMAIL="your-email@example.com"

# Optional: Set UMLS API key
export UMLS_API_KEY="your-umls-api-key"

python experiments/run_proposed.py
```

### Demo Script
```bash
python notebooks/demo.py
```

## Configuration

Edit `configs/model_config.yaml` and `configs/retrieval_config.yaml` to adjust:

- **Model settings**: quantization, temperature, max tokens
- **Retrieval settings**: top_k, similarity threshold, embedding model
- **Prompt style**: sensor_first, knowledge_first, or mixed

## Data Sources

### PhysioNet Databases
- **MIT-BIH Arrhythmia**: ECG recordings with annotations
- **BIDMC**: PPG and respiration data
- Access via `PhysioNetECGLoader` and `PhysioNetPPGLoader`

### Synthetic Data
- **Impedance**: Models hydration states (normal, dehydrated, overhydrated)
- **Temperature**: Models stress, fever, hypothermia
- Access via `SyntheticImpedanceGenerator` and `SyntheticTemperatureGenerator`

## Evaluation

```python
from biorag.evaluation import evaluate_pipeline

# Run pipeline on test data
results = pipeline.batch_reason(test_samples)

# Evaluate
metrics = evaluate_pipeline(
    results,
    ground_truth=labels,
    categories=['normal', 'abnormal']
)

print(f"Accuracy: {metrics['classification']['accuracy']:.2f}")
print(f"Hallucination score: {metrics['hallucination']['mean']:.2f}")
```

## Requirements

- **GPU**: Recommended for LLM inference (NVIDIA GPU with 8GB+ VRAM)
- **CPU**: AVX2 support recommended for FAISS
- **RAM**: 16GB+ recommended
- **Disk**: 10GB+ for model weights and datasets

## Troubleshooting

### CUDA Out of Memory
- Use 4-bit quantization: `quantization="4bit"`
- Reduce batch size in generation config
- Use smaller model: try "google/gemma-2b-it"

### PubMed Rate Limiting
- Obtain NCBI API key: https://ncbiinsights.ncbi.nlm.nih.gov/2017/11/02/new-api-keys-for-the-e-utilities/
- Pass to `PubMedClient(api_key="your-key")`

### Missing UMLS Access
- Register at: https://uts.nlm.nih.gov/uts/signup-login
- Set environment variable: `export UMLS_API_KEY="your-key"`

## Citation

```bibtex
@mastersthesis{biosenserag2026,
  title={Enhancing Large Language Models with Biomedical Knowledge for Non-Invasive Sensor-Based Health Monitoring},
  author={Serah},
  year={2026},
  school={University}
}
```
