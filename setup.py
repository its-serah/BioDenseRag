from setuptools import setup, find_packages

setup(
    name="biorag",
    version="0.1.0",
    description="Knowledge-Augmented LLM Framework for Non-Invasive Sensor-Based Health Monitoring",
    author="Serah",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        # Core ML/DL
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "accelerate>=0.20.0",
        "bitsandbytes>=0.39.0",  # For 4-bit quantization
        # Biomedical NLP
        "sentence-transformers>=2.2.0",
        # Data & Scientific Computing
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scipy>=1.10.0",
        "scikit-learn>=1.2.0",
        "wfdb>=4.1.0",  # PhysioNet waveform database
        # Retrieval & Vector DB
        "faiss-cpu>=1.7.4",
        # API clients
        "requests>=2.31.0",
        "biopython>=1.81",  # For PubMed Entrez
        # Evaluation
        "nltk>=3.8",
        "rouge-score>=0.1.2",
        # Utilities
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.3.0",
            "jupyter>=1.0.0",
            "ipykernel>=6.23.0",
        ],
        "finetune": [
            "peft>=0.5.0",
            "datasets>=2.14.0",
        ],
    },
)
