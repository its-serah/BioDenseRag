"""
End-to-end RAG pipeline for biomedical sensor reasoning
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from typing import Dict, List, Optional
import logging
import yaml
from pathlib import Path

from biorag.retrieval import BiomedicalRetriever
from biorag.llm.prompts import build_prompt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BioRAGPipeline:
    """
    Complete RAG pipeline: sensor data → retrieval → prompt → LLM → response
    """
    
    def __init__(
        self,
        model_name: str = "mistralai/Mistral-7B-Instruct-v0.2",
        retriever: Optional[BiomedicalRetriever] = None,
        quantization: Optional[str] = "4bit",
        device_map: str = "auto",
        config_path: Optional[str] = None
    ):
        """
        Args:
            model_name: HuggingFace model name
            retriever: Biomedical retriever instance
            quantization: '4bit', '8bit', or None
            device_map: Device map for model loading
            config_path: Path to config YAML (optional)
        """
        self.model_name = model_name
        self.retriever = retriever
        
        # Load config if provided
        if config_path:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                model_config = config.get('model', {})
                self.model_name = model_config.get('name', model_name)
                quantization = model_config.get('quantization', quantization)
                self.gen_config = config.get('generation', {})
                self.prompt_config = config.get('prompt', {})
        else:
            self.gen_config = {
                'max_new_tokens': 512,
                'temperature': 0.7,
                'top_p': 0.9,
                'do_sample': True
            }
            self.prompt_config = {'style': 'mixed'}
        
        # Load model and tokenizer
        logger.info(f"Loading model: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        if quantization == "4bit":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=bnb_config,
                device_map=device_map,
                trust_remote_code=True
            )
        elif quantization == "8bit":
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                load_in_8bit=True,
                device_map=device_map,
                trust_remote_code=True
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16,
                device_map=device_map,
                trust_remote_code=True
            )
        
        self.model.eval()
        logger.info("Model loaded successfully")
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> str:
        """
        Generate text from prompt
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            **kwargs: Additional generation parameters
        
        Returns:
            Generated text
        """
        # Override defaults with provided kwargs
        gen_params = self.gen_config.copy()
        if max_new_tokens:
            gen_params['max_new_tokens'] = max_new_tokens
        if temperature:
            gen_params['temperature'] = temperature
        gen_params.update(kwargs)
        
        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                **gen_params,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the new tokens (remove prompt)
        response = generated_text[len(prompt):].strip()
        return response
    
    def reason(
        self,
        sensor_features: Dict,
        sensor_type: str,
        question: str = "What physiological state do these readings indicate? Provide a detailed analysis.",
        use_retrieval: bool = True,
        prompt_style: Optional[str] = None
    ) -> Dict:
        """
        Complete reasoning pipeline
        
        Args:
            sensor_features: Extracted sensor features
            sensor_type: Type of sensor ('ecg', 'ppg', 'impedance')
            question: Reasoning task/question
            use_retrieval: Whether to retrieve knowledge
            prompt_style: Prompt style override
        
        Returns:
            Dict with response, prompt, and retrieved docs
        """
        # Retrieval
        retrieved_docs = []
        if use_retrieval and self.retriever:
            logger.info("Retrieving biomedical knowledge...")
            retrieved_docs = self.retriever.retrieve(
                sensor_features,
                sensor_type,
                rebuild_kb=True
            )
            logger.info(f"Retrieved {len(retrieved_docs)} documents")
        
        # Build prompt
        style = prompt_style or self.prompt_config.get('style', 'mixed')
        if not use_retrieval:
            style = 'baseline'
        
        prompt = build_prompt(
            sensor_features,
            sensor_type,
            retrieved_docs,
            question,
            style=style
        )
        
        logger.info(f"Generating response with style: {style}")
        
        # Generate
        response = self.generate(prompt)
        
        return {
            'response': response,
            'prompt': prompt,
            'retrieved_docs': retrieved_docs,
            'sensor_features': sensor_features,
            'sensor_type': sensor_type,
            'style': style
        }
    
    def batch_reason(
        self,
        samples: List[Dict],
        use_retrieval: bool = True
    ) -> List[Dict]:
        """
        Reason over multiple samples
        
        Args:
            samples: List of dicts with 'sensor_features' and 'sensor_type'
            use_retrieval: Use retrieval for all samples
        
        Returns:
            List of reasoning results
        """
        results = []
        for i, sample in enumerate(samples):
            logger.info(f"Processing sample {i+1}/{len(samples)}")
            result = self.reason(
                sensor_features=sample['sensor_features'],
                sensor_type=sample['sensor_type'],
                question=sample.get('question', "What physiological state do these readings indicate?"),
                use_retrieval=use_retrieval
            )
            result['sample_id'] = i
            results.append(result)
        
        return results
