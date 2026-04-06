"""
LoRA Fine-Tuning for Biomedical Sensor Interpretation

Novel contribution: Fine-tunes the base LLM with a LoRA adapter specifically
for biomedical sensor interpretation tasks. Uses synthetic training data
generated from known sensor-state mappings, with both classification and
explanation objectives.

This addresses the limitation of using off-the-shelf LLMs that lack
domain-specific knowledge about sensor data interpretation.
"""

import torch
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LoRAConfig:
    """Configuration for LoRA fine-tuning."""

    r: int = 16  # LoRA rank
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "v_proj",
            "k_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class TrainingConfig:
    """Configuration for the training loop."""

    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_seq_length: int = 1024
    logging_steps: int = 10
    save_steps: int = 100
    output_dir: str = "checkpoints/biosenserag-lora"
    fp16: bool = True


class TrainingDataGenerator:
    """
    Generates training data for LoRA fine-tuning using synthetic sensor data
    paired with expert-crafted responses.
    """

    # Expert response templates for each state
    EXPERT_RESPONSES = {
        "impedance": {
            "normal_hydration": {
                "classification": "Normal Hydration",
                "explanation": (
                    "The bioimpedance readings indicate a well-hydrated state. "
                    "The mean impedance of {mean_impedance:.0f} Ohms falls within the normal "
                    "range (400-550 Ohms) for healthy adults, suggesting adequate tissue water content. "
                    "The temperature of {mean_temperature:.1f}°C is within normal physiological range. "
                    "The impedance variability (CV: {impedance_cv:.3f}) indicates stable hydration levels. "
                    "No intervention is needed; recommend maintaining current fluid intake."
                ),
            },
            "dehydrated": {
                "classification": "Dehydrated",
                "explanation": (
                    "The bioimpedance data suggests a dehydrated state requiring attention. "
                    "The elevated mean impedance of {mean_impedance:.0f} Ohms exceeds the normal range, "
                    "consistent with reduced tissue water content and increased resistance to electrical "
                    "current flow. The slightly elevated temperature of {mean_temperature:.1f}°C may "
                    "reflect the thermoregulatory impact of dehydration. "
                    "The impedance trend of {impedance_trend:.2f} Ohms/s provides additional context "
                    "about the progression. Recommend increased fluid intake and continued monitoring."
                ),
            },
            "overhydrated": {
                "classification": "Overhydrated",
                "explanation": (
                    "The bioimpedance measurements indicate possible overhydration or fluid retention. "
                    "The low mean impedance of {mean_impedance:.0f} Ohms (below 400 Ohms) suggests "
                    "excess tissue fluid, which decreases electrical resistance. "
                    "The temperature of {mean_temperature:.1f}°C is within normal range. "
                    "This pattern may be seen in conditions involving fluid retention such as "
                    "heart failure, renal dysfunction, or excessive fluid intake. "
                    "Recommend clinical evaluation of fluid balance and potential underlying causes."
                ),
            },
            "high_fat": {
                "classification": "High Body Fat Composition",
                "explanation": (
                    "The impedance profile suggests elevated body fat composition. "
                    "The mean impedance of {mean_impedance:.0f} Ohms is moderately elevated, "
                    "which is consistent with higher adipose tissue content that impedes electrical "
                    "current flow differently than lean tissue. The temperature reading of "
                    "{mean_temperature:.1f}°C is normal. "
                    "Unlike dehydration (which shows higher impedance with elevated temperature), "
                    "this pattern shows increased impedance with normal thermal regulation."
                ),
            },
            "athletic": {
                "classification": "Athletic Build",
                "explanation": (
                    "The bioimpedance profile is consistent with an athletic body composition. "
                    "The relatively low mean impedance of {mean_impedance:.0f} Ohms reflects "
                    "higher muscle mass and good hydration status, as muscle tissue has lower "
                    "electrical impedance than fat tissue due to higher water content. "
                    "The temperature of {mean_temperature:.1f}°C is normal. "
                    "This pattern is typical of well-conditioned individuals with favorable "
                    "body composition ratios."
                ),
            },
        },
    }

    def __init__(self, seed: int = 42):
        self.seed = seed

    def generate_training_data(
        self, n_samples_per_state: int = 50, sensor_type: str = "impedance"
    ) -> List[Dict]:
        """
        Generate training examples with sensor features and expert responses.

        Returns:
            List of dicts with 'input' and 'output' fields
        """
        from biorag.data.loaders.synthetic_loader import SyntheticImpedanceGenerator
        from biorag.data.preprocessing.features import (
            extract_impedance_features,
            create_text_summary,
        )

        generator = SyntheticImpedanceGenerator(fs=100.0, seed=self.seed)
        templates = self.EXPERT_RESPONSES.get(sensor_type, {})

        training_data = []

        for state, template_info in templates.items():
            for i in range(n_samples_per_state):
                # Generate synthetic data with slight seed variation
                gen = SyntheticImpedanceGenerator(fs=100.0, seed=self.seed + i)
                data = gen.generate(state, duration=60.0)

                features = extract_impedance_features(
                    data["impedance"], data["temperature"], data["fs"]
                )

                sensor_summary = create_text_summary(features, sensor_type)

                # Format expert response with actual feature values
                explanation = template_info["explanation"].format(**features)
                classification = template_info["classification"]

                # Build training prompt
                input_text = (
                    f"You are a biomedical AI assistant analyzing sensor data.\n\n"
                    f"**Sensor Readings:**\n{sensor_summary}\n\n"
                    f"**Question:** What physiological state do these readings indicate? "
                    f"Provide classification and detailed analysis.\n\n"
                    f"**Analysis:**"
                )

                output_text = (
                    f"**Classification:** {classification}\n\n"
                    f"**Detailed Analysis:**\n{explanation}"
                )

                training_data.append(
                    {
                        "input": input_text,
                        "output": output_text,
                        "state": state,
                        "sensor_type": sensor_type,
                        "features": features,
                    }
                )

        # Shuffle
        rng = np.random.RandomState(self.seed)
        rng.shuffle(training_data)

        logger.info(
            f"Generated {len(training_data)} training examples "
            f"across {len(templates)} states"
        )

        return training_data

    def save_training_data(self, training_data: List[Dict], output_path: str):
        """Save training data to JSONL format."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save as JSONL (for HuggingFace datasets compatibility)
        with open(path, "w") as f:
            for example in training_data:
                # Save only input/output for training
                record = {
                    "text": example["input"] + " " + example["output"],
                    "input": example["input"],
                    "output": example["output"],
                    "state": example["state"],
                }
                f.write(json.dumps(record) + "\n")

        logger.info(f"Saved {len(training_data)} examples to {path}")


class BioSenseLoRATrainer:
    """
    Fine-tunes an LLM with LoRA for biomedical sensor interpretation.
    """

    def __init__(
        self,
        model_name: str = "mistralai/Mistral-7B-Instruct-v0.2",
        lora_config: Optional[LoRAConfig] = None,
        training_config: Optional[TrainingConfig] = None,
    ):
        self.model_name = model_name
        self.lora_config = lora_config or LoRAConfig()
        self.training_config = training_config or TrainingConfig()
        self.model = None
        self.tokenizer = None

    def setup(self):
        """Load model and apply LoRA adapter."""
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        logger.info(f"Loading base model: {self.model_name}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model in 4-bit
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )

        # Prepare for k-bit training
        self.model = prepare_model_for_kbit_training(self.model)

        # Apply LoRA
        peft_config = LoraConfig(
            r=self.lora_config.r,
            lora_alpha=self.lora_config.lora_alpha,
            lora_dropout=self.lora_config.lora_dropout,
            target_modules=self.lora_config.target_modules,
            bias=self.lora_config.bias,
            task_type=self.lora_config.task_type,
        )

        self.model = get_peft_model(self.model, peft_config)

        trainable, total = self.model.get_nb_trainable_parameters()
        logger.info(
            f"LoRA applied: {trainable:,} trainable params "
            f"out of {total:,} total ({100 * trainable / total:.2f}%)"
        )

    def prepare_dataset(self, training_data: List[Dict]):
        """Prepare training data as a HuggingFace Dataset."""
        from datasets import Dataset

        def tokenize_fn(examples):
            texts = [ex + self.tokenizer.eos_token for ex in examples["text"]]
            tokenized = self.tokenizer(
                texts,
                truncation=True,
                max_length=self.training_config.max_seq_length,
                padding="max_length",
            )
            tokenized["labels"] = tokenized["input_ids"].copy()
            return tokenized

        dataset = Dataset.from_list(
            [{"text": d["input"] + " " + d["output"]} for d in training_data]
        )

        tokenized = dataset.map(
            tokenize_fn,
            batched=True,
            remove_columns=["text"],
        )

        return tokenized

    def train(self, training_data: List[Dict]):
        """Run LoRA fine-tuning."""
        from transformers import (
            TrainingArguments,
            Trainer,
            DataCollatorForLanguageModeling,
        )

        if self.model is None:
            self.setup()

        logger.info("Preparing dataset...")
        dataset = self.prepare_dataset(training_data)

        # Split train/eval
        split = dataset.train_test_split(test_size=0.1, seed=42)

        training_args = TrainingArguments(
            output_dir=self.training_config.output_dir,
            num_train_epochs=self.training_config.num_epochs,
            per_device_train_batch_size=self.training_config.batch_size,
            gradient_accumulation_steps=self.training_config.gradient_accumulation_steps,
            learning_rate=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay,
            warmup_ratio=self.training_config.warmup_ratio,
            logging_steps=self.training_config.logging_steps,
            save_steps=self.training_config.save_steps,
            fp16=self.training_config.fp16,
            evaluation_strategy="steps",
            eval_steps=self.training_config.save_steps,
            save_total_limit=3,
            report_to="none",
        )

        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=split["train"],
            eval_dataset=split["test"],
            data_collator=data_collator,
        )

        logger.info("Starting LoRA fine-tuning...")
        train_result = trainer.train()

        # Save adapter
        adapter_path = Path(self.training_config.output_dir) / "final_adapter"
        self.model.save_pretrained(str(adapter_path))
        self.tokenizer.save_pretrained(str(adapter_path))

        logger.info(f"Training complete. Adapter saved to {adapter_path}")
        logger.info(f"Train loss: {train_result.training_loss:.4f}")

        return {
            "training_loss": train_result.training_loss,
            "adapter_path": str(adapter_path),
            "trainable_params": self.model.get_nb_trainable_parameters()[0],
        }

    @staticmethod
    def load_adapter(model_name: str, adapter_path: str, device_map: str = "auto"):
        """
        Load a trained LoRA adapter for inference.

        Returns:
            Tuple of (model, tokenizer)
        """
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        from peft import PeftModel

        tokenizer = AutoTokenizer.from_pretrained(adapter_path)

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map=device_map,
            trust_remote_code=True,
        )

        model = PeftModel.from_pretrained(base_model, adapter_path)
        model.eval()

        logger.info(f"Loaded LoRA adapter from {adapter_path}")
        return model, tokenizer
