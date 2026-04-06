"""
Cross-Modal Sensor Encoder for Joint Signal-Text Embedding

Novel contribution: Instead of converting sensor data to text and then embedding,
this module learns a direct mapping from raw sensor signals to the same embedding
space as BioClinicalBERT. This enables true cross-modal retrieval where sensor
patterns (not just extracted statistics) drive knowledge retrieval.

Architecture:
    Raw Signal → 1D CNN → Temporal Attention → Projection → BioClinicalBERT space

The projection layer is trained with contrastive learning to align sensor
embeddings with text embeddings of their clinical descriptions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TemporalConvBlock(nn.Module):
    """1D convolutional block with residual connection for sensor signals."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)

        # Residual connection
        self.residual = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        x = self.bn2(self.conv2(x))
        x = self.relu(x + residual)
        return x


class TemporalAttention(nn.Module):
    """Self-attention over temporal dimension to capture long-range signal patterns."""

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, batch_first=True, dropout=0.1
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, time) → (batch, time, channels)
        x = x.permute(0, 2, 1)
        attended, _ = self.attention(x, x, x)
        x = self.norm(x + attended)
        # Global average pooling over time
        x = x.mean(dim=1)  # (batch, channels)
        return x


class SensorEncoder(nn.Module):
    """
    Encodes raw sensor signals into embeddings aligned with BioClinicalBERT space.

    Supports multiple sensor types (ECG, PPG, impedance) with shared
    convolutional backbone and sensor-specific input layers.
    """

    def __init__(
        self,
        embedding_dim: int = 768,  # Match BioClinicalBERT
        conv_channels: List[int] = None,
        n_attention_heads: int = 4,
        max_signal_length: int = 36000,  # 100 Hz * 360 seconds
    ):
        """
        Args:
            embedding_dim: Output embedding dimension (768 for BioClinicalBERT)
            conv_channels: Channel sizes for conv blocks
            n_attention_heads: Number of attention heads
            max_signal_length: Maximum input signal length
        """
        super().__init__()

        if conv_channels is None:
            conv_channels = [32, 64, 128, 256]

        self.embedding_dim = embedding_dim
        self.max_signal_length = max_signal_length

        # Sensor-specific input projections (1 channel each)
        self.input_projections = nn.ModuleDict(
            {
                "ecg": nn.Conv1d(1, conv_channels[0], kernel_size=1),
                "ppg": nn.Conv1d(1, conv_channels[0], kernel_size=1),
                "impedance": nn.Conv1d(
                    2, conv_channels[0], kernel_size=1
                ),  # impedance + temperature
            }
        )

        # Shared convolutional backbone
        self.conv_blocks = nn.ModuleList()
        for i in range(len(conv_channels) - 1):
            self.conv_blocks.append(
                TemporalConvBlock(conv_channels[i], conv_channels[i + 1])
            )

        # Adaptive pooling to fixed size before attention
        self.adaptive_pool = nn.AdaptiveAvgPool1d(256)

        # Temporal attention
        self.temporal_attention = TemporalAttention(
            d_model=conv_channels[-1], n_heads=n_attention_heads
        )

        # Projection to embedding space
        self.projection = nn.Sequential(
            nn.Linear(conv_channels[-1], embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, signal: torch.Tensor, sensor_type: str) -> torch.Tensor:
        """
        Encode sensor signal to embedding.

        Args:
            signal: (batch, channels, time) tensor
            sensor_type: 'ecg', 'ppg', or 'impedance'

        Returns:
            (batch, embedding_dim) tensor
        """
        # Input projection
        if sensor_type not in self.input_projections:
            raise ValueError(f"Unknown sensor type: {sensor_type}")

        x = self.input_projections[sensor_type](signal)

        # Convolutional backbone
        for conv_block in self.conv_blocks:
            x = conv_block(x)

        # Adaptive pooling to fixed temporal size
        x = self.adaptive_pool(x)

        # Temporal attention + pooling
        x = self.temporal_attention(x)

        # Project to embedding space
        embedding = self.projection(x)

        # L2 normalize for cosine similarity
        embedding = F.normalize(embedding, p=2, dim=-1)

        return embedding

    def encode_numpy(
        self, signal: np.ndarray, sensor_type: str, device: str = "cuda"
    ) -> np.ndarray:
        """
        Convenience method to encode numpy arrays.

        Args:
            signal: numpy array (time,) or (channels, time)
            sensor_type: Sensor type
            device: Device for inference

        Returns:
            Embedding as numpy array
        """
        self.eval()

        # Handle shapes
        if signal.ndim == 1:
            signal = signal[np.newaxis, np.newaxis, :]  # (1, 1, time)
        elif signal.ndim == 2:
            signal = signal[np.newaxis, :, :]  # (1, channels, time)

        # Truncate if needed
        if signal.shape[-1] > self.max_signal_length:
            signal = signal[:, :, : self.max_signal_length]

        tensor = torch.FloatTensor(signal).to(device)

        with torch.no_grad():
            embedding = self.forward(tensor, sensor_type)

        return embedding.cpu().numpy()


class ContrastiveLoss(nn.Module):
    """
    InfoNCE contrastive loss for aligning sensor and text embeddings.

    Pulls together (sensor, matching_text) pairs and pushes apart
    (sensor, non_matching_text) pairs in the shared embedding space.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self, sensor_embeddings: torch.Tensor, text_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            sensor_embeddings: (batch, dim) sensor embeddings
            text_embeddings: (batch, dim) matching text embeddings

        Returns:
            Contrastive loss scalar
        """
        # Normalize
        sensor_embeddings = F.normalize(sensor_embeddings, p=2, dim=-1)
        text_embeddings = F.normalize(text_embeddings, p=2, dim=-1)

        # Compute similarity matrix
        logits = torch.matmul(sensor_embeddings, text_embeddings.T) / self.temperature

        # Labels: diagonal entries are positive pairs
        batch_size = sensor_embeddings.shape[0]
        labels = torch.arange(batch_size, device=sensor_embeddings.device)

        # Symmetric loss
        loss_s2t = F.cross_entropy(logits, labels)
        loss_t2s = F.cross_entropy(logits.T, labels)

        return (loss_s2t + loss_t2s) / 2


class CrossModalFusion(nn.Module):
    """
    Fuses sensor embeddings with text embeddings for enhanced retrieval.

    Three fusion strategies:
    1. Concatenation: [sensor_emb; text_emb] → linear → fused_emb
    2. Gated: learned gate controls contribution of each modality
    3. Attention: cross-attention between sensor and text representations
    """

    def __init__(self, embedding_dim: int = 768, fusion_type: str = "gated"):
        super().__init__()
        self.fusion_type = fusion_type
        self.embedding_dim = embedding_dim

        if fusion_type == "concatenation":
            self.fusion = nn.Sequential(
                nn.Linear(embedding_dim * 2, embedding_dim),
                nn.LayerNorm(embedding_dim),
                nn.ReLU(),
            )
        elif fusion_type == "gated":
            self.gate = nn.Sequential(
                nn.Linear(embedding_dim * 2, embedding_dim),
                nn.Sigmoid(),
            )
            self.transform = nn.Linear(embedding_dim, embedding_dim)
        elif fusion_type == "attention":
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=embedding_dim,
                num_heads=8,
                batch_first=True,
            )
            self.norm = nn.LayerNorm(embedding_dim)

    def forward(
        self, sensor_embedding: torch.Tensor, text_embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        Fuse sensor and text embeddings.

        Args:
            sensor_embedding: (batch, dim) from SensorEncoder
            text_embedding: (batch, dim) from BioClinicalBERT

        Returns:
            (batch, dim) fused embedding
        """
        if self.fusion_type == "concatenation":
            combined = torch.cat([sensor_embedding, text_embedding], dim=-1)
            fused = self.fusion(combined)

        elif self.fusion_type == "gated":
            combined = torch.cat([sensor_embedding, text_embedding], dim=-1)
            gate = self.gate(combined)
            fused = gate * sensor_embedding + (1 - gate) * text_embedding
            fused = self.transform(fused)

        elif self.fusion_type == "attention":
            # Treat as sequence of 2 tokens
            seq = torch.stack(
                [sensor_embedding, text_embedding], dim=1
            )  # (batch, 2, dim)
            attended, _ = self.cross_attention(seq, seq, seq)
            fused = self.norm(seq + attended).mean(dim=1)  # (batch, dim)

        return F.normalize(fused, p=2, dim=-1)


class SensorEncoderTrainer:
    """
    Training loop for the sensor encoder with contrastive alignment.
    Uses synthetic sensor data paired with clinical text descriptions.
    """

    def __init__(
        self,
        sensor_encoder: SensorEncoder,
        text_encoder,  # BioClinicalBERT SentenceTransformer
        fusion: Optional[CrossModalFusion] = None,
        learning_rate: float = 1e-4,
        temperature: float = 0.07,
        device: str = "cuda",
    ):
        self.sensor_encoder = sensor_encoder.to(device)
        self.text_encoder = text_encoder
        self.fusion = fusion.to(device) if fusion else None
        self.device = device
        self.contrastive_loss = ContrastiveLoss(temperature=temperature)

        params = list(sensor_encoder.parameters())
        if fusion:
            params += list(fusion.parameters())

        self.optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.01)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=100
        )

    def create_training_pairs(self, n_pairs: int = 1000) -> List[Dict]:
        """
        Create (sensor_signal, clinical_text) training pairs
        using synthetic data generators.
        """
        from biorag.data.loaders.synthetic_loader import SyntheticImpedanceGenerator

        generator = SyntheticImpedanceGenerator(fs=100.0, seed=42)
        pairs = []

        states = list(generator.PHYSIOLOGICAL_STATES.keys())

        for i in range(n_pairs):
            state = states[i % len(states)]
            data = generator.generate(state, duration=60.0)

            # Combine impedance and temperature as 2-channel signal
            signal = np.stack([data["impedance"], data["temperature"]])

            # Clinical text description
            phys_state = generator.PHYSIOLOGICAL_STATES[state]
            text = (
                f"{phys_state.description}. "
                f"Mean impedance approximately {phys_state.impedance_mean:.0f} Ohms "
                f"with temperature around {phys_state.temperature_mean:.1f} degrees Celsius. "
                f"This pattern is consistent with {phys_state.name.lower()} state."
            )

            pairs.append(
                {
                    "signal": signal,
                    "text": text,
                    "sensor_type": "impedance",
                    "label": state,
                }
            )

        return pairs

    def train_epoch(self, training_pairs: List[Dict], batch_size: int = 32) -> float:
        """Train for one epoch. Returns average loss."""
        self.sensor_encoder.train()
        if self.fusion:
            self.fusion.train()

        total_loss = 0.0
        n_batches = 0

        # Shuffle
        indices = np.random.permutation(len(training_pairs))

        for i in range(0, len(indices), batch_size):
            batch_indices = indices[i : i + batch_size]
            batch = [training_pairs[j] for j in batch_indices]

            if len(batch) < 2:
                continue

            # Prepare sensor batch
            signals = []
            texts = []
            for pair in batch:
                sig = pair["signal"]
                if sig.ndim == 1:
                    sig = sig[np.newaxis, :]
                signals.append(sig)
                texts.append(pair["text"])

            # Pad signals to same length
            max_len = max(s.shape[-1] for s in signals)
            padded = np.zeros((len(signals), signals[0].shape[0], max_len))
            for j, sig in enumerate(signals):
                padded[j, :, : sig.shape[-1]] = sig

            signal_tensor = torch.FloatTensor(padded).to(self.device)

            # Get sensor embeddings
            sensor_embs = self.sensor_encoder(signal_tensor, batch[0]["sensor_type"])

            # Get text embeddings (frozen)
            with torch.no_grad():
                text_embs = self.text_encoder.encode(
                    texts, convert_to_tensor=True, device=self.device
                )
                text_embs = F.normalize(text_embs, p=2, dim=-1)

            # Compute loss
            loss = self.contrastive_loss(sensor_embs, text_embs)

            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.sensor_encoder.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        self.scheduler.step()

        return total_loss / max(n_batches, 1)

    def train(
        self, n_epochs: int = 50, n_pairs: int = 1000, batch_size: int = 32
    ) -> List[float]:
        """Full training loop."""
        logger.info(f"Creating {n_pairs} training pairs...")
        pairs = self.create_training_pairs(n_pairs)

        logger.info(f"Training sensor encoder for {n_epochs} epochs...")
        losses = []

        for epoch in range(n_epochs):
            loss = self.train_epoch(pairs, batch_size)
            losses.append(loss)

            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{n_epochs} | Loss: {loss:.4f}")

        logger.info(f"Training complete. Final loss: {losses[-1]:.4f}")
        return losses
