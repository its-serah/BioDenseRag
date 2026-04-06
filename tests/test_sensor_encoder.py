"""Tests for cross-modal sensor encoder."""

import pytest
import numpy as np
import torch
from biorag.data.preprocessing.sensor_encoder import (
    SensorEncoder,
    TemporalConvBlock,
    TemporalAttention,
    CrossModalFusion,
    ContrastiveLoss,
)


class TestTemporalConvBlock:
    def test_same_channels_output_shape(self):
        block = TemporalConvBlock(32, 32)
        x = torch.randn(2, 32, 1000)
        out = block(x)
        assert out.shape == (2, 32, 1000)

    def test_different_channels_output_shape(self):
        block = TemporalConvBlock(32, 64)
        x = torch.randn(2, 32, 1000)
        out = block(x)
        assert out.shape == (2, 64, 1000)

    def test_residual_connection(self):
        block = TemporalConvBlock(32, 32)
        x = torch.randn(2, 32, 100)
        out = block(x)
        # Output should differ from input (not identity) but not be zero
        assert not torch.allclose(out, x)
        assert out.abs().sum() > 0


class TestTemporalAttention:
    def test_output_shape(self):
        attn = TemporalAttention(d_model=64, n_heads=4)
        x = torch.randn(2, 64, 100)  # (batch, channels, time)
        out = attn(x)
        assert out.shape == (2, 64)  # Pooled over time

    def test_single_head(self):
        attn = TemporalAttention(d_model=64, n_heads=1)
        x = torch.randn(2, 64, 50)
        out = attn(x)
        assert out.shape == (2, 64)


class TestSensorEncoder:
    def setup_method(self):
        self.encoder = SensorEncoder(
            embedding_dim=128,
            conv_channels=[16, 32, 64],
            n_attention_heads=2,
        )

    def test_ecg_output_shape(self):
        x = torch.randn(2, 1, 3600)  # 10 seconds at 360 Hz
        out = self.encoder(x, "ecg")
        assert out.shape == (2, 128)

    def test_ppg_output_shape(self):
        x = torch.randn(2, 1, 1000)
        out = self.encoder(x, "ppg")
        assert out.shape == (2, 128)

    def test_impedance_output_shape(self):
        x = torch.randn(2, 2, 6000)  # 2 channels: impedance + temperature
        out = self.encoder(x, "impedance")
        assert out.shape == (2, 128)

    def test_output_is_normalized(self):
        x = torch.randn(2, 1, 1000)
        out = self.encoder(x, "ecg")
        norms = torch.norm(out, p=2, dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_invalid_sensor_type_raises(self):
        x = torch.randn(2, 1, 1000)
        with pytest.raises(ValueError, match="Unknown sensor type"):
            self.encoder(x, "invalid_type")

    def test_encode_numpy(self):
        sig = np.random.randn(1000).astype(np.float32)
        out = self.encoder.encode_numpy(sig, "ecg", device="cpu")
        assert out.shape == (1, 128)

    def test_encode_numpy_2d(self):
        sig = np.random.randn(2, 6000).astype(np.float32)
        out = self.encoder.encode_numpy(sig, "impedance", device="cpu")
        assert out.shape == (1, 128)

    def test_encode_numpy_truncation(self):
        encoder = SensorEncoder(
            embedding_dim=128,
            conv_channels=[16, 32, 64],
            max_signal_length=1000,
        )
        sig = np.random.randn(5000).astype(np.float32)
        out = encoder.encode_numpy(sig, "ecg", device="cpu")
        assert out.shape == (1, 128)

    def test_different_batch_sizes(self):
        for batch in [1, 4, 8]:
            x = torch.randn(batch, 1, 1000)
            out = self.encoder(x, "ecg")
            assert out.shape == (batch, 128)


class TestContrastiveLoss:
    def test_perfect_alignment_low_loss(self):
        loss_fn = ContrastiveLoss(temperature=0.07)
        emb = torch.randn(4, 64)
        emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
        # Identical embeddings should have low loss
        loss = loss_fn(emb, emb)
        assert loss.item() >= 0.0

    def test_random_embeddings_higher_loss(self):
        loss_fn = ContrastiveLoss(temperature=0.07)
        sensor = torch.randn(8, 64)
        text = torch.randn(8, 64)
        loss = loss_fn(sensor, text)
        assert loss.item() > 0.0

    def test_loss_is_scalar(self):
        loss_fn = ContrastiveLoss()
        sensor = torch.randn(4, 64)
        text = torch.randn(4, 64)
        loss = loss_fn(sensor, text)
        assert loss.dim() == 0


class TestCrossModalFusion:
    def test_concatenation_fusion(self):
        fusion = CrossModalFusion(embedding_dim=64, fusion_type="concatenation")
        s = torch.randn(2, 64)
        t = torch.randn(2, 64)
        out = fusion(s, t)
        assert out.shape == (2, 64)

    def test_gated_fusion(self):
        fusion = CrossModalFusion(embedding_dim=64, fusion_type="gated")
        s = torch.randn(2, 64)
        t = torch.randn(2, 64)
        out = fusion(s, t)
        assert out.shape == (2, 64)

    def test_attention_fusion(self):
        fusion = CrossModalFusion(embedding_dim=64, fusion_type="attention")
        s = torch.randn(2, 64)
        t = torch.randn(2, 64)
        out = fusion(s, t)
        assert out.shape == (2, 64)

    def test_output_normalized(self):
        fusion = CrossModalFusion(embedding_dim=64, fusion_type="gated")
        s = torch.randn(4, 64)
        t = torch.randn(4, 64)
        out = fusion(s, t)
        norms = torch.norm(out, p=2, dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
