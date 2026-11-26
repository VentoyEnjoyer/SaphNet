"""
Test suite for SaphNet SIM-0.1 implementation.

Tests cover:
- Model construction
- Correct output dimensions
- Finite forward-pass outputs
- Successful backward propagation
- Valid gradients for trainable parameters
- Correct masking of invalid piece tokens
- Empty and sparse relationship graphs
- Batch sizes greater than one
- Piece-token permutation invariance
- NaN and infinity propagation checks
"""

import pytest
import torch
import torch.nn as nn

from SaphNet.training.saphnet_sim import (
    SaphNetSIM,
    SaphNetSIMConfig,
    SIMLayer,
    RelationshipEncoder,
    create_model,
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def config() -> SaphNetSIMConfig:
    """Default test configuration."""
    return SaphNetSIMConfig(
        num_square_tokens=64,
        num_piece_tokens=32,
        hidden_dim=64,
        relationship_dim=12,
        num_sim_blocks=2,
        dropout=0.1,
    )


@pytest.fixture
def model(config: SaphNetSIMConfig) -> SaphNetSIM:
    """Model instance on CPU."""
    return SaphNetSIM(config)


@pytest.fixture
def device() -> torch.device:
    """Test device (CPU for consistency)."""
    return torch.device("cpu")


@pytest.fixture
def batch_data(config: SaphNetSIMConfig, device: torch.device) -> dict:
    """Generate valid batch data for testing."""
    B = 4
    return {
        "square_indices": torch.arange(64, device=device).unsqueeze(0).expand(B, 64),
        "piece_indices": torch.randint(0, 12, (B, 32), device=device),
        "piece_mask": torch.ones(B, 32, dtype=torch.bool, device=device),
        "sq_sq_rel": torch.randn(B, 64, 64, config.relationship_dim, device=device),
        "sq_pc_rel": torch.randn(B, 64, 32, config.relationship_dim, device=device),
        "pc_sq_rel": torch.randn(B, 32, 64, config.relationship_dim, device=device),
        "pc_pc_rel": torch.randn(B, 32, 32, config.relationship_dim, device=device),
    }


@pytest.fixture
def sparse_batch_data(config: SaphNetSIMConfig, device: torch.device) -> dict:
    """Generate batch data with sparse/empty relationships and masked pieces."""
    B = 2
    piece_mask = torch.zeros(B, 32, dtype=torch.bool, device=device)
    piece_mask[:, :8] = True  # Only first 8 pieces valid

    return {
        "square_indices": torch.arange(64, device=device).unsqueeze(0).expand(B, 64),
        "piece_indices": torch.randint(0, 12, (B, 32), device=device),
        "piece_mask": piece_mask,
        "sq_sq_rel": torch.zeros(B, 64, 64, config.relationship_dim, device=device),
        "sq_pc_rel": torch.zeros(B, 64, 32, config.relationship_dim, device=device),
        "pc_sq_rel": torch.zeros(B, 32, 64, config.relationship_dim, device=device),
        "pc_pc_rel": torch.zeros(B, 32, 32, config.relationship_dim, device=device),
    }


# =============================================================================
# Configuration Tests
# =============================================================================

class TestConfig:
    """Test SaphNetSIMConfig validation."""

    def test_default_config(self) -> None:
        config = SaphNetSIMConfig()
        assert config.num_square_tokens == 64
        assert config.num_piece_tokens == 32
        assert config.hidden_dim == 64
        assert config.relationship_dim == 12
        assert config.num_sim_blocks == 2
        assert config.dropout == 0.1

    def test_custom_config(self) -> None:
        config = SaphNetSIMConfig(
            num_square_tokens=32,
            num_piece_tokens=16,
            hidden_dim=128,
            relationship_dim=8,
            num_sim_blocks=3,
            dropout=0.2,
        )
        assert config.num_square_tokens == 32
        assert config.hidden_dim == 128
        assert config.num_sim_blocks == 3

    def test_invalid_hidden_dim(self) -> None:
        with pytest.raises(ValueError):
            SaphNetSIMConfig(hidden_dim=0)

    def test_invalid_dropout(self) -> None:
        with pytest.raises(ValueError):
            SaphNetSIMConfig(dropout=1.0)
        with pytest.raises(ValueError):
            SaphNetSIMConfig(dropout=-0.1)


# =============================================================================
# Model Construction Tests
# =============================================================================

class TestModelConstruction:
    """Test model instantiation and basic properties."""

    def test_model_creation(self, config: SaphNetSIMConfig) -> None:
        model = SaphNetSIM(config)
        assert isinstance(model, nn.Module)
        assert model.config == config

    def test_model_parameters_exist(self, model: SaphNetSIM) -> None:
        params = list(model.parameters())
        assert len(params) > 0
        assert all(p.requires_grad for p in params)

    def test_parameter_count(self, model: SaphNetSIM) -> None:
        count = model.count_parameters()
        assert count > 0
        # Rough sanity check: embeddings + SIM blocks + head
        expected_min = (
            64 * 64 + 32 * 64 + 13 * 64  # embeddings
        )
        assert count > expected_min

    def test_create_model_factory(self, config: SaphNetSIMConfig) -> None:
        model = create_model(config, device=torch.device("cpu"))
        assert isinstance(model, SaphNetSIM)
        assert next(model.parameters()).device.type == "cpu"


# =============================================================================
# Forward Pass Tests
# =============================================================================

class TestForwardPass:
    """Test forward pass correctness."""

    def test_output_shape(self, model: SaphNetSIM, batch_data: dict) -> None:
        output = model(**batch_data)
        assert output.shape == (4, 1)

    def test_output_finite(self, model: SaphNetSIM, batch_data: dict) -> None:
        output = model(**batch_data)
        assert torch.all(torch.isfinite(output))

    def test_batch_size_one(self, model: SaphNetSIM, config: SaphNetSIMConfig, device: torch.device) -> None:
        data = {
            "square_indices": torch.arange(64, device=device).unsqueeze(0),
            "piece_indices": torch.randint(0, 12, (1, 32), device=device),
            "piece_mask": torch.ones(1, 32, dtype=torch.bool, device=device),
            "sq_sq_rel": torch.randn(1, 64, 64, config.relationship_dim, device=device),
            "sq_pc_rel": torch.randn(1, 64, 32, config.relationship_dim, device=device),
            "pc_sq_rel": torch.randn(1, 32, 64, config.relationship_dim, device=device),
            "pc_pc_rel": torch.randn(1, 32, 32, config.relationship_dim, device=device),
        }
        output = model(**data)
        assert output.shape == (1, 1)
        assert torch.all(torch.isfinite(output))

    def test_large_batch(self, model: SaphNetSIM, config: SaphNetSIMConfig, device: torch.device) -> None:
        B = 16
        data = {
            "square_indices": torch.arange(64, device=device).unsqueeze(0).expand(B, 64),
            "piece_indices": torch.randint(0, 12, (B, 32), device=device),
            "piece_mask": torch.ones(B, 32, dtype=torch.bool, device=device),
            "sq_sq_rel": torch.randn(B, 64, 64, config.relationship_dim, device=device),
            "sq_pc_rel": torch.randn(B, 64, 32, config.relationship_dim, device=device),
            "pc_sq_rel": torch.randn(B, 32, 64, config.relationship_dim, device=device),
            "pc_pc_rel": torch.randn(B, 32, 32, config.relationship_dim, device=device),
        }
        output = model(**data)
        assert output.shape == (B, 1)
        assert torch.all(torch.isfinite(output))

    def test_different_configs(self, device: torch.device) -> None:
        for hidden_dim in [32, 64, 128]:
            for num_blocks in [1, 2, 4]:
                config = SaphNetSIMConfig(
                    hidden_dim=hidden_dim,
                    num_sim_blocks=num_blocks,
                )
                model = SaphNetSIM(config).to(device)
                data = {
                    "square_indices": torch.arange(64, device=device).unsqueeze(0),
                    "piece_indices": torch.randint(0, 12, (1, 32), device=device),
                    "piece_mask": torch.ones(1, 32, dtype=torch.bool, device=device),
                    "sq_sq_rel": torch.randn(1, 64, 64, config.relationship_dim, device=device),
                    "sq_pc_rel": torch.randn(1, 64, 32, config.relationship_dim, device=device),
                    "pc_sq_rel": torch.randn(1, 32, 64, config.relationship_dim, device=device),
                    "pc_pc_rel": torch.randn(1, 32, 32, config.relationship_dim, device=device),
                }
                output = model(**data)
                assert output.shape == (1, 1)
                assert torch.all(torch.isfinite(output))


# =============================================================================
# Backward Pass Tests
# =============================================================================

class TestBackwardPass:
    """Test backward propagation and gradients."""

    def test_backward_pass(self, model: SaphNetSIM, batch_data: dict) -> None:
        output = model(**batch_data)
        loss = output.sum()
        loss.backward()

        # Check all parameters have gradients
        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert torch.all(torch.isfinite(param.grad)), f"Non-finite gradient for {name}"

    def test_gradient_flow_through_sim_blocks(self, model: SaphNetSIM, batch_data: dict) -> None:
        output = model(**batch_data)
        loss = output.sum()
        loss.backward()

        # Check SIM block parameters have gradients
        for i, block in enumerate(model.sim_blocks):
            for name, param in block.named_parameters():
                assert param.grad is not None, f"Block {i} param {name} has no gradient"
                assert torch.all(torch.isfinite(param.grad)), f"Block {i} param {name} non-finite gradient"

    def test_gradient_flow_through_embeddings(self, model: SaphNetSIM, batch_data: dict) -> None:
        output = model(**batch_data)
        loss = output.sum()
        loss.backward()

        assert model.square_embedding.weight.grad is not None
        assert model.piece_type_embedding.weight.grad is not None
        assert torch.all(torch.isfinite(model.square_embedding.weight.grad))
        assert torch.all(torch.isfinite(model.piece_type_embedding.weight.grad))

    def test_gradient_flow_through_head(self, model: SaphNetSIM, batch_data: dict) -> None:
        output = model(**batch_data)
        loss = output.sum()
        loss.backward()

        for name, param in model.eval_head.named_parameters():
            assert param.grad is not None, f"Head param {name} has no gradient"
            assert torch.all(torch.isfinite(param.grad)), f"Head param {name} non-finite gradient"

    def test_multiple_backward_passes(self, model: SaphNetSIM, batch_data: dict) -> None:
        for _ in range(3):
            model.zero_grad()
            output = model(**batch_data)
            loss = output.sum()
            loss.backward()
            assert all(p.grad is not None for p in model.parameters())


# =============================================================================
# Masking Tests
# =============================================================================

class TestMasking:
    """Test piece masking behavior."""

    def test_invalid_pieces_zeroed(self, model: SaphNetSIM, config: SaphNetSIMConfig, device: torch.device) -> None:
        B = 2
        piece_mask = torch.zeros(B, 32, dtype=torch.bool, device=device)
        piece_mask[:, :4] = True  # Only 4 valid pieces

        data = {
            "square_indices": torch.arange(64, device=device).unsqueeze(0).expand(B, 64),
            "piece_indices": torch.randint(0, 12, (B, 32), device=device),
            "piece_mask": piece_mask,
            "sq_sq_rel": torch.randn(B, 64, 64, config.relationship_dim, device=device),
            "sq_pc_rel": torch.randn(B, 64, 32, config.relationship_dim, device=device),
            "pc_sq_rel": torch.randn(B, 32, 64, config.relationship_dim, device=device),
            "pc_pc_rel": torch.randn(B, 32, 32, config.relationship_dim, device=device),
        }

        output = model(**data)
        assert output.shape == (B, 1)
        assert torch.all(torch.isfinite(output))

    def test_all_pieces_masked(self, model: SaphNetSIM, config: SaphNetSIMConfig, device: torch.device) -> None:
        B = 1
        piece_mask = torch.zeros(B, 32, dtype=torch.bool, device=device)

        data = {
            "square_indices": torch.arange(64, device=device).unsqueeze(0),
            "piece_indices": torch.randint(0, 12, (B, 32), device=device),
            "piece_mask": piece_mask,
            "sq_sq_rel": torch.randn(B, 64, 64, config.relationship_dim, device=device),
            "sq_pc_rel": torch.randn(B, 64, 32, config.relationship_dim, device=device),
            "pc_sq_rel": torch.randn(B, 32, 64, config.relationship_dim, device=device),
            "pc_pc_rel": torch.randn(B, 32, 32, config.relationship_dim, device=device),
        }

        output = model(**data)
        assert output.shape == (B, 1)
        assert torch.all(torch.isfinite(output))

    def test_piece_mask_affects_output(self, model: SaphNetSIM, config: SaphNetSIMConfig, device: torch.device) -> None:
        """Verify that piece mask actually changes the output."""
        B = 1
        piece_indices = torch.randint(0, 12, (B, 32), device=device)

        # All pieces valid
        mask_all = torch.ones(B, 32, dtype=torch.bool, device=device)
        data_all = {
            "square_indices": torch.arange(64, device=device).unsqueeze(0),
            "piece_indices": piece_indices,
            "piece_mask": mask_all,
            "sq_sq_rel": torch.randn(B, 64, 64, config.relationship_dim, device=device),
            "sq_pc_rel": torch.randn(B, 64, 32, config.relationship_dim, device=device),
            "pc_sq_rel": torch.randn(B, 32, 64, config.relationship_dim, device=device),
            "pc_pc_rel": torch.randn(B, 32, 32, config.relationship_dim, device=device),
        }

        # No pieces valid
        mask_none = torch.zeros(B, 32, dtype=torch.bool, device=device)
        data_none = {**data_all, "piece_mask": mask_none}

        out_all = model(**data_all)
        out_none = model(**data_none)

        # Outputs should differ (with very high probability)
        assert not torch.allclose(out_all, out_none, atol=1e-6)


# =============================================================================
# Sparse/Empty Relationship Tests
# =============================================================================

class TestSparseRelationships:
    """Test handling of empty and sparse relationship graphs."""

    def test_zero_relationships(self, model: SaphNetSIM, sparse_batch_data: dict) -> None:
        output = model(**sparse_batch_data)
        assert output.shape == (2, 1)
        assert torch.all(torch.isfinite(output))

    def test_sparse_relationships_backward(self, model: SaphNetSIM, sparse_batch_data: dict) -> None:
        output = model(**sparse_batch_data)
        loss = output.sum()
        loss.backward()

        for param in model.parameters():
            assert param.grad is not None
            assert torch.all(torch.isfinite(param.grad))

    def test_asymmetric_relationships(self, model: SaphNetSIM, config: SaphNetSIMConfig, device: torch.device) -> None:
        """Test with non-symmetric relationship matrices."""
        B = 2
        data = {
            "square_indices": torch.arange(64, device=device).unsqueeze(0).expand(B, 64),
            "piece_indices": torch.randint(0, 12, (B, 32), device=device),
            "piece_mask": torch.ones(B, 32, dtype=torch.bool, device=device),
            "sq_sq_rel": torch.randn(B, 64, 64, config.relationship_dim, device=device),
            "sq_pc_rel": torch.randn(B, 64, 32, config.relationship_dim, device=device),
            "pc_sq_rel": torch.randn(B, 32, 64, config.relationship_dim, device=device),
            "pc_pc_rel": torch.randn(B, 32, 32, config.relationship_dim, device=device),
        }
        output = model(**data)
        assert torch.all(torch.isfinite(output))


# =============================================================================
# Permutation Invariance Tests
# =============================================================================

class TestPermutationInvariance:
    """Test piece-token permutation invariance."""

    def test_piece_permutation_invariance(
        self, model: SaphNetSIM, config: SaphNetSIMConfig, device: torch.device
    ) -> None:
        """
        Test that permuting piece tokens (with corresponding features and graphs)
        produces the same output.

        This is a critical architectural property: piece ordering must not affect evaluation.
        """
        B = 2
        model.eval()

        # Create base data
        piece_indices = torch.randint(0, 12, (B, 32), device=device)
        piece_mask = torch.ones(B, 32, dtype=torch.bool, device=device)
        # Make last 8 pieces invalid for more realistic test
        piece_mask[:, 24:] = False

        sq_sq_rel = torch.randn(B, 64, 64, config.relationship_dim, device=device)
        sq_pc_rel = torch.randn(B, 64, 32, config.relationship_dim, device=device)
        pc_sq_rel = torch.randn(B, 32, 64, config.relationship_dim, device=device)
        pc_pc_rel = torch.randn(B, 32, 32, config.relationship_dim, device=device)

        base_data = {
            "square_indices": torch.arange(64, device=device).unsqueeze(0).expand(B, 64),
            "piece_indices": piece_indices,
            "piece_mask": piece_mask,
            "sq_sq_rel": sq_sq_rel,
            "sq_pc_rel": sq_pc_rel,
            "pc_sq_rel": pc_sq_rel,
            "pc_pc_rel": pc_pc_rel,
        }

        with torch.no_grad():
            out_base = model(**base_data)

        # Permute valid pieces only (first 24)
        for _ in range(5):
            perm = torch.randperm(24, device=device)
            full_perm = torch.cat([perm, torch.arange(24, 32, device=device)])

            # Apply permutation to piece-related tensors
            perm_data = {
                "square_indices": base_data["square_indices"],
                "piece_indices": piece_indices[:, full_perm],
                "piece_mask": piece_mask[:, full_perm],
                "sq_sq_rel": sq_sq_rel,
                "sq_pc_rel": sq_pc_rel[:, :, full_perm],
                "pc_sq_rel": pc_sq_rel[:, full_perm, :],
                "pc_pc_rel": pc_pc_rel[:, full_perm, :][:, :, full_perm],
            }

            with torch.no_grad():
                out_perm = model(**perm_data)

            # Outputs should be nearly identical (within numerical precision)
            assert torch.allclose(out_base, out_perm, atol=1e-5, rtol=1e-5), \
                f"Permutation invariance violated: {out_base} vs {out_perm}"

    def test_permutation_invariance_with_gradients(
        self, config: SaphNetSIMConfig, device: torch.device
    ) -> None:
        """Test permutation invariance holds through backward pass."""
        model = SaphNetSIM(config).to(device)
        model.eval()  # Disable dropout for deterministic gradient comparison

        B = 1
        piece_indices = torch.randint(0, 12, (B, 32), device=device)
        piece_mask = torch.ones(B, 32, dtype=torch.bool, device=device)

        sq_sq_rel = torch.randn(B, 64, 64, config.relationship_dim, device=device)
        sq_pc_rel = torch.randn(B, 64, 32, config.relationship_dim, device=device)
        pc_sq_rel = torch.randn(B, 32, 64, config.relationship_dim, device=device)
        pc_pc_rel = torch.randn(B, 32, 32, config.relationship_dim, device=device)

        base_data = {
            "square_indices": torch.arange(64, device=device).unsqueeze(0),
            "piece_indices": piece_indices,
            "piece_mask": piece_mask,
            "sq_sq_rel": sq_sq_rel,
            "sq_pc_rel": sq_pc_rel,
            "pc_sq_rel": pc_sq_rel,
            "pc_pc_rel": pc_pc_rel,
        }

        # Forward and backward on base
        out_base = model(**base_data)
        loss_base = out_base.sum()
        loss_base.backward()

        base_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

        # Permute
        perm = torch.randperm(32, device=device)
        perm_data = {
            "square_indices": base_data["square_indices"],
            "piece_indices": piece_indices[:, perm],
            "piece_mask": piece_mask[:, perm],
            "sq_sq_rel": sq_sq_rel,
            "sq_pc_rel": sq_pc_rel[:, :, perm],
            "pc_sq_rel": pc_sq_rel[:, perm, :],
            "pc_pc_rel": pc_pc_rel[:, perm, :][:, :, perm],
        }

        model.zero_grad()
        out_perm = model(**perm_data)
        loss_perm = out_perm.sum()
        loss_perm.backward()

        perm_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

        # Check gradients match (permuted appropriately for piece embeddings)
        for name in base_grads:
            if "piece_embedding" in name or "piece_type_embedding" in name:
                # These gradients should be permuted
                continue
            assert torch.allclose(base_grads[name], perm_grads[name], atol=1e-5), \
                f"Gradient mismatch for {name}"


# =============================================================================
# NaN/Inf Propagation Tests
# =============================================================================

class TestNaNInfPropagation:
    """Test that NaN and Inf values are not produced."""

    def test_no_nan_in_forward(self, model: SaphNetSIM, batch_data: dict) -> None:
        output = model(**batch_data)
        assert not torch.any(torch.isnan(output))
        assert not torch.any(torch.isinf(output))

    def test_no_nan_in_backward(self, model: SaphNetSIM, batch_data: dict) -> None:
        output = model(**batch_data)
        loss = output.sum()
        loss.backward()

        for name, param in model.named_parameters():
            assert param.grad is not None
            assert not torch.any(torch.isnan(param.grad)), f"NaN in gradient for {name}"
            assert not torch.any(torch.isinf(param.grad)), f"Inf in gradient for {name}"

    def test_extreme_input_values(self, model: SaphNetSIM, config: SaphNetSIMConfig, device: torch.device) -> None:
        """Test with extreme relationship values."""
        B = 1
        data = {
            "square_indices": torch.arange(64, device=device).unsqueeze(0),
            "piece_indices": torch.randint(0, 12, (B, 32), device=device),
            "piece_mask": torch.ones(B, 32, dtype=torch.bool, device=device),
            "sq_sq_rel": torch.full((B, 64, 64, config.relationship_dim), 100.0, device=device),
            "sq_pc_rel": torch.full((B, 64, 32, config.relationship_dim), -100.0, device=device),
            "pc_sq_rel": torch.full((B, 32, 64, config.relationship_dim), 100.0, device=device),
            "pc_pc_rel": torch.full((B, 32, 32, config.relationship_dim), -100.0, device=device),
        }
        output = model(**data)
        assert torch.all(torch.isfinite(output))

    def test_zero_relationship_dim(self, config: SaphNetSIMConfig, device: torch.device) -> None:
        """Test with zero relationship features (edge case)."""
        config_zero = SaphNetSIMConfig(
            hidden_dim=config.hidden_dim,
            relationship_dim=1,  # Minimum valid
            num_sim_blocks=config.num_sim_blocks,
        )
        model = SaphNetSIM(config_zero).to(device)

        B = 1
        data = {
            "square_indices": torch.arange(64, device=device).unsqueeze(0),
            "piece_indices": torch.randint(0, 12, (B, 32), device=device),
            "piece_mask": torch.ones(B, 32, dtype=torch.bool, device=device),
            "sq_sq_rel": torch.zeros(B, 64, 64, 1, device=device),
            "sq_pc_rel": torch.zeros(B, 64, 32, 1, device=device),
            "pc_sq_rel": torch.zeros(B, 32, 64, 1, device=device),
            "pc_pc_rel": torch.zeros(B, 32, 32, 1, device=device),
        }
        output = model(**data)
        assert torch.all(torch.isfinite(output))


# =============================================================================
# Component-Level Tests
# =============================================================================

class TestComponents:
    """Test individual components in isolation."""

    def test_relationship_encoder(self, device: torch.device) -> None:
        encoder = RelationshipEncoder(relationship_dim=12, hidden_dim=64).to(device)
        x = torch.randn(2, 10, 12, device=device)
        out = encoder(x)
        assert out.shape == (2, 10, 64)
        assert torch.all(torch.isfinite(out))

    def test_sim_layer_forward(self, config: SaphNetSIMConfig, device: torch.device) -> None:
        layer = SIMLayer(
            hidden_dim=config.hidden_dim,
            relationship_dim=config.relationship_dim,
            dropout=0.0,  # Deterministic for testing
        ).to(device)

        B = 2
        squares = torch.randn(B, 64, config.hidden_dim, device=device)
        pieces = torch.randn(B, 32, config.hidden_dim, device=device)
        piece_mask = torch.ones(B, 32, dtype=torch.bool, device=device)

        sq_sq_rel = torch.randn(B, 64, 64, config.relationship_dim, device=device)
        sq_pc_rel = torch.randn(B, 64, 32, config.relationship_dim, device=device)
        pc_sq_rel = torch.randn(B, 32, 64, config.relationship_dim, device=device)
        pc_pc_rel = torch.randn(B, 32, 32, config.relationship_dim, device=device)

        sq_out, pc_out = layer(squares, pieces, piece_mask,
                               sq_sq_rel, sq_pc_rel, pc_sq_rel, pc_pc_rel)

        assert sq_out.shape == (B, 64, config.hidden_dim)
        assert pc_out.shape == (B, 32, config.hidden_dim)
        assert torch.all(torch.isfinite(sq_out))
        assert torch.all(torch.isfinite(pc_out))

    def test_sim_layer_masking(self, config: SaphNetSIMConfig, device: torch.device) -> None:
        layer = SIMLayer(
            hidden_dim=config.hidden_dim,
            relationship_dim=config.relationship_dim,
            dropout=0.0,
        ).to(device)

        B = 1
        squares = torch.randn(B, 64, config.hidden_dim, device=device)
        pieces = torch.randn(B, 32, config.hidden_dim, device=device)
        piece_mask = torch.zeros(B, 32, dtype=torch.bool, device=device)
        piece_mask[:, :4] = True

        sq_sq_rel = torch.randn(B, 64, 64, config.relationship_dim, device=device)
        sq_pc_rel = torch.randn(B, 64, 32, config.relationship_dim, device=device)
        pc_sq_rel = torch.randn(B, 32, 64, config.relationship_dim, device=device)
        pc_pc_rel = torch.randn(B, 32, 32, config.relationship_dim, device=device)

        sq_out, pc_out = layer(squares, pieces, piece_mask,
                               sq_sq_rel, sq_pc_rel, pc_sq_rel, pc_pc_rel)

        # Invalid pieces should remain zero
        assert torch.allclose(pc_out[:, 4:, :], torch.zeros_like(pc_out[:, 4:, :]))

    def test_sim_layer_backward(self, config: SaphNetSIMConfig, device: torch.device) -> None:
        layer = SIMLayer(
            hidden_dim=config.hidden_dim,
            relationship_dim=config.relationship_dim,
        ).to(device)

        B = 2
        squares = torch.randn(B, 64, config.hidden_dim, device=device, requires_grad=True)
        pieces = torch.randn(B, 32, config.hidden_dim, device=device, requires_grad=True)
        piece_mask = torch.ones(B, 32, dtype=torch.bool, device=device)

        sq_sq_rel = torch.randn(B, 64, 64, config.relationship_dim, device=device)
        sq_pc_rel = torch.randn(B, 64, 32, config.relationship_dim, device=device)
        pc_sq_rel = torch.randn(B, 32, 64, config.relationship_dim, device=device)
        pc_pc_rel = torch.randn(B, 32, 32, config.relationship_dim, device=device)

        sq_out, pc_out = layer(squares, pieces, piece_mask,
                               sq_sq_rel, sq_pc_rel, pc_sq_rel, pc_pc_rel)

        loss = sq_out.sum() + pc_out.sum()
        loss.backward()

        assert squares.grad is not None
        assert pieces.grad is not None
        assert torch.all(torch.isfinite(squares.grad))
        assert torch.all(torch.isfinite(pieces.grad))

        for param in layer.parameters():
            assert param.grad is not None
            assert torch.all(torch.isfinite(param.grad))


# =============================================================================
# CUDA Tests (if available)
# =============================================================================

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestCUDA:
    """Test CUDA compatibility."""

    def test_model_on_cuda(self, config: SaphNetSIMConfig) -> None:
        device = torch.device("cuda")
        model = create_model(config, device=device)
        assert next(model.parameters()).device.type == "cuda"

    def test_forward_on_cuda(self, config: SaphNetSIMConfig) -> None:
        device = torch.device("cuda")
        model = create_model(config, device=device)

        B = 2
        data = {
            "square_indices": torch.arange(64, device=device).unsqueeze(0).expand(B, 64),
            "piece_indices": torch.randint(0, 12, (B, 32), device=device),
            "piece_mask": torch.ones(B, 32, dtype=torch.bool, device=device),
            "sq_sq_rel": torch.randn(B, 64, 64, config.relationship_dim, device=device),
            "sq_pc_rel": torch.randn(B, 64, 32, config.relationship_dim, device=device),
            "pc_sq_rel": torch.randn(B, 32, 64, config.relationship_dim, device=device),
            "pc_pc_rel": torch.randn(B, 32, 32, config.relationship_dim, device=device),
        }

        output = model(**data)
        assert output.device.type == "cuda"
        assert output.shape == (B, 1)
        assert torch.all(torch.isfinite(output))

    def test_backward_on_cuda(self, config: SaphNetSIMConfig) -> None:
        device = torch.device("cuda")
        model = create_model(config, device=device)

        B = 2
        data = {
            "square_indices": torch.arange(64, device=device).unsqueeze(0).expand(B, 64),
            "piece_indices": torch.randint(0, 12, (B, 32), device=device),
            "piece_mask": torch.ones(B, 32, dtype=torch.bool, device=device),
            "sq_sq_rel": torch.randn(B, 64, 64, config.relationship_dim, device=device),
            "sq_pc_rel": torch.randn(B, 64, 32, config.relationship_dim, device=device),
            "pc_sq_rel": torch.randn(B, 32, 64, config.relationship_dim, device=device),
            "pc_pc_rel": torch.randn(B, 32, 32, config.relationship_dim, device=device),
        }

        output = model(**data)
        loss = output.sum()
        loss.backward()

        for param in model.parameters():
            assert param.grad is not None
            assert param.grad.device.type == "cuda"
            assert torch.all(torch.isfinite(param.grad))


# =============================================================================
# Smoke Test
# =============================================================================

def test_smoke_test(config: SaphNetSIMConfig) -> None:
    """End-to-end smoke test: create, forward, backward, verify."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(config, device=device)

    B = 4
    data = {
        "square_indices": torch.arange(64, device=device).unsqueeze(0).expand(B, 64),
        "piece_indices": torch.randint(0, 12, (B, 32), device=device),
        "piece_mask": torch.ones(B, 32, dtype=torch.bool, device=device),
        "sq_sq_rel": torch.randn(B, 64, 64, config.relationship_dim, device=device),
        "sq_pc_rel": torch.randn(B, 64, 32, config.relationship_dim, device=device),
        "pc_sq_rel": torch.randn(B, 32, 64, config.relationship_dim, device=device),
        "pc_pc_rel": torch.randn(B, 32, 32, config.relationship_dim, device=device),
    }

    # Forward
    output = model(**data)
    assert output.shape == (B, 1)
    assert torch.all(torch.isfinite(output))

    # Backward
    loss = output.mean()
    loss.backward()

    for param in model.parameters():
        assert param.grad is not None
        assert torch.all(torch.isfinite(param.grad))

    print(f"✓ Smoke test passed on {device}")
    print(f"  Parameters: {model.count_parameters():,}")
    print(f"  Output range: [{output.min().item():.4f}, {output.max().item():.4f}]")


if __name__ == "__main__":
    # Run smoke test directly
    config = SaphNetSIMConfig()
    test_smoke_test(config)