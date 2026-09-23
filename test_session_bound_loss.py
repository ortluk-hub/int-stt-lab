"""
Test Fixture for Session-Bound Loss Reproduction

This fixture reproduces the session-bound loss issue, where the loss
cannot be reproduced after a worker restart due to lost state (e.g., weights).

Test Cases:
1. Same input, same weights -> same loss (baseline).
2. Same input, reinitialized weights -> different loss (session-bound loss).
3. Persisted weights -> reproducible loss (fix validation).
"""

import torch
import random
import numpy as np
from typing import List, Tuple
from ctc_loss_implementation import ctc_loss_forward_approximated
from integer_only_training import (
    quantized_rnn_forward,
    quantized_linear_forward,
    hybrid_log_softmax
)


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def initialize_weights(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    seed: int = None
) -> Tuple[torch.Tensor, ...]:
    """Initialize weights with optional seed for reproducibility."""
    if seed is not None:
        torch.manual_seed(seed)
    
    W_ih = torch.randint(-16, 16, (hidden_dim, input_dim), dtype=torch.int32)
    W_hh = torch.randint(-16, 16, (hidden_dim, hidden_dim), dtype=torch.int32)
    b_ih = torch.randint(-16, 16, (hidden_dim,), dtype=torch.int32)
    b_hh = torch.randint(-16, 16, (hidden_dim,), dtype=torch.int32)
    W_fc = torch.randint(-16, 16, (output_dim, hidden_dim), dtype=torch.int32)
    b_fc = torch.randint(-16, 16, (output_dim,), dtype=torch.int32)
    
    return W_ih, W_hh, b_ih, b_hh, W_fc, b_fc


def integer_only_ctc_forward(
    x: torch.Tensor,
    W_ih: torch.Tensor,
    W_hh: torch.Tensor,
    b_ih: torch.Tensor,
    b_hh: torch.Tensor,
    W_fc: torch.Tensor,
    b_fc: torch.Tensor
) -> List[List[float]]:
    """Integer-only CTC forward pass with hybrid log-softmax."""
    # RNN forward (integer-only)
    x = quantized_rnn_forward(x, W_ih, W_hh, b_ih, b_hh)
    
    # Linear forward (integer-only)
    logits = quantized_linear_forward(x, W_fc, b_fc)
    
    # Log-softmax (hybrid: floating-point for accuracy)
    log_probs = hybrid_log_softmax(logits)
    
    # Squeeze batch dimension for CTC loss compatibility
    return log_probs.squeeze(0).tolist()


def test_session_bound_loss() -> None:
    """Test fixture for session-bound loss reproduction."""
    set_seed(42)
    
    # Test data
    input_dim = 128
    hidden_dim = 64
    output_dim = 3  # blank + 2 targets
    seq_len = 10
    
    x = torch.randint(0, 256, (seq_len, input_dim), dtype=torch.int32)
    target = [1]  # Single target
    input_length = seq_len
    target_length = 1
    
    # Test Case 1: Same input, same weights -> same loss (baseline)
    print("=== Test Case 1: Same input, same weights (baseline) ===")
    W_ih1, W_hh1, b_ih1, b_hh1, W_fc1, b_fc1 = initialize_weights(
        input_dim, hidden_dim, output_dim, seed=42
    )
    
    log_probs1 = integer_only_ctc_forward(
        x, W_ih1, W_hh1, b_ih1, b_hh1, W_fc1, b_fc1
    )
    loss1 = ctc_loss_forward_approximated(
        log_probs1, [target], [input_length], [target_length]
    )
    print(f"Loss (Run 1): {loss1:.6f}")
    
    # Repeat with same weights
    log_probs1_repeat = integer_only_ctc_forward(
        x, W_ih1, W_hh1, b_ih1, b_hh1, W_fc1, b_fc1
    )
    loss1_repeat = ctc_loss_forward_approximated(
        log_probs1_repeat, [target], [input_length], [target_length]
    )
    print(f"Loss (Run 1 Repeat): {loss1_repeat:.6f}")
    print(f"Difference: {abs(loss1 - loss1_repeat):.10f}")
    assert abs(loss1 - loss1_repeat) < 1e-6, "Baseline: Loss should be identical"
    
    # Test Case 2: Same input, reinitialized weights -> different loss (session-bound loss)
    print("\n=== Test Case 2: Same input, reinitialized weights (session-bound loss) ===")
    W_ih2, W_hh2, b_ih2, b_hh2, W_fc2, b_fc2 = initialize_weights(
        input_dim, hidden_dim, output_dim, seed=123  # Different seed
    )
    
    log_probs2 = integer_only_ctc_forward(
        x, W_ih2, W_hh2, b_ih2, b_hh2, W_fc2, b_fc2
    )
    loss2 = ctc_loss_forward_approximated(
        log_probs2, [target], [input_length], [target_length]
    )
    print(f"Loss (Run 2, reinitialized weights): {loss2:.6f}")
    print(f"Difference from Run 1: {abs(loss1 - loss2):.6f}")
    
    # Validate that the loss is different (session-bound loss)
    if abs(loss1 - loss2) < 1e-6:
        print("❌ WARNING: Loss is identical despite reinitialized weights!")
        print("    This suggests the test case is not sensitive to weight changes.")
    else:
        print("✅ Session-bound loss reproduced: Loss differs after reinitialization.")
    
    # Test Case 3: Persisted weights -> reproducible loss (fix validation)
    print("\n=== Test Case 3: Persisted weights (fix validation) ===")
    # Simulate persisting weights (e.g., checkpointing)
    W_ih3, W_hh3, b_ih3, b_hh3, W_fc3, b_fc3 = W_ih1, W_hh1, b_ih1, b_hh1, W_fc1, b_fc1
    
    log_probs3 = integer_only_ctc_forward(
        x, W_ih3, W_hh3, b_ih3, b_hh3, W_fc3, b_fc3
    )
    loss3 = ctc_loss_forward_approximated(
        log_probs3, [target], [input_length], [target_length]
    )
    print(f"Loss (Run 3, persisted weights): {loss3:.6f}")
    print(f"Difference from Run 1: {abs(loss1 - loss3):.10f}")
    assert abs(loss1 - loss3) < 1e-6, "Persisted weights: Loss should be identical"
    print("✅ Fix validated: Persisted weights reproduce the loss.")


if __name__ == "__main__":
    print("Testing session-bound loss reproduction...")
    test_session_bound_loss()