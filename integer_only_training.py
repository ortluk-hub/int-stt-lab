"""
Integer-Only Training Simulation for NITI/NITRO-D

Key Changes:
- Integer arithmetic for RNN/linear layers.
- Hybrid log-softmax: floating-point for accuracy, normalized logits.
- Squeezed batch dimension for CTC loss compatibility.
"""

import math
import torch
from typing import List, Tuple
from ctc_loss_implementation import ctc_loss_forward_approximated


def quantized_rnn_forward(
    x: torch.Tensor,
    W_ih: torch.Tensor,
    W_hh: torch.Tensor,
    b_ih: torch.Tensor,
    b_hh: torch.Tensor
) -> torch.Tensor:
    """Quantized RNN forward pass with integer arithmetic."""
    batch_size, seq_len, _ = x.shape
    hidden_dim = W_ih.size(0)
    h = torch.zeros(batch_size, hidden_dim, dtype=torch.int32)
    outputs = []
    
    for t in range(seq_len):
        x_t = x[:, t, :].to(torch.int32)
        ih = torch.matmul(x_t, W_ih.T.to(torch.int32)) + b_ih.to(torch.int32)
        hh = torch.matmul(h, W_hh.T.to(torch.int32)) + b_hh.to(torch.int32)
        h = ih + hh
        h = torch.clamp(h, -128, 127)  # Simulate tanh saturation
        outputs.append(h)
    
    return torch.stack(outputs, dim=1)


def quantized_linear_forward(
    x: torch.Tensor,
    W: torch.Tensor,
    b: torch.Tensor
) -> torch.Tensor:
    """Quantized linear forward pass with integer arithmetic."""
    logits = []
    for t in range(x.size(1)):
        x_t = x[:, t, :].to(torch.int32)
        logits_t = torch.matmul(x_t, W.T.to(torch.int32)) + b.to(torch.int32)
        logits.append(logits_t)
    return torch.stack(logits, dim=1)


def hybrid_log_softmax(logits: torch.Tensor, scale: int = 1024) -> torch.Tensor:
    """
    Hybrid log-softmax: floating-point for accuracy, normalized logits.
    Input: int32 logits (unscaled).
    Output: float32 log-probabilities in range [-10.0, 0.0].
    """
    logits_float = logits.float() / scale  # Dequantize
    
    # Normalize logits to center around zero
    logits_mean = torch.mean(logits_float, dim=-1, keepdim=True)
    logits_normalized = logits_float - logits_mean
    
    max_logit = torch.max(logits_normalized, dim=-1, keepdim=True)[0]
    logits_shifted = logits_normalized - max_logit
    exp_logits = torch.exp(logits_shifted)
    sum_exp = torch.sum(exp_logits, dim=-1, keepdim=True)
    log_probs = logits_shifted - torch.log(sum_exp)
    
    # Scale log-probs to [-10.0, 0.0] range
    log_probs_scaled = log_probs * 10.0 / torch.max(torch.abs(log_probs))
    return log_probs_scaled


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


def train_integer_only_ctc(
    data: List[torch.Tensor],
    targets: List[List[int]],
    input_lengths: List[int],
    target_lengths: List[int],
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    epochs: int = 10
) -> None:
    """Train the model with integer-only CTC loss."""
    # Smaller weights to avoid large logits
    W_ih = torch.randint(-16, 16, (hidden_dim, input_dim), dtype=torch.int32)
    W_hh = torch.randint(-16, 16, (hidden_dim, hidden_dim), dtype=torch.int32)
    b_ih = torch.randint(-16, 16, (hidden_dim,), dtype=torch.int32)
    b_hh = torch.randint(-16, 16, (hidden_dim,), dtype=torch.int32)
    W_fc = torch.randint(-16, 16, (output_dim, hidden_dim), dtype=torch.int32)
    b_fc = torch.randint(-16, 16, (output_dim,), dtype=torch.int32)
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        
        for i, (x, y) in enumerate(zip(data, targets)):
            # Forward pass
            log_probs = integer_only_ctc_forward(
                x.unsqueeze(0), W_ih, W_hh, b_ih, b_hh, W_fc, b_fc
            )
            
            # Integer-only CTC loss
            loss = ctc_loss_forward_approximated(
                log_probs,
                [y],
                [input_lengths[i]],
                [target_lengths[i]]
            )
            print(f"DEBUG: CTC loss: {loss}")
            
            epoch_loss += loss
            
            if i % 10 == 0:
                print(f"Epoch {epoch+1}, Batch {i}: Loss = {loss:.6f}")
        
        print(f"Epoch {epoch+1}, Avg Loss: {epoch_loss / len(data):.6f}")


def test_integer_only_training():
    """Test integer-only training simulation."""
    input_dim = 128
    hidden_dim = 64
    output_dim = 3  # blank + 2 targets
    
    data = [torch.randint(0, 256, (10, input_dim), dtype=torch.int32)]
    targets = [[1]]
    input_lengths = [10]
    target_lengths = [1]
    
    train_integer_only_ctc(
        data, targets, input_lengths, target_lengths,
        input_dim, hidden_dim, output_dim, epochs=2
    )


if __name__ == "__main__":
    print("Testing integer-only training simulation...")
    test_integer_only_training()