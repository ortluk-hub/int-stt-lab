"""
Simpler PyTorch CTC Loss Example
"""

import torch
import torch.nn.functional as F

def test_simple_ctc():
    # Simple test case
    log_probs = torch.tensor([[[0.1, 0.6, 0.3], [0.1, 0.6, 0.3]]], dtype=torch.float32)  # (B=1, T=2, N=3)
    targets = torch.tensor([[1]], dtype=torch.long)  # (B=1, U=1)
    input_lengths = torch.tensor([2], dtype=torch.long)  # (B=1)
    target_lengths = torch.tensor([1], dtype=torch.long)  # (B=1)
    
    # Log-softmax
    log_probs = log_probs.log_softmax(2)
    
    print(f"log_probs shape: {log_probs.shape}")
    print(f"targets shape: {targets.shape}")
    print(f"input_lengths shape: {input_lengths.shape}")
    print(f"target_lengths shape: {target_lengths.shape}")
    
    # Manual CTC loss (simplified)
    loss = F.ctc_loss(
        log_probs,
        targets,
        input_lengths,
        target_lengths,
        blank=0,
        reduction='mean',
        zero_infinity=True
    )
    
    print(f"CTC loss: {loss.item()}")


if __name__ == "__main__":
    test_simple_ctc()