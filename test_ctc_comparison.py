import torch
import torch.nn.functional as F
from integer_ctc_helpers import lut_log_softmax


def test_ctc_comparison():
    """Validate LUT-based CTC loss vs PyTorch's CTCLoss."""
    # Inputs: (T, N, C) = (50, 1, 20)
    logits = torch.randn(50, 1, 20)
    targets = torch.randint(0, 20, (1, 10))
    input_lengths = torch.tensor([50])
    target_lengths = torch.tensor([10])
    
    # PyTorch CTCLoss
    ctc_loss = torch.nn.CTCLoss(blank=0, reduction='mean')
    baseline_loss = ctc_loss(logits.log_softmax(dim=-1), targets, input_lengths, target_lengths)
    
    # LUT-based CTC loss
    lut_log_probs = lut_log_softmax(logits)
    lut_loss = ctc_loss(lut_log_probs, targets, input_lengths, target_lengths)
    
    # Error calculation
    error = torch.abs(baseline_loss - lut_loss).item()
    print(f"Baseline CTC Loss: {baseline_loss.item():.6f}")
    print(f"LUT CTC Loss: {lut_loss.item():.6f}")
    print(f"Error: {error:.6f}")
    
    # Assert <1e-3 error
    assert error < 1e-3, f"Error {error:.6f} exceeds <1e-3 target"
    print("✅ LUT-based CTC loss meets <1e-3 error target")


if __name__ == "__main__":
    test_ctc_comparison()