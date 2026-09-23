#!/usr/bin/env python3
"""
Test script to verify the float_to_int8 fix for the gradient bottleneck issue.
This reproduces the scenario from D-010 where float CTC gradient 0.0131 
should produce int8 error with appropriate exponent and range.
"""

import torch
import sys
import os

# Add src to path so we can import the fixed function
sys.path.insert(0, 'src')

from model.int_layers import float_to_int8

def test_gradient_scenario():
    """Test the specific scenario mentioned in D-010"""
    print("Testing gradient scenario from D-010...")
    
    # Simulate the float CTC gradient mentioned in D-010
    # float CTC gradient: max 0.0131
    float_grad = torch.tensor([[0.0131]])  # Using a simple tensor for testing
    
    print(f"Input float gradient: {float_grad.item()}")
    
    # Apply our fixed float_to_int8 function
    quantized, exp = float_to_int8(float_grad)
    
    print(f"Quantized value: {quantized.item()}")
    print(f"Exponent: {exp}")
    
    # Reconstruct to float to check accuracy
    reconstructed = quantized.float() * (2 ** exp)
    print(f"Reconstructed float: {reconstructed.item()}")
    
    # What we expect based on D-010:
    # Without clamp: For max=0.0131, log2(0.0131)≈-6.26 → ceil(-6.26)=-6
    # input_bitwidth = -6
    # act_exp = -6 - 7 = -13 (BITWIDTH=7)
    # codes = grad * 2^13 = 0.0131 * 8192 ≈ 107
    expected_exp = -13
    expected_code = round(0.0131 * (2 ** 13))  # Should be around 107
    
    print(f"\nExpected based on D-010 analysis:")
    print(f"  Expected exponent: {expected_exp}")
    print(f"  Expected quantized code: {expected_code}")
    print(f"  Expected reconstructed: {expected_code * (2 ** expected_exp)}")
    
    # Check if we got the expected exponent
    if exp == expected_exp:
        print(f"\n✓ Exponent matches expected value: {exp}")
    else:
        print(f"\n✗ Exponent mismatch. Got: {exp}, Expected: {expected_exp}")
        
    # Check if we got reasonable quantization (should be around 107)
    quantized_val = quantized.item()
    if abs(quantized_val - expected_code) <= 1:  # Allow for rounding differences
        print(f"✓ Quantized value is reasonable: {quantized_val} (expected ~{expected_code})")
    else:
        print(f"✗ Quantized value unexpected. Got: {quantized_val}, Expected ~{expected_code}")
    
    # Test with a range of small values to see the behavior
    print("\n--- Testing range of small values ---")
    test_values = [0.001, 0.005, 0.01, 0.0131, 0.02, 0.05, 0.1]
    
    for val in test_values:
        tensor = torch.tensor([[val]])
        q, e = float_to_int8(tensor)
        reconstructed = q.float() * (2 ** e)
        error = abs(reconstructed.item() - val)
        print(f"Input: {val:>6} → Q: {q.item():>4}, Exp: {e:>3}, Recon: {reconstructed.item():.6f}, Error: {error:.6f}")

def test_edge_cases():
    """Test edge cases like zeros and very small numbers"""
    print("\n--- Testing edge cases ---")
    
    # Test zero input
    zero_tensor = torch.tensor([[0.0]])
    try:
        q, e = float_to_int8(zero_tensor)
        print(f"Zero input → Q: {q.item()}, Exp: {e}")
    except Exception as ex:
        print(f"Zero input caused exception: {ex}")
    
    # Test very small positive number
    small_tensor = torch.tensor([[1e-10]])
    try:
        q, e = float_to_int8(small_tensor)
        print(f"Very small (1e-10) → Q: {q.item()}, Exp: {e}")
    except Exception as ex:
        print(f"Very small input caused exception: {ex}")
        
    # Test negative number
    neg_tensor = torch.tensor([[-0.0131]])
    try:
        q, e = float_to_int8(neg_tensor)
        print(f"Negative input (-0.0131) → Q: {q.item()}, Exp: {e}")
    except Exception as ex:
        print(f"Negative input caused exception: {ex}")

if __name__ == "__main__":
    print("Testing float_to_int8 fix for gradient bottleneck")
    print("=" * 50)
    
    test_gradient_scenario()
    test_edge_cases()
    
    print("\n" + "=" * 50)
    print("Test completed.")
