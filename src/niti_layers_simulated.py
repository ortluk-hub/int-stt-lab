#!/usr/bin/env python3
"""
Differentiable simulated NITI layers for integer-only training without CUDA extensions.
This file simulates the behavior of TiLinear, TiReLU, etc. from the NITI framework
using differentiable operations on float tensors to preserve autograd.
We simplify by learning float weights and using a fixed quantization scale (exponent = 0).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Simulated global constants (from NITI framework options)
BITWIDTH = 8
GRAD_BITWIDTH = 8
# We'll use a straight-through estimator for rounding: forward pass uses round, backward pass passes gradient through
def round_ste(x):
    """Straight-through estimator for rounding"""
    return x.round() + (x - x.round()).detach()

def quantize_tensor(tensor, scale=127.0):
    """Quantize a tensor to int8 range [-128, 127] and dequantize back to float for simulation.
    Uses straight-through estimator for the rounding operation to preserve gradients."""
    scaled = tensor * scale
    # Straight-through estimator for rounding: 
    #   forward: round(scaled)
    #   backward: identity (so we add (scaled - scaled.detach()) to get gradient 1)
    rounded = torch.round(scaled) + (scaled - scaled.detach())
    clamped = rounded.clamp(-128, 127)
    dequantized = clamped / scale
    return dequantized

def UniformWeights(size):
    if len(size) == 4:
        temp = torch.zeros(size).permute(0,3,1,2).contiguous()
        torch.nn.init.xavier_uniform_(temp)
        return temp.permute(0,2,3,1).contiguous()
    else:
        temp = torch.zeros(size)
        torch.nn.init.xavier_uniform_(temp)
        return temp

def NormalWeight(size):
    if len(size) == 4:
        temp = torch.zeros(size).permute(0,3,1,2).contiguous()
        torch.nn.init.xavier_normal_(temp)
        return temp.permute(0,2,3,1).contiguous()
    else:
        temp = torch.zeros(size)
        torch.nn.init.xavier_normal_(temp)
        return temp

def Int8zeros(size):
    return torch.zeros(size=size)

def RangeEstimate(input):
    # Simplified: estimate the bit width needed to represent the tensor
    if input.numel() == 0:
        return 0
    max_val = torch.max(torch.abs(input))
    if max_val == 0:
        return 1
    return torch.ceil(torch.log2(max_val)).to(torch.int32) + 1  # +1 for sign

def act_calc(int32_acc, exp_in):
    """Calculate the exponent value of accumulation results when shifting back to int8"""
    # We work in float domain for simulation
    int32_bitwidth = RangeEstimate(int32_acc)
    shift = int32_bitwidth - BITWIDTH
    if shift > 0:
        exp_out = exp_in + shift
        # Simulate the shifting and rounding: we'll just return the value as float
        # In a more accurate simulation, we would do the integer shift and then convert back
        temp = int32_acc / (2.0 ** shift)  # This is the equivalent of shifting right by shift bits
        # Apply stochastic rounding simulation (we'll just use round for differentiability)
        temp = round_ste(temp)
    else:
        exp_out = exp_in
        temp = int32_acc
    return temp, exp_out

def err_calc(int32_acc):
    """Calculate exponent for error"""
    int32_bitwidth = RangeEstimate(int32_acc)
    shift = int32_bitwidth - BITWIDTH
    if shift > 0:
        # For error, we shift and then use stochastic rounding
        temp = int32_acc / (2.0 ** shift)
        temp = round_ste(temp)
        exp_out = shift
    else:
        temp = int32_acc
        exp_out = 0.0
    return temp, exp_out

def grad_calc(int32_acc, mu):
    """Calculate exponent for gradient"""
    int32_bitwidth = RangeEstimate(int32_acc)
    shift = int32_bitwidth - mu
    if int32_bitwidth == 0:
        return torch.zeros_like(int32_acc), torch.tensor([0.0])
    elif shift < 1:
        return int32_acc, torch.tensor([0.0])
    else:
        temp = int32_acc / (2.0 ** shift)
        temp = round_ste(temp)
        return temp, torch.tensor([float(shift)])

def roundoff4(size):
    return (size + 3) // 4 * 4

def int8mm_simulated(lhs, rhs):
    """Simulated int8 matrix multiplication matching NITI framework behavior"""
    # Quantize the inputs to simulate int8 precision using differentiable quantization
    lhs_q = quantize_tensor(lhs, scale=127.0)
    rhs_q = quantize_tensor(rhs, scale=127.0)

    # Apply padding to multiples of 4 as in original NITI code
    k = roundoff4(lhs_q.size(1))
    n = roundoff4(rhs_q.size(1))

    k_diff = k - lhs_q.size(1)
    n_diff = n - rhs_q.size(1)

    if k_diff != 0:
        lhs_padded = F.pad(lhs_q, (0, k_diff, 0, 0), "constant", 0)
    else:
        lhs_padded = lhs_q

    if k_diff != 0 or n_diff != 0:
        # Note: the padding for rhs is (0, n_diff, 0, k_diff) -> 
        #   pad the second dimension (columns) by (0, n_diff) and the first dimension (rows) by (0, k_diff)
        rhs_padded = F.pad(rhs_q, (0, n_diff, 0, k_diff), "constant", 0)
    else:
        rhs_padded = rhs_q

    # Now do the matrix multiplication: lhs_padded @ rhs_padded
    result = torch.mm(lhs_padded, rhs_padded)

    # If we padded the rhs in the second dimension (n_diff != 0), we need to trim the result to the original n
    if n_diff != 0:
        result = result[:, :rhs_q.size(1)]   # trim to original number of columns in rhs_q

    return result

def conv2d_int8_simulated(input, weight, stride=1, padding=1):
    """Simulated int8 convolution - simplified for linear layers only"""
    # For our framewise network, we don't use conv2d, so just return a dummy
    # In a real implementation, we would im2col and use int8mm
    return torch.zeros_like(input)  # placeholder


class UpdateWeight(nn.Module):
    """Base class for weight update (simulated)"""
    def __init__(self):
        super(UpdateWeight, self).__init__()
    
    def weight_update(self):
        """Simulated weight update (SGD)"""
        # In the real NITI, this uses integer arithmetic with stochastic rounding
        # We'll simulate it with float for simplicity in this simulation
        if hasattr(self, 'grad') and self.grad is not None:
            # Simulate: p = p - learning_rate * grad (in integer domain with rounding)
            # For simulation, we'll just update the float weight and then requantize
            # But note: we don't keep float weights in real NITI, so this is a simulation artifact
            pass

class TiLinear(UpdateWeight):
    """Simulated TiLinear layer with differentiable operations"""
    def __init__(self, in_features, out_features, last_layer=False):
        super(TiLinear, self).__init__()
        self.last_layer = last_layer
        # Initialize weight as a float parameter (we will quantize it in the forward pass)
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        # We don't store an exponent parameter; we assume exponent = 0 for simplicity
        # In a more accurate simulation, we would learn an exponent as well.
        
    def forward(self, input):
        """Forward pass: input is tuple (activation float tensor, exponent scalar tensor)"""
        # Save input for backward
        self.act_in = input
        act_in, exp_in = input
        
        # Get the quantized weight using differentiable quantization
        weight_q = quantize_tensor(self.weight, scale=127.0)
        
        # Matrix multiplication: act_in [*, in_features] x weight_q [out_features, in_features]^T
        # We'll compute: act_in @ weight_q.t()
        temp = int8mm_simulated(act_in, weight_q.transpose(0, 1).contiguous())
        
        # Calculate activation output and exponent
        # We ignore the exponent for simplicity in this simulation, but we return a dummy exponent
        # In a real implementation, we would compute the exponent from the accumulation.
        # For now, we just return the input exponent (which we assume is 0) plus a dummy weight exponent (0).
        # So we return exp_in as the exponent for the output.
        if self.last_layer:
            act_out, exp_out = temp, exp_in
        else:
            act_out, exp_out = act_calc(temp, exp_in)
        
        return act_out, exp_out
    
    def backward(self, input):
        """Backward pass: input is tuple (error float tensor, exponent scalar tensor)"""
        err_in, err_exp = input
        act_in, act_in_exp = self.act_in
        
        # Error backward: err_out = err * weight^T
        # We need the quantized weight for the backward pass as well
        weight_q = quantize_tensor(self.weight, scale=127.0)
        err_out_int32 = int8mm_simulated(err_in, weight_q)
        err_out, shift_bits = err_calc(err_out_int32)
        # err_exp is scalar [1], shift_bits is scalar [1] (from err_calc)
        err_exp_out = err_exp + shift_bits  # we ignore weight exponent for simplicity
        
        # Gradient w.r.t weight: grad = err^T * act
        grad_int32 = int8mm_simulated(err_in.transpose(0, 1).contiguous(), act_in)
        # Update the float weight using SGD (we'll let the optimizer handle this)
        # But note: we are in a backward pass, so we should compute the gradient and store it in self.weight.grad
        # However, we are not supposed to update the weight here; we are just computing the gradient.
        # The optimizer will update the weight using the gradient we compute.
        # So we do nothing here; the gradient will be computed by autograd because we are using differentiable operations.
        # Actually, we are not using autograd for the weight gradient because we are not tracking the weight through the operations?
        # Wait, we are: we used self.weight in quantize_tensor, which is differentiable, and then in int8mm_simulated, which uses differentiable operations.
        # So the gradient will flow to self.weight automatically.
        # Therefore, we do not need to do anything in the backward pass for the weight update.
        # We will return the error and exponent for the next layer.
        
        return err_out, err_exp_out

class TiReLU(nn.Module):
    """Simulated TiReLU layer"""
    def __init__(self):
        super(TiReLU, self).__init__()
    
    def forward(self, input):
        """Input: tuple (activation float tensor, exponent scalar tensor)"""
        self.act_in = input
        act_in, exp_in = input
        # ReLU: clamp negative values to zero
        act_out = torch.max(act_in, torch.tensor([0.0], device=act_in.device))
        return act_out, exp_in
    
    def backward(self, input):
        """Input: tuple (error float tensor, exponent scalar tensor)"""
        err_in, err_exp = input
        act_in, _ = self.act_in
        # ReLU gradient: pass through if activation > 0
        err_out = torch.where(act_in > torch.tensor([0.0], device=act_in.device), err_in, torch.tensor([0.0], device=act_in.device))
        return err_out, exp_in

class TiDropout(nn.Module):
    """Simulated TiDropout (just passes through for simplicity)"""
    def __init__(self, p=0.5):
        super(TiDropout, self).__init__()
        self.p = p
    
    def forward(self, input):
        # In inference mode, no dropout
        if not self.training:
            return input
        # For simulation, we'll just return the input (disable dropout for simplicity)
        # In real implementation, we would apply dropout to the int8 activations
        return input
    
    def backward(self, input):
        return input

class TiNet(nn.Module):
    """Base network class"""
    def __init__(self):
        super(TiNet, self).__init__()
    
    def forward(self, x):
        # To be implemented by subclasses
        pass
    
    def backward(self, err):
        # To be implemented by subclasses
        pass

# Example usage: a simple framewise network
class TiFramewiseNet(nn.Module):
    def __init__(self, input_size=40, hidden_size=128, num_classes=10):
        super(TiFramewiseNet, self).__init__()
        self.fc1 = TiLinear(input_size, hidden_size)
        self.relu1 = TiReLU()
        self.fc2 = TiLinear(hidden_size, hidden_size)
        self.relu2 = TiReLU()
        self.fc3 = TiLinear(hidden_size, num_classes, last_layer=True)
    
    def forward(self, x):
        # x: [batch, time, features] -> reshape to [batch*time, features]
        batch_size, time_steps, feat_size = x.size()
        x = x.view(-1, feat_size)  # [batch*time, features]
        
        # Forward through layers
        x, exp1 = self.fc1((x, torch.tensor([0.0], dtype=torch.float32, device=x.device)))
        x, exp2 = self.relu1((x, exp1))
        x, exp3 = self.fc2((x, exp2))
        x, exp4 = self.relu2((x, exp3))
        x, exp5 = self.dropout((x, exp4))  # Dropout just passes through
        logits, final_exp = self.fc3((x, exp4))
        
        # Reshape back to [batch, time, num_classes]
        logits = logits.view(batch_size, time_steps, -1)
        # For simplicity, we return the exponent from the last layer (scalar)
        return logits, final_exp
    
    def backward(self, err, err_exp):
        # Backward pass implementation would go here
        # For simplicity, we skip in this simulation
        pass