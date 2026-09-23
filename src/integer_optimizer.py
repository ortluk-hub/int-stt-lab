"""Integer-only optimizers for speech-to-text training.
Implements SGD with integer arithmetic for weight updates.
"""

import numpy as np

class IntegerSGD:
    """Stochastic Gradient Descent optimizer with integer arithmetic.
    
    Args:
        layers: List of layers that have parameters (weight, bias) and gradients.
        learning_rate: Float learning rate for the update.
    """
    def __init__(self, layers, learning_rate=0.01):
        self.layers = layers
        self.learning_rate = learning_rate
        # Convert learning rate to fixed point with 8 bits fractional precision
        self.lr_fixed = int(learning_rate * 256)
        
    def step(self):
        """Perform a single optimization step."""
        for layer in self.layers:
            # Update weights if present
            if hasattr(layer, 'weight') and layer.weight is not None and hasattr(layer, 'dL_dw') and layer.dL_dw is not None:
                # Convert weight to int32 for update to prevent overflow
                weight_int32 = layer.weight.astype(np.int32)
                # Compute update: lr_fixed * dL_dw (both int32) -> int64, then shift right by 8 (divide by 256)
                update_int64 = np.int64(self.lr_fixed) * np.int64(layer.dL_dw)
                update_int32 = (update_int64 >> 8).astype(np.int32)
                # New weight in int32
                new_weight_int32 = weight_int32 - update_int32
                # Clip to int8 range and convert back to int8
                new_weight_int8 = np.clip(new_weight_int32, -128, 127).astype(np.int8)
                layer.weight = new_weight_int8
                
            # Update bias if present
            if hasattr(layer, 'bias') and layer.bias is not None and hasattr(layer, 'dL_db') and layer.dL_db is not None:
                # Bias is int32, we update in int32 with fixed point learning rate
                update_int64 = np.int64(self.lr_fixed) * np.int64(layer.dL_db)
                update_int32 = (update_int64 >> 8).astype(np.int32)
                new_bias_int32 = layer.bias - update_int32
                # We keep bias as int32 (no need to clip to int8 as it's used in int32 in forward pass)
                layer.bias = new_bias_int32
                
    def zero_grad(self):
        """Reset gradients of all layers."""
        for layer in self.layers:
            if hasattr(layer, 'zero_grad'):
                layer.zero_grad()
            else:
                # Fallback for layers without zero_grad method
                if hasattr(layer, 'dL_dw'):
                    layer.dL_dw = None
                if hasattr(layer, 'dL_db'):
                    layer.dL_db = None