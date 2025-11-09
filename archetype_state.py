# archetype_state.py
"""Archetype state management for adaptive noise scaling.

This module provides the ArchetypeState class for managing per-archetype
state including noise scales, direction tracking, and adaptive updates.
"""

import torch

# ============================================================================
# ARCHETYPE STATE CONSTANTS
# ============================================================================

# Adaptive update thresholds and factors
ADAPTIVE_DAMP_THRESHOLD_HIGH = 0.6      # High oscillation threshold - amplify noise
ADAPTIVE_DAMP_THRESHOLD_LOW = 0.05      # Low oscillation threshold - reduce noise
ADAPTIVE_KEPT_THRESHOLD_STABLE = 0.8    # Stability threshold for kept fraction
ADAPTIVE_GLOBAL_MULT_ADJUSTMENT = 0.01  # Global multiplier adjustment amount

# Adaptive-Light update constants
# Note: Divisor of 10 found optimal through convergence testing:
#   divisor=5:  2977 gens
#   divisor=10: 2069 gens (OPTIMAL - below pure random ~2800)
#   divisor=15: 4747 gens
#   divisor=20: 4380 gens
# Valley at divisor=10 indicates terrain sensitivity. This escape mechanism
# has merit when properly tuned, as 2069 < 2800 (pure random baseline).
ADAPTIVE_LIGHT_SURPRISE_DIVISOR = 10.0  # Divisor for surprise-based escape boost
ADAPTIVE_LIGHT_LOG_INTERVAL = 100       # Log surprise escapes every N generations


class ArchetypeState:
    """Manages per-archetype state (noise scales, directions, etc.)
    
    Encapsulates state logic for different archetype types, making it easier
    to reason about state transitions and enabling serialization for checkpointing.
    
    Attributes:
        label: Archetype identifier (e.g., "adaptive-standard-normal")
        base_type: Base archetype type (e.g., "adaptive", "rando")
        magnitude: Magnitude level (e.g., "standard", "macro")
        modifier: Modifier string (e.g., "normal", "contrarian")
        noise_scale: Per-parameter noise scale tensor
        previous_direction: Boolean tensor tracking gradient direction
        was_pos: Boolean tensor for adaptive_light (current positive)
        was_pos_prev: Boolean tensor for adaptive_light (previous positive)
    """
    
    def __init__(self, label, base_params, initial_noise_scale=0.05):
        """Initialize archetype state.
        
        Args:
            label: Full archetype label (e.g., "adaptive-standard-normal")
            base_params: Base parameter tensor (for shape/device/dtype)
            initial_noise_scale: Initial noise scale value
        """
        self.label = label
        
        # Parse label to extract components
        parts = label.split('-')
        self.base_type = parts[0]
        self.magnitude = parts[1] if len(parts) > 1 else 'standard'
        self.modifier = parts[2] if len(parts) > 2 else 'normal'
        
        # Initialize state tensors
        self.noise_scale = torch.full_like(base_params, initial_noise_scale)
        self.previous_direction = torch.zeros_like(base_params, dtype=torch.bool)
        self.was_pos = torch.zeros_like(base_params, dtype=torch.bool)
        self.was_pos_prev = torch.zeros_like(base_params, dtype=torch.bool)
    
    def update_adaptive(self, current_direction, was_kept, damp_factor_tensor, 
                       damp_threshold_high=ADAPTIVE_DAMP_THRESHOLD_HIGH,
                       damp_threshold_low=ADAPTIVE_DAMP_THRESHOLD_LOW,
                       kept_threshold_stable=ADAPTIVE_KEPT_THRESHOLD_STABLE,
                       global_mult_adjustment=ADAPTIVE_GLOBAL_MULT_ADJUSTMENT):
        """Update adaptive archetype state.
        
        Standard Adaptive: Dampen on direction changes, amplify/reduce based on statistics.
        
        Args:
            current_direction: Boolean tensor (grad_est > 0)
            was_kept: Boolean tensor (abs(grad_est) >= epsilon)
            damp_factor_tensor: Damping factor tensor
            damp_threshold_high: High oscillation threshold
            damp_threshold_low: Low oscillation threshold
            kept_threshold_stable: Stability threshold
            global_mult_adjustment: Global multiplier adjustment amount
            
        Returns:
            tuple: (damp_frac, kept_frac) - fractions for logging
        """
        changed = (current_direction != self.previous_direction) & was_kept
        damp_frac = changed.float().mean().item()
        kept_frac = was_kept.float().mean().item()
        
        # Apply damping where direction changed
        self.noise_scale = torch.where(changed, 
                                       self.noise_scale * damp_factor_tensor,
                                       self.noise_scale)
        
        # Global multiplier based on population statistics
        global_mult = 1.0
        if damp_frac > damp_threshold_high:
            global_mult += global_mult_adjustment * min(1.0, (damp_frac - damp_threshold_high) / 0.6)
        elif kept_frac > kept_threshold_stable and damp_frac < damp_threshold_low:
            global_mult -= global_mult_adjustment * min(1.0, (damp_threshold_low - damp_frac) / damp_threshold_low)
        
        global_mult_tensor = torch.tensor(global_mult, dtype=self.noise_scale.dtype, 
                                         device=self.noise_scale.device)
        self.noise_scale.mul_(global_mult_tensor)
        
        # Update direction tracking
        self.previous_direction = torch.where(was_kept, current_direction, self.previous_direction)
        
        return damp_frac, kept_frac
    
    def update_adaptive_light(self, current_direction, was_kept, damp_factor_tensor,
                            current_loss, recent_mean_loss, surprise_threshold, gen):
        """Update adaptive_light archetype state.
        
        Adaptive-Light: Lightweight dampen-only on sign flips, surprise escape only.
        
        Args:
            current_direction: Boolean tensor (grad_est > 0)
            was_kept: Boolean tensor (abs(grad_est) >= epsilon)
            damp_factor_tensor: Damping factor tensor
            current_loss: Current generation loss
            recent_mean_loss: Recent mean loss (or None)
            surprise_threshold: Threshold for surprise escape
            gen: Current generation number
            
        Returns:
            float: light_mult value for logging
        """
        self.was_pos = current_direction
        sign_flip = torch.logical_xor(self.was_pos, self.was_pos_prev) & was_kept
        
        # Apply damping on sign flips
        self.noise_scale = torch.where(sign_flip,
                                       self.noise_scale * damp_factor_tensor,
                                       self.noise_scale)
        
        # Lightweight global: No amplification, only surprise escape
        light_mult = 1.0
        surprise = abs(current_loss - (recent_mean_loss or current_loss))
        if surprise > surprise_threshold:
            light_mult += ((surprise - surprise_threshold) / ADAPTIVE_LIGHT_SURPRISE_DIVISOR)
            if gen % ADAPTIVE_LIGHT_LOG_INTERVAL == 0:
                print(f"Gen {gen}: [Adaptive-Light {self.label}] Surprise escape {surprise:.4f} - boost {light_mult:.3f}x")
        
            light_mult_tensor = torch.tensor(light_mult, dtype=self.noise_scale.dtype,
                                            device=self.noise_scale.device)
            self.noise_scale.mul_(light_mult_tensor)
        
        # Update state
        self.was_pos_prev = self.was_pos.clone()
        
        return light_mult
    
    def update_direction_only(self, current_direction, was_kept):
        """Update direction tracking for non-adaptive archetypes.
        
        Used by orthogonal and gradient_scaled archetypes that need direction info.
        
        Args:
            current_direction: Boolean tensor (grad_est > 0)
            was_kept: Boolean tensor (abs(grad_est) >= epsilon)
        """
        self.previous_direction = torch.where(was_kept, current_direction, self.previous_direction)
    
    def clamp_noise_scale(self, min_clamp, max_clamp):
        """Clamp noise scale to valid range.
        
        Args:
            min_clamp: Minimum noise scale tensor
            max_clamp: Maximum noise scale tensor
        """
        self.noise_scale.clamp_(min=min_clamp, max=max_clamp)
    
    def get_noise_scale_mean(self):
        """Get mean noise scale for logging.
        
        Returns:
            float: Mean noise scale value
        """
        return self.noise_scale.mean().item()
    
    def to_dict(self):
        """Serialize state to dictionary for checkpointing.
        
        Returns:
            dict: Serializable state dictionary
        """
        return {
            'label': self.label,
            'base_type': self.base_type,
            'magnitude': self.magnitude,
            'modifier': self.modifier,
            'noise_scale': self.noise_scale.cpu().numpy().tolist(),
            'previous_direction': self.previous_direction.cpu().numpy().tolist(),
            'was_pos': self.was_pos.cpu().numpy().tolist(),
            'was_pos_prev': self.was_pos_prev.cpu().numpy().tolist(),
        }
    
    @classmethod
    def from_dict(cls, state_dict, device):
        """Deserialize state from dictionary.
        
        Args:
            state_dict: State dictionary from to_dict()
            device: torch device to place tensors on
            
        Returns:
            ArchetypeState: Reconstructed state object
        """
        # Create dummy base_params for initialization
        noise_scale_list = state_dict['noise_scale']
        base_params = torch.zeros(len(noise_scale_list), device=device)
        
        # Create instance
        instance = cls(state_dict['label'], base_params, initial_noise_scale=1.0)
        
        # Restore tensors
        instance.noise_scale = torch.tensor(noise_scale_list, device=device)
        instance.previous_direction = torch.tensor(state_dict['previous_direction'], 
                                                  dtype=torch.bool, device=device)
        instance.was_pos = torch.tensor(state_dict['was_pos'], 
                                       dtype=torch.bool, device=device)
        instance.was_pos_prev = torch.tensor(state_dict['was_pos_prev'],
                                            dtype=torch.bool, device=device)
        
        return instance
    
    def __repr__(self):
        return f"ArchetypeState({self.label}, mean_noise={self.get_noise_scale_mean():.6f})"
