"""
Archetype-based noise generation for Evolution Strategies.

This module contains all archetype noise generation logic, separated from the main
training loop for better modularity and testability.
"""

import torch
from typing import Optional, List


# Constants for magnitude multipliers
MAGNITUDE_MULTIPLIERS = {
    'micro': 0.08,
    'trepid': 0.3,
    'standard': 1.0,
    'explorer': 2.5,
    'macro': 8.0
}

# Constants for archetype-specific parameters
RANDO_BASE_SCALE = 0.05
MOMENTUM_ALPHA = 0.7
CHAOS_R_PARAM = 3.9  # Chaos parameter for logistic map (3.57 < r < 4.0 gives chaos)
GAUSSIAN_MIX_WEIGHTS = (0.5, 0.8)  # 50% small, 30% medium, 20% large
GAUSSIAN_MIX_SCALES = (0.1, 1.0, 5.0)  # Small, medium, large scales
GRADIENT_SCALED_FLOOR = 0.1
PARAM_AWARE_MIN_SCALE = 1e-3
HISTORICAL_BEST_BLEND = 0.6


class ArchetypeGenerator:
    """Handles all archetype noise generation logic."""
    
    @staticmethod
    def generate_noise(
        base_type: str,
        magnitude: str,
        contrarian: bool,
        base_params: torch.Tensor,
        noise_scale_tensor: torch.Tensor,
        previous_direction: Optional[torch.Tensor] = None,
        best_params: Optional[torch.Tensor] = None,
        previous_gradients: Optional[List[torch.Tensor]] = None,
        seed: Optional[int] = None
    ) -> torch.Tensor:
        """Generate noise tensor based on archetype specification.
        
        Args:
            base_type: One of ['adaptive', 'adaptive_light', 'rando', 'momentum', 'chaotic', 
                               'gaussian_mixture', 'gradient_scaled', 'parameter_aware', 'historical_best']
            magnitude: One of ['micro', 'trepid', 'standard', 'explorer', 'macro']
            contrarian: Boolean - if True, inverts direction while maintaining magnitude
            base_params: Current base parameters tensor
            noise_scale_tensor: Adaptive noise scale per parameter
            previous_direction: Previous gradient direction (bool tensor)
            best_params: Historical best parameters (for historical_best type)
            previous_gradients: List of recent gradients (for momentum type)
            seed: Random seed for reproducibility
            
        Returns:
            noise: Noise tensor same shape as base_params
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        # Get magnitude multiplier
        magnitude_mult = MAGNITUDE_MULTIPLIERS.get(magnitude, 1.0)
        
        # Generate base noise based on type
        match base_type:
            case 'adaptive':
                base_noise = ArchetypeGenerator._adaptive(base_params, magnitude_mult)
            case 'adaptive_light':
                base_noise = ArchetypeGenerator._adaptive_light(base_params, magnitude_mult)
            case 'rando':
                base_noise = ArchetypeGenerator._rando(base_params, magnitude_mult, noise_scale_tensor)
            case 'momentum':
                base_noise = ArchetypeGenerator._momentum(base_params, magnitude_mult, previous_gradients)
            case 'chaotic':
                base_noise = ArchetypeGenerator._chaotic(base_params, magnitude_mult)
            case 'gaussian_mixture':
                base_noise = ArchetypeGenerator._gaussian_mixture(base_params, magnitude_mult)
            case 'gradient_scaled':
                base_noise = ArchetypeGenerator._gradient_scaled(base_params, magnitude_mult, previous_direction)
            case 'parameter_aware':
                base_noise = ArchetypeGenerator._parameter_aware(base_params, magnitude_mult)
            case 'historical_best':
                base_noise = ArchetypeGenerator._historical_best(base_params, magnitude_mult, best_params)
            case _:
                raise ValueError(f"Unknown base_type: {base_type}")
        
        # Apply contrarian inversion if requested
        if contrarian:
            base_noise = -base_noise
        
        return base_noise
    
    @staticmethod
    def _adaptive(base_params: torch.Tensor, magnitude_mult: float) -> torch.Tensor:
        """Adaptive noise - uses noise_scale_tensor which has per-param history.
        
        NOTE: Don't multiply by noise_scale_tensor here, it's applied later in noise_applied.
        """
        return torch.randn_like(base_params) * magnitude_mult
    
    @staticmethod
    def _adaptive_light(base_params: torch.Tensor, magnitude_mult: float) -> torch.Tensor:
        """Lightweight adaptive using only 2 bits per parameter: was_pos (current) and was_pos_prev (history).
        
        Detects oscillation via sign flips between generations.
        Memory: 2 bits/param vs full float32 noise_scale_tensor.
        Algorithm:
          - oscillating params (sign flip): reduce noise scale
          - consistent params (same sign): amplify noise scale
          
        NOTE: Adaptive scaling applied via noise_scale_tensor managed in training loop.
        """
        return torch.randn_like(base_params) * magnitude_mult
    
    @staticmethod
    def _rando(base_params: torch.Tensor, magnitude_mult: float, noise_scale_tensor: torch.Tensor) -> torch.Tensor:
        """Pure random - standard ES baseline with fixed 0.05 scale.
        
        Divide by noise_scale_tensor mean to cancel out the multiplication that happens later.
        This ensures rando uses fixed 0.05 scale regardless of adaptive history.
        """
        return torch.randn_like(base_params) * (RANDO_BASE_SCALE * magnitude_mult / (noise_scale_tensor.mean() + 1e-8))
    
    @staticmethod
    def _momentum(
        base_params: torch.Tensor,
        magnitude_mult: float,
        previous_gradients: Optional[List[torch.Tensor]]
    ) -> torch.Tensor:
        """Weighted average of recent gradients + random noise."""
        random_component = torch.randn_like(base_params) * magnitude_mult
        
        if previous_gradients is not None and len(previous_gradients) > 0:
            # Average recent gradients
            avg_gradient = torch.stack(previous_gradients).mean(dim=0)
            # Normalize gradient to similar scale as noise (using magnitude_mult as reference)
            grad_scale = avg_gradient.abs().mean() + 1e-8
            normalized_gradient = avg_gradient * (magnitude_mult / grad_scale)
            # Blend momentum with randomness
            return MOMENTUM_ALPHA * normalized_gradient + (1 - MOMENTUM_ALPHA) * random_component
        else:
            # No momentum history, use pure random
            return random_component
    
    @staticmethod
    def _chaotic(base_params: torch.Tensor, magnitude_mult: float) -> torch.Tensor:
        """Deterministic chaos using logistic map: x_n+1 = r * x_n * (1 - x_n).
        
        Map parameters to [0, 1] range, apply chaos, scale back.
        """
        # Normalize params to [0, 1]
        param_min = base_params.min()
        param_max = base_params.max()
        param_range = param_max - param_min + 1e-8
        normalized_params = (base_params - param_min) / param_range
        
        # Apply logistic map
        chaotic_values = CHAOS_R_PARAM * normalized_params * (1 - normalized_params)
        
        # Center around 0 and scale
        chaotic_noise = (chaotic_values - 0.5) * 2.0  # Map to [-1, 1]
        return chaotic_noise * magnitude_mult
    
    @staticmethod
    def _gaussian_mixture(base_params: torch.Tensor, magnitude_mult: float) -> torch.Tensor:
        """Sample from mixture of 3 Gaussians with different scales.
        
        Mixture weights: 50% small, 30% medium, 20% large.
        """
        mixture_choice = torch.rand_like(base_params)
        small_scale, medium_scale, large_scale = GAUSSIAN_MIX_SCALES
        
        noise_small = torch.randn_like(base_params) * (small_scale * magnitude_mult)
        noise_medium = torch.randn_like(base_params) * (medium_scale * magnitude_mult)
        noise_large = torch.randn_like(base_params) * (large_scale * magnitude_mult)
        
        # Select based on mixture weights
        weight_small, weight_medium = GAUSSIAN_MIX_WEIGHTS
        return torch.where(
            mixture_choice < weight_small,
            noise_small,
            torch.where(mixture_choice < weight_medium, noise_medium, noise_large)
        )
    
    @staticmethod
    def _gradient_scaled(
        base_params: torch.Tensor,
        magnitude_mult: float,
        previous_direction: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Scale noise inversely to gradient magnitude - explore more in flat regions."""
        random_noise = torch.randn_like(base_params)
        
        if previous_direction is not None and previous_direction.any():
            # Estimate gradient magnitude from direction changes
            # More changes = higher gradient estimate = less noise
            direction_float = previous_direction.float() * 2.0 - 1.0
            # Use inverse of absolute "gradient" for scaling
            # This is a heuristic - we don't have actual gradient magnitude
            grad_estimate = direction_float.abs() + GRADIENT_SCALED_FLOOR  # Add floor
            inverse_scale = 1.0 / grad_estimate
            return random_noise * inverse_scale * magnitude_mult
        else:
            # No gradient info, use uniform noise
            return random_noise * magnitude_mult
    
    @staticmethod
    def _parameter_aware(base_params: torch.Tensor, magnitude_mult: float) -> torch.Tensor:
        """Scale noise proportional to parameter magnitude."""
        random_noise = torch.randn_like(base_params)
        param_magnitude = base_params.abs() + PARAM_AWARE_MIN_SCALE  # Avoid zero scaling
        # Normalize to prevent explosion
        param_scale = param_magnitude / (param_magnitude.mean() + 1e-8)
        return random_noise * param_scale * magnitude_mult
    
    @staticmethod
    def _historical_best(
        base_params: torch.Tensor,
        magnitude_mult: float,
        best_params: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Perturb around historical best parameters."""
        random_noise = torch.randn_like(base_params)
        
        if best_params is not None:
            # Direction toward best + random perturbation
            direction_to_best = best_params - base_params
            # Blend: 60% toward best, 40% random
            return HISTORICAL_BEST_BLEND * direction_to_best + (1 - HISTORICAL_BEST_BLEND) * random_noise * magnitude_mult
        else:
            # No historical best, use pure random
            return random_noise * magnitude_mult


class OrthogonalModifier:
    """Handles orthogonal noise modification."""
    
    @staticmethod
    def apply(
        noise: torch.Tensor,
        previous_direction: Optional[torch.Tensor],
        noise_scale_tensor: torch.Tensor
    ) -> torch.Tensor:
        """Apply orthogonal projection to noise vector.
        
        Projects noise to be orthogonal to previous gradient direction,
        encouraging exploration in new directions.
        
        Args:
            noise: Base noise tensor
            previous_direction: Previous gradient direction (bool tensor)
            noise_scale_tensor: Noise scale per parameter
            
        Returns:
            Orthogonalized noise tensor
        """
        if previous_direction is None or not previous_direction.any():
            # No direction history, return original noise
            return noise
        
        # Convert bool direction to float [-1, 1]
        prev_dir_float = previous_direction.float() * 2.0 - 1.0
        
        # Project noise onto previous direction
        # projection = (noise · prev_dir) / ||prev_dir||^2 * prev_dir
        dot_product = (noise * prev_dir_float).sum()
        norm_squared = (prev_dir_float * prev_dir_float).sum() + 1e-8
        projection = (dot_product / norm_squared) * prev_dir_float
        
        # Subtract projection to get orthogonal component
        orthogonal_noise = noise - projection
        
        # Rescale to maintain similar magnitude
        original_magnitude = noise.abs().mean()
        orthogonal_magnitude = orthogonal_noise.abs().mean() + 1e-8
        orthogonal_noise *= (original_magnitude / orthogonal_magnitude)
        
        return orthogonal_noise
