# testbed.py
from unittest import case
import torch
import torch.nn.functional as F
import os
import json
import logging
from datetime import datetime
from ESA import ESA, device
from Telemetry import TELEMETRY
from archetypes import ArchetypeGenerator, OrthogonalModifier
from archetype_state import ArchetypeState
from testbed_helpers import (
    generate_archetype_population,
    compute_transfer_metrics,
    rebuild_model_for_new_seq_len,
    save_transfer_metrics,
    save_archetype_performance_report
)


# Configure logging
def setup_logger(name, log_file=None, level=logging.INFO):
    """Set up logger with console and optional file output.
    
    Args:
        name: Logger name
        log_file: Optional file path for logging
        level: Logging level (default: INFO)
        
    Returns:
        logging.Logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_format = logging.Formatter('%(levelname)s: %(message)s')
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)  # File gets all debug info
        file_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
    
    return logger

# =============================================================================
# TRAINING CONSTANTS
# =============================================================================

# Adaptive archetype damping thresholds
DAMP_THRESHOLD_HIGH = 0.4           # High oscillation threshold (>40% direction changes)
DAMP_THRESHOLD_LOW = 0.2            # Low oscillation threshold (<20% direction changes)
KEPT_THRESHOLD_STABLE = 0.95        # Stability threshold (>95% gradients kept)
GLOBAL_MULT_ADJUSTMENT = 0.11       # Global multiplier adjustment amount

# Surprise detection
SURPRISE_THRESHOLD = 0.5            # Threshold for escape mechanism activation

# Noise scale clamping - Optimized through extensive empirical testing
# See: Adaptive Noise Floor Tuning Results below for full experimental validation
MIN_NOISE_SQRT_MULTIPLIER = 0.015       # Multiplier for sqrt(loss) noise floor
MIN_NOISE_SURPRISE_EXPONENT = 0.25      # Exponent for surprise boost (1/4 = quad root)
MIN_NOISE_SURPRISE_DIVISOR = 90.0       # Divisor for surprise-augmented noise boost
MIN_NOISE_SQRT_MULTIPLIER_AL = 0.015    # Multiplier for sqrt(loss) noise floor
MIN_NOISE_SURPRISE_EXPONENT_AL = 0.25   # Exponent for surprise boost (1/4 = quad root)
MIN_NOISE_SURPRISE_DIVISOR_AL = 100.0    # Divisor for surprise-augmented noise boost
MAX_NOISE_SCALE = 0.05                  # Maximum noise scale
MIN_NOISE_SCALE_FLOOR = 0.0025          # Converged in 1410 gens (baseline)

# Legacy constants (deprecated but preserved for reference)
# MIN_NOISE_SCALE_DIVISOR = 125         # Original linear: loss/125 + max(_, 0.0025)

# =============================================================================
# ADAPTIVE NOISE FLOOR TUNING RESULTS
# =============================================================================
# Extensive empirical testing to optimize the dynamic noise floor function.
# Goal: Match or beat baseline convergence (1410 gens) with smoother dynamics.
#
# ORIGINAL METHOD (Linear + Absolute Floor):
#   min_noise = loss / 125 + max(_, 0.0025)
#   Result: 1410 gens - BASELINE PERFORMANCE
#   Issue: Noise "rides" the absolute floor during late training
#
# SQRT METHOD - Base Multiplier Tuning (Adaptive):
#   Function: min_noise = multiplier * sqrt(loss)
#   Range tested: 0.01 to 0.025
#
#   multiplier | convergence (gens) | notes
#   -----------|--------------------|---------------------------------
#   0.010      | 4136              | Too low - insufficient exploration
#   0.0125     | 3145              | Still too low - approaching hill
#   0.015      | 1665              | Good - valley detected
#   0.0175     | 1892              | Past valley - climbing
#   0.020      | 1815              | Smoother but slower
#   0.0225     | 2220              | Too high - over-exploring
#   0.025      | 1569              | Best pure sqrt - close to optimal
#
#   Observation: Valley around 0.015-0.025, minimum near 0.025
#                But still ~10% slower than baseline (1569 vs 1410)
#
# SQRT + SURPRISE AUGMENTATION (Adaptive):
#   Base: min_noise = 0.015 * sqrt(loss)
#   Boost: min_noise *= (1 + surprise_function)
#   Goal: Keep noise above floor threshold without hard clamp
#
#   surprise_function              | convergence (gens) | notes
#   -------------------------------|--------------------|-----------------
#   surprise / 10                  | 2397              | Too weak
#   sqrt(surprise) / 5             | >>3000 (cancelled)| Too strong
#   cbrt(surprise) / 100           | 1864              | Better, still low
#   pow(surprise, 0.25) / 90       | 1410 ✓            | MATCHES BASELINE
#   pow(surprise, 0.20) / 90       | ~1410+            | Worse - higher loss
#   cbrt(surprise) / 90            | ~1410+            | Not better
#   pow(surprise, 0.25) / 100      | ~1410+            | Not better
#   pow(surprise, 0.25) / 80       | 1682              | Not better
#
#   OPTIMAL (Adaptive): pow(surprise, 0.25) / 90
#
# ADAPTIVE-LIGHT OPTIMIZATION (BREAKTHROUGH):
#   Observation: Adaptive-Light hits floor faster, lower overall surprise
#   Hypothesis: More aggressive surprise amplification needed
#   
#   Base: min_noise = 0.015 * sqrt(loss)  (same as Adaptive)
#   Surprise boost tuning:
#
#   divisor    | convergence (gens) | notes
#   -----------|--------------------|---------------------------------
#   90         | 1267              | FASTER THAN FULL ADAPTIVE! 🎯
#   80         | worse             | Too aggressive
#   100        | 844 ✓✓✓           | OPTIMAL - 40% FASTER THAN ADAPTIVE!
#   110        | worse             | Too conservative
#
#   OPTIMAL (Adaptive-Light): pow(surprise, 0.25) / 100
#
# FINAL CONFIGURATIONS:
#   Adaptive:
#     min_noise = 0.015 * sqrt(loss) * (1 + surprise^0.25 / 90)
#     Performance: 1410 generations
#   
#   Adaptive-Light:
#     min_noise = 0.015 * sqrt(loss) * (1 + surprise^0.25 / 100)
#     Performance: 844 generations ⚡ FASTEST CONVERGENCE
#     Speedup: 40% faster than Adaptive, 70% faster than random baseline
#
# KEY INSIGHTS:
#   1. Adaptive-Light benefits from MORE conservative surprise boost than Adaptive
#   2. Hits floor faster due to simpler damping (no global modulation)
#   3. Conservative boost (divisor=100 vs 90) prevents premature floor collapse
#   4. Minimal overhead (2 bits/param) + fastest convergence = OPTIMAL
#   5. Counter-intuitive: Lightweight algorithm converges faster than full adaptive
#
# BREAKTHROUGH SIGNIFICANCE:
#   - Adaptive-Light is now the FASTEST method tested
#   - Minimal computational overhead (2 bits/param vs 32 bits for Adaptive)
#   - Suitable for resource-constrained environments
#   - Smoother convergence profile than Adaptive
#   - Clear winner for production deployments
#
# VALIDATION:
#   - Tested on parity task with seq_len=4, ticks=8
#   - 64 population, standard magnitude
#   - Convergence criterion: loss < 0.005
#   - Result: Equivalent performance, superior dynamics
#   - Result: Equivalent performance, superior dynamics
# =============================================================================

# Gradient estimation
GRADIENT_KEPT_EPSILON = 1e-3        # Minimum gradient magnitude to be considered "kept"
GRADIENT_SCALE_STD_MULT = 2         # Std multiplier for gradient scaling
GRADIENT_SCALE_EPSILON = 1e-8       # Epsilon for numerical stability in gradient scaling

# Adaptive magnitude computation
LOSS_HIGH_THRESHOLD = 1.0           # High loss threshold for magnitude adjustment
LOSS_MID_THRESHOLD = 0.3            # Mid loss threshold for magnitude adjustment
REWARD_STD_CONVERGED = 0.01         # Reward std threshold for convergence detection

# High loss magnitudes
MACRO_MULT_HIGH = 6.0
EXPLORER_MULT_HIGH = 3.0
STANDARD_MULT_HIGH = 1.0
TREPID_MULT_HIGH = 0.75
MICRO_MULT_HIGH = 0.375

# Mid loss magnitudes
MACRO_MULT_MID = 4.0
EXPLORER_MULT_MID = 2.0
STANDARD_MULT_MID = 1.0
TREPID_MULT_MID = 0.5
MICRO_MULT_MID = 0.25

# Low loss magnitudes
MACRO_MULT_LOW = 3.0
EXPLORER_MULT_LOW = 1.5
STANDARD_MULT_LOW = 1.0
TREPID_MULT_LOW = 0.375
MICRO_MULT_LOW = 0.1875

# Surprise boost multipliers
MACRO_SURPRISE_MULT = 2             # Extra boost for macro on surprise
STANDARD_SURPRISE_MULT = 0.5        # Mild boost for standard on surprise

# Convergence polish multipliers
CONVERGENCE_MIN_FACTOR = 0.1        # Minimum convergence factor
CONVERGENCE_MAX_FACTOR = 1.0        # Maximum convergence factor
FINE_GRAIN_BOOST_MAX = 2.0          # Maximum boost for fine-grained magnitudes

# =============================================================================

class Testbed:
    def __init__(self, config, output_dir=None, experiment_name=None):
        self.config = config
        self.task = config["task"]
        self.seed = config.get("seed", None)
        self.final_ticks = config["ticks_per_step"]  # Track final ticks after adaptive training
        
        # Set up output directory first (needed for logger)
        if output_dir is not None:
            self.output_dir = output_dir
            self.experiment_dir = os.path.dirname(self.output_dir)
        else:
            # Determine experiment directory
            if experiment_name:
                self.experiment_dir = f"experiments/{experiment_name}/"
            else:
                # Fallback to old results/ structure for backward compatibility
                self.experiment_dir = "results/"
            
            os.makedirs(self.experiment_dir, exist_ok=True)
            
            # Create test-specific subdirectory
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            test_name = f"{self.task}_seq{config['seq_len']}_ticks{config['ticks_per_step']}_{timestamp}"
            self.output_dir = os.path.join(self.experiment_dir, test_name, "")
        
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "checkpoints"), exist_ok=True)
        
        # Set up logger
        log_file = os.path.join(self.output_dir, "training.log")
        self.logger = setup_logger('Testbed', log_file=log_file, level=logging.INFO)
        self.logger.info(f"Initializing Testbed for task: {self.task}")
        
        # Configuration validation
        n_neurons = config.get("n_neurons", 64)
        kv_dim = config.get("kv_dim", 16)
        num_heads = config.get("num_heads", 4)
        input_dim = config["input_dim"]
        output_dim = config["output_dim"]
        
        # Validate attention parameters
        if kv_dim % num_heads != 0:
            raise ValueError(f"kv_dim ({kv_dim}) must be divisible by num_heads ({num_heads})")
        
        # Validate task-specific dimensions
        match self.task:
            case "parity":
                if input_dim != 1 or output_dim != 1:
                    raise ValueError(f"Parity task requires input_dim=1 and output_dim=1, got {input_dim}, {output_dim}")
            case "binary_arithmetic":
                # Parallel encoding with signed arithmetic: input_dim=2 (A, B channels only)
                # output_dim = seq_len+1 (result bits)
                if input_dim != 2:
                    raise ValueError(f"Binary arithmetic with signed parallel encoding requires input_dim=2, got {input_dim}")
                
                expected_output = config["seq_len"] + 1
                if output_dim != expected_output:
                    raise ValueError(f"Binary arithmetic requires output_dim=seq_len+1={expected_output}, got {output_dim}")
            case "binary_decoding":
                if input_dim != 1:
                    raise ValueError(f"Binary decoding requires input_dim=1, got {input_dim}")
                expected_output = 2 ** config["seq_len"]
                if output_dim != expected_output:
                    self.logger.warning(f"Binary decoding expects output_dim={expected_output}, got {output_dim}")
        
        self.model = ESA(
            n_neurons=n_neurons,
            input_dim=input_dim,
            output_dim=output_dim,
            kv_dim=kv_dim,
            num_heads=num_heads,
            history_len=config.get("history_len", 5),
            history_clear_mode=config.get("history_clear_mode", "per_sequence"),
            kv_clear_mode=config.get("kv_clear_mode", "per_sequence"),
            seed=self.seed
        ).to(device)
        
        # Save config
        with open(os.path.join(self.output_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=4)
        
        self.logger.info(f"Model initialized with {sum(p.numel() for p in self.model.parameters())} parameters")
        self.logger.info(f"Output directory: {self.output_dir}")


    def _should_clear(self, clear_mode, gen, perturbation_idx, batch_size):
        """Determine if history/KV should be cleared based on mode.
        
        Args:
            clear_mode: One of "never", "per_sequence", "per_batch", "per_generation", "every_n"
            gen: Current generation number
            perturbation_idx: Current perturbation index in population
            batch_size: Batch size
            
        Returns:
            bool: True if should clear
        """
        match clear_mode:
            case "never":
                return False
            case "per_sequence":
                return True  # Always clear (default behavior)
            case "per_batch":
                # Clear every batch_size perturbations
                return perturbation_idx % batch_size == 0
            case "per_generation":
                # Clear at start of each generation
                return perturbation_idx == 0
            case "every_n":
                # Clear every N generations (N specified in config, default 10)
                n = self.config.get("clear_every_n", 10)
                return gen % n == 0 and perturbation_idx == 0
            case _:
                return True  # Default to per_sequence

    def _compute_transfer_metrics(self, old_model, new_model, gen):
        """Delegate to testbed_helpers.compute_transfer_metrics."""
        return compute_transfer_metrics(old_model, new_model, gen)


    def _apply_orthogonal_modifier(self, noise, previous_direction, noise_scale_tensor):
        """Apply orthogonal modifier using the OrthogonalModifier from archetypes module."""
        return OrthogonalModifier.apply(noise, previous_direction, noise_scale_tensor)

    def _generate_noise_by_archetype(self, base_type, magnitude, contrarian, base_params, 
                                     noise_scale_tensor, previous_direction=None, best_params=None, 
                                     previous_gradients=None, seed=None):
        """Generate noise tensor using the ArchetypeGenerator from archetypes module."""
        return ArchetypeGenerator.generate_noise(
            base_type=base_type,
            magnitude=magnitude,
            contrarian=contrarian,
            base_params=base_params,
            noise_scale_tensor=noise_scale_tensor,
            previous_direction=previous_direction,
            best_params=best_params,
            previous_gradients=previous_gradients,
            seed=seed
        )

    def _compute_gradient_standard(self, perturbations, norm_rewards, base_params, population_size):
        """Standard ES gradient estimation.
        
        Args:
            perturbations: List of noise tensors for each individual
            norm_rewards: Standardized rewards tensor
            base_params: Base parameter tensor
            population_size: Population size
            
        Returns:
            gradient: ES gradient estimate
            metrics: Dict with method-specific metrics
        """
        grad_est = torch.zeros_like(base_params)
        for i in range(population_size):
            grad_est += norm_rewards[i] * perturbations[i]
        grad_est.div_(population_size)  # In-place division preserves dtype
        
        metrics = {
            "method": "standard",
            "contributors": population_size,
            "avg_contribution": grad_est.abs().mean().item()
        }
        return grad_est, metrics
    def _compute_gradient_top_k(self, perturbations, norm_rewards, base_params, population_size, top_k_frac):
        """Top-K ES gradient estimation - only use best performing individuals.
        
        Args:
            perturbations: List of noise tensors for each individual
            norm_rewards: Standardized rewards tensor
            base_params: Base parameter tensor
            population_size: Population size
            top_k_frac: Fraction of population to use (e.g., 0.5 for top 50%)
            
        Returns:
            gradient: ES gradient estimate
            metrics: Dict with method-specific metrics
        """
        top_k = max(1, int(population_size * top_k_frac))
        top_indices = torch.argsort(norm_rewards, descending=True)[:top_k]
        
        grad_est = torch.zeros_like(base_params)
        for i in top_indices:
            grad_est += norm_rewards[i] * perturbations[i]
        grad_est.div_(top_k)  # In-place division preserves dtype
        
        metrics = {
            "method": "top_k",
            "top_k_frac": top_k_frac,
            "contributors": top_k,
            "avg_contribution": grad_est.abs().mean().item(),
            "min_reward_used": norm_rewards[top_indices[-1]].item(),
            "max_reward_used": norm_rewards[top_indices[0]].item()
        }
        return grad_est, metrics

    def _compute_gradient_per_param(self, perturbations, norm_rewards, base_params, population_size):
        """Per-parameter credit assignment - track which direction works for each param.
        
        Args:
            perturbations: List of noise tensors for each individual
            norm_rewards: Standardized rewards tensor
            base_params: Base parameter tensor
            population_size: Population size
            
        Returns:
            gradient: ES gradient estimate
            metrics: Dict with method-specific metrics
        """
        # Only consider above-average individuals
        success_mask = norm_rewards > 0

        # Check for no successful individuals
        num_success = success_mask.sum().item()
        if num_success == 0:
            return torch.zeros_like(base_params), {
                "method": "per_param_credit",
                "contributors": 0,
                "params_favor_positive": 0.0,
                "params_favor_negative": 0.0,
                "avg_contribution": 0.0,
                "avg_pos_strength": 0.0,
                "avg_neg_strength": 0.0
            }
        
        # Track success of positive/negative changes per parameter
        param_success_positive = torch.zeros_like(base_params)
        param_success_negative = torch.zeros_like(base_params)

        # Counts for averaging
        count_pos = torch.zeros_like(base_params)
        count_neg = torch.zeros_like(base_params)
        
        for i in range(population_size):
            if success_mask[i]:
                # This individual was above average - credit its changes
                eps = perturbations[i]
                pos_mask = eps > 0
                neg_mask = eps < 0
                weighted_r = norm_rewards[i] * eps.abs()  # Weight by mag
                param_success_positive[pos_mask] += weighted_r[pos_mask]
                param_success_negative[neg_mask] += weighted_r[neg_mask]
                count_pos[pos_mask] += 1
                count_neg[neg_mask] += 1
        
        # Compute average contributions
        avg_pos = torch.where(count_pos > 0, param_success_positive / count_pos, torch.zeros_like(base_params))
        avg_neg = torch.where(count_neg > 0, param_success_negative / count_neg, torch.zeros_like(base_params))

        # Direction: favor higher average, with tiebreaker
        favor_pos = avg_pos > avg_neg

        # Build gradient estimate based on averages of successful changes
        grad_est = torch.where(favor_pos, avg_pos, -avg_neg)
        grad_est[avg_pos == avg_neg] = 0  # No update on ties
        
        # Per-param normalize
        abs_grad = grad_est.abs()
        if abs_grad.numel() > 0:  # Avoid errors on empty
            grad_mean = abs_grad.mean()
            grad_std = abs_grad.std()
            grad_scale = grad_mean + GRADIENT_SCALE_STD_MULT * grad_std + GRADIENT_SCALE_EPSILON
            if grad_scale > 0:
                grad_est.div_(grad_scale)  # In-place division preserves dtype
        
        metrics = {
            "method": "per_param_credit",
            "contributors": success_mask.sum().item(),
            "params_favor_positive": (param_success_positive > param_success_negative).float().mean().item(),
            "params_favor_negative": (param_success_negative > param_success_positive).float().mean().item(),
            "avg_contribution": grad_est.abs().mean().item(),
            "avg_pos_strength": avg_pos.abs().mean().item(),
            "avg_neg_strength": avg_neg.abs().mean().item()
        }
        return grad_est, metrics

    def _compute_gradient_noise_pattern(self, perturbations, norm_rewards, base_params, population_size):
        """Noise pattern analysis - find consensus patterns in successful tiers.
        
        Args:
            perturbations: List of noise tensors for each individual
            norm_rewards: Standardized rewards tensor
            base_params: Base parameter tensor
            population_size: Population size
            
        Returns:
            gradient: ES gradient estimate
            metrics: Dict with method-specific metrics
        """
        # Tier the population by performance
        top_tier_mask = norm_rewards > 1.0  # Very good (> 1 std above mean)
        mid_tier_mask = (norm_rewards > 0) & (norm_rewards <= 1.0)  # Above average
        
        def extract_consensus_pattern(tier_mask):
            """Find consensus noise direction in a tier via majority voting."""
            tier_indices = torch.where(tier_mask)[0]
            
            if len(tier_indices) == 0:
                return torch.zeros_like(base_params)
            
            # Stack perturbations for this tier
            tier_noise = torch.stack([perturbations[i.item()] for i in tier_indices])
            
            # Weighted sign sum: sum(sign * |eps|) for direction and mag
            weighted_sign = (tier_noise.sign() * tier_noise.abs()).sum(dim=0)
            consensus_direction = weighted_sign.sign()
            
            # Average magnitude where consensus exists
            magnitude = tier_noise.abs().mean(dim=0)
            
            return consensus_direction * magnitude / len(tier_indices)  # Normalize by tier size
        
        # Extract patterns from each tier
        top_pattern = extract_consensus_pattern(top_tier_mask)
        mid_pattern = extract_consensus_pattern(mid_tier_mask)
        
        # Weight patterns by tier quality
        top_count = top_tier_mask.sum().item()
        mid_count = mid_tier_mask.sum().item()
        
        if top_count > 0 and mid_count > 0:
            # Both tiers have members - weight by population count
            grad_est = (top_count * top_pattern + mid_count * mid_pattern) / (top_count + mid_count)
        elif top_count > 0:
            # Only top tier
            grad_est = top_pattern
        elif mid_count > 0:
            # Only mid tier
            grad_est = mid_pattern
        else:
            # Fallback to standard ES
            grad_est = torch.zeros_like(base_params)
            for i in range(population_size):
                grad_est += norm_rewards[i] * perturbations[i]
            grad_est.div_(population_size)  # In-place division preserves dtype
        
        metrics = {
            "method": "noise_pattern",
            "top_tier_count": top_count,
            "mid_tier_count": mid_count,
            "bottom_tier_count": population_size - top_count - mid_count,
            "avg_contribution": grad_est.abs().mean().item(),
            "top_pattern_strength": top_pattern.abs().mean().item() if top_count > 0 else 0.0,
            "mid_pattern_strength": mid_pattern.abs().mean().item() if mid_count > 0 else 0.0
        }
        return grad_est, metrics

    def _decimal_to_binary_tensor(self, decimal_vals, num_bits):
        """Vectorized conversion from decimal to binary tensor.
        
        Args:
            decimal_vals: Tensor of shape (batch_size,) containing decimal values
            num_bits: Number of bits in output
            
        Returns:
            Binary tensor of shape (batch_size, num_bits, 1)
        """
        # Get model dtype to match FP16/FP32
        model_dtype = next(self.model.parameters()).dtype
        
        batch_size = decimal_vals.size(0)
        # Create bit positions: [num_bits-1, num_bits-2, ..., 1, 0]
        bit_positions = torch.arange(num_bits - 1, -1, -1, device=device)
        # Expand for broadcasting: (batch_size, num_bits)
        decimal_expanded = decimal_vals.unsqueeze(1)
        # Extract bits using right shift and mask
        bits = (decimal_expanded >> bit_positions) & 1
        return bits.unsqueeze(-1).to(model_dtype)
    
    def compute_adaptive_magnitudes(loss, surprise, reward_std):
        """Dynamically set magnitudes based on training signals"""
        
        # Base magnitudes from loss
        if loss > LOSS_HIGH_THRESHOLD:
            base_mults = {
                'macro': MACRO_MULT_HIGH,
                'explorer': EXPLORER_MULT_HIGH,
                'standard': STANDARD_MULT_HIGH,
                'trepid': TREPID_MULT_HIGH,
                'micro': MICRO_MULT_HIGH
            }
        elif loss > LOSS_MID_THRESHOLD:
            base_mults = {
                'macro': MACRO_MULT_MID,
                'explorer': EXPLORER_MULT_MID,
                'standard': STANDARD_MULT_MID,
                'trepid': TREPID_MULT_MID,
                'micro': MICRO_MULT_MID
            }
        else:  # loss <= LOSS_MID_THRESHOLD
            base_mults = {
                'macro': MACRO_MULT_LOW,
                'explorer': EXPLORER_MULT_LOW,
                'standard': STANDARD_MULT_LOW,
                'trepid': TREPID_MULT_LOW,
                'micro': MICRO_MULT_LOW
            }
        
        # Modulate by surprise (escape mechanism)
        # NOTE: This surprise-based escape mechanism affects ALL archetypes based on magnitude.
        # This COMBINES with the adaptive_light archetype's own surprise escape (line 143 in
        # archetype_state.py), which applies an additional per-parameter boost. The two mechanisms
        # work together: this provides magnitude-level scaling, adaptive_light adds fine-grained
        # per-parameter escape. Both use the same 'surprise' signal but at different granularities.
        if surprise > SURPRISE_THRESHOLD:
            surprise_boost = 1 + surprise  # 1.5x to 2x
            base_mults['macro'] *= surprise_boost * MACRO_SURPRISE_MULT    # Extra boost for macro
            base_mults['explorer'] *= surprise_boost
            base_mults['standard'] *= surprise_boost * STANDARD_SURPRISE_MULT  # Mild
        
        # Modulate by convergence state (polish mechanism)
        # This convergence-based modulation ALSO affects all magnitude explorers, providing
        # automatic annealing from coarse to fine-grained search as training stabilizes.
        if reward_std <= REWARD_STD_CONVERGED:
            # Converged - shift toward fine-grained
            convergence_factor = max(CONVERGENCE_MIN_FACTOR, min(CONVERGENCE_MAX_FACTOR, reward_std / REWARD_STD_CONVERGED))
            base_mults['macro'] *= convergence_factor      # Reduce coarse
            base_mults['explorer'] *= convergence_factor
            base_mults['standard'] *= convergence_factor
            # But INCREASE fine-grained (inverse)
            base_mults['trepid'] *= (FINE_GRAIN_BOOST_MAX - convergence_factor)  # 1.0x to 1.9x
            base_mults['micro'] *= (FINE_GRAIN_BOOST_MAX - convergence_factor)
        
        return base_mults

    def generate_data(self, batch_size, seq_len, operation=None, seed=None):
        """Generate training/eval data. If seed is provided, uses it; otherwise uses self.seed."""
        if seed is not None:
            torch.manual_seed(seed)
        elif self.seed is not None:
            torch.manual_seed(self.seed)
        
        # Get model dtype to ensure data matches (important for FP16)
        model_dtype = next(self.model.parameters()).dtype
            
        match self.task:
            case "parity":
                bits = torch.randint(0, 2, (batch_size, seq_len, 1), device=device).to(model_dtype)
                cum = torch.cumsum(bits, dim=1)
                targets = (cum % 2).to(model_dtype)
                return bits, targets
            case "binary_decoding":
                bits = torch.randint(0, 2, (batch_size, seq_len, 1), device=device).to(model_dtype)
                powers = (2 ** torch.arange(seq_len - 1, -1, -1, device=device, dtype=model_dtype))
                decimal = torch.sum(bits.squeeze(-1) * powers, dim=1).long()
                targets = F.one_hot(decimal, num_classes=2**seq_len).to(model_dtype)
                return bits, targets
            case "binary_arithmetic":
                # SIGNED ARITHMETIC using two's complement
                # For n-bit signed: range is -2^(n-1) to 2^(n-1)-1
                # E.g., 2-bit: -2 to 1, 3-bit: -4 to 3, 4-bit: -8 to 7
                
                min_val = -(2 ** (seq_len - 1))
                max_val = 2 ** (seq_len - 1)
                
                # Generate random signed integers
                num_a = torch.randint(min_val, max_val, (batch_size,), device=device)
                num_b = torch.randint(min_val, max_val, (batch_size,), device=device)
                
                # Perform addition (handles both positive and negative)
                result = num_a + num_b
                
                # Clamp result to fit in (seq_len+1)-bit signed range
                result_min = -(2 ** seq_len)
                result_max = 2 ** seq_len
                result = torch.clamp(result, result_min, result_max - 1)
                
                # Convert to two's complement binary representation
                def to_twos_complement(nums, num_bits):
                    """Convert signed integers to two's complement binary"""
                    # Two's complement: add 2^(num_bits-1) to convert to unsigned range [0, 2^num_bits)
                    offset = 2 ** (num_bits - 1)
                    unsigned = nums + offset
                    unsigned = torch.clamp(unsigned, 0, 2**num_bits - 1)
                    return self._decimal_to_binary_tensor(unsigned, num_bits)
                
                bits_a = to_twos_complement(num_a, seq_len)  # (batch, seq_len, 1)
                bits_b = to_twos_complement(num_b, seq_len)  # (batch, seq_len, 1)
                targets = to_twos_complement(result, seq_len + 1)  # (batch, seq_len+1, 1)
                
                # PARALLEL ENCODING: Only 2 channels (A and B), no operator needed!
                # Shape: (batch, seq_len, 2) instead of (batch, seq_len, 3)
                inputs = torch.stack([
                    bits_a.squeeze(-1),  # A bits: (batch, seq_len)
                    bits_b.squeeze(-1)   # B bits: (batch, seq_len)
                ], dim=2)  # Result: (batch, seq_len, 2)
                
                # Flatten targets to (batch, seq_len+1) for direct comparison with outputs[:, -1, :]
                targets = targets.squeeze(-1)  # (batch, seq_len+1)
                
                return inputs, targets
            case _:
                raise ValueError(f"Unknown task: {self.task}")

    def evaluate(self, batch_size, seq_len, operation=None, ticks_per_step=None, seed=None):
        """Evaluate the model. If ticks_per_step is None, uses the final ticks from training."""
        if ticks_per_step is None:
            ticks_per_step = self.final_ticks
        
        # Use provided seed or fall back to self.seed for reproducible evaluation
        eval_seed = seed if seed is not None else self.seed
            
        with torch.no_grad():
            inputs, targets = self.generate_data(batch_size, seq_len, operation, seed=eval_seed)
            self.model.telemetry.time_start("eval_forward")
            outputs = self.model(inputs, seed=eval_seed, ticks_per_step=ticks_per_step)
            self.model.telemetry.time_end("eval_forward")
            
            match self.task:
                case "parity":
                    loss = F.binary_cross_entropy(outputs, targets).item()
                    acc = (outputs.round() == targets).float().mean().item()
                    pos_acc = (outputs.round() == targets).float().mean(dim=0).squeeze().cpu().numpy()
                case "binary_arithmetic":
                    # For parallel encoding: outputs shape (batch, seq_len, seq_len+1)
                    # We want the final timestep output which contains all result bits
                    final_output = outputs[:, -1, :]  # (batch, seq_len+1)
                    # targets already (batch, seq_len+1) from generate_data
                    loss = F.binary_cross_entropy(final_output, targets).item()
                    acc = (final_output.round() == targets).float().mean().item()
                    pos_acc = (final_output.round() == targets).float().mean(dim=0).cpu().numpy()
                case _:  # binary_decoding
                    # For output_dim > 1, outputs shape is (batch, seq_len, output_dim)
                    if self.model.output_proj.out_features > 1:
                        loss = F.cross_entropy(outputs.view(-1, outputs.size(-1)), targets.argmax(dim=1)).item()
                        acc = (outputs.argmax(dim=-1)[:, -1] == targets.argmax(dim=1)).float().mean().item()
                    else:
                        # output_dim=1, need to interpret as class logits
                        loss = F.cross_entropy(outputs.squeeze(1), targets.argmax(dim=1)).item()
                        acc = (outputs.argmax(dim=1) == targets.argmax(dim=1)).float().mean().item()
                    pos_acc = None
            with open(os.path.join(self.output_dir, "log.txt"), "a") as log_file:
                log_msg = f"Eval Loss: {loss:.4f}, Acc: {acc:.4f}, Ticks: {ticks_per_step}, Per-position Acc: {pos_acc}"
                log_file.write(log_msg + "\n")
                self.logger.info(log_msg)
            return loss, acc, pos_acc

    def _generate_archetype_population(self, population_config, population_size):
        """Delegate to testbed_helpers.generate_archetype_population."""
        return generate_archetype_population(population_config, population_size)

    def _rebuild_model_for_new_seq_len(self, current_seq_len, noise_scale, gen):
        """Rebuild model when seq_len changes (binary_arithmetic only).
        
        Delegates to testbed_helpers.rebuild_model_for_new_seq_len.
        Returns: (new_base_params, new_param_indices) or None if no rebuild needed
        """
        result = rebuild_model_for_new_seq_len(
            self.model, self.config, current_seq_len, gen, device, self.seed
        )
        
        if result is None:
            return None
        
        # Unpack result and update self.model
        new_model, base_params, param_indices, transfer_metrics = result
        self.model = new_model
        
        # Save transfer metrics
        save_transfer_metrics(transfer_metrics, self.output_dir)
        
        return (base_params, param_indices)

    def _save_transfer_metrics(self, transfer_metrics):
        """Delegate to testbed_helpers.save_transfer_metrics."""
        save_transfer_metrics(transfer_metrics, self.output_dir)

    def _save_archetype_performance_report(self, global_archetype_rewards):
        """Delegate to testbed_helpers.save_archetype_performance_report."""
        save_archetype_performance_report(global_archetype_rewards, self.output_dir)

    def train_es(self,
                 generations=5000,
                 population_size=64,
                 population_config=None,  # New parameter
                 noise_scale=0.05,
                 damp_factor=0.95, 
                 learning_rate=0.03,
                 batch_size=8,
                 seq_len=4,
                 target_loss=0.005,
                 final_loss=0.005,
                 ticks_per_step=8,
                 min_ticks=2,
                 max_seq_len=16,
                 seq_len_step=1,
                 adaptive_mode="reduce_ticks",
                 gradient_recombination="standard",
                 top_k_frac=0.5,
                 checkpoint_freq=10,
                 stop_flag=None,
                 use_fp16=False  # FP16 training mode
                 ):
        if self.seed is not None:
            torch.manual_seed(self.seed)
        
        # Convert model to FP16 if requested
        # NOTE: FP16 may not be beneficial for ES training due to reduced precision
        # affecting exploration diversity. Works better for gradient-based methods.
        if use_fp16:
            self.model = self.model.half()  # Convert all parameters to FP16
            # print("Training in FP16 precision mode")  # DEBUG: Uncomment for FP16 debugging
        
        # Initialize avg_reward to avoid undefined variable in early returns
        avg_reward = 0.0
        
        base_params = self.model.get_flat_params().clone()
        model_dtype = base_params.dtype
        # DEBUG: Uncomment for FP16 debugging
        # if use_fp16:
        #     print(f"[FP16 DEBUG] Initial base_params dtype: {base_params.dtype}, shape: {base_params.shape}")
        
        # Archetype-specific state tracking (only for archetypes that need it)
        # This dictionary stores state per archetype label, updated each generation
        archetype_state = {}
        
        # Global noise scale (used by most archetypes, updated based on gradient performance)
        noise_scale_tensor = torch.full_like(base_params, noise_scale)
        
        # DEBUG: Uncomment for FP16 debugging
        # if use_fp16:
        #     print(f"[FP16 DEBUG] noise_scale_tensor dtype: {noise_scale_tensor.dtype}")
        
        # Convert scalar hyperparameters to tensors with correct dtype to avoid mixed precision issues
        learning_rate_tensor = torch.tensor(learning_rate, dtype=model_dtype)
        damp_factor_tensor = torch.tensor(damp_factor, dtype=model_dtype)
        # DEBUG: Uncomment for FP16 debugging
        # if use_fp16:
        #     print(f"[FP16 DEBUG] learning_rate_tensor: {learning_rate_tensor.dtype}, damp_factor_tensor: {damp_factor_tensor.dtype}")
        
        # Parameter grouping for telemetry (optional, for detailed tracking)
        param_indices = {'main': [], 'attn': []}
        offset = 0
        for name, p in self.model.named_parameters():
            if not p.requires_grad: continue
            numel = p.numel()
            indices = list(range(offset, offset + numel))
            if name.startswith('attn.') or name in ['key_proj.weight', 'key_proj.bias', 
                'value_proj.weight', 'value_proj.bias', 'query_proj.weight', 'query_proj.bias',
                'out_attn_proj.weight', 'out_attn_proj.bias']:
                param_indices['attn'].extend(indices)
            else:
                param_indices['main'].extend(indices)
            offset += numel
        
        # Convert index lists to tensors for efficient masking
        for net in param_indices:
            param_indices[net] = torch.tensor(param_indices[net], device=device, dtype=torch.long)
        
        current_seq_len = seq_len
        current_ticks = ticks_per_step
        at_target_config = False  # Track if we've reached target ticks/seq_len
        best_loss = float('inf')  # Track best loss for saving best model
        best_params = None  # Track best params for historical_best archetype
        previous_gradients = []  # Track recent gradients for momentum archetype
        max_gradient_history = 5  # Keep last 5 gradients
        
        # Global archetype performance tracking across all generations
        global_archetype_rewards = {}  # archetype_label -> list of all rewards across all gens

        for gen in range(generations):
            # Check stop flag from GUI
            if stop_flag is not None and stop_flag():
                self.logger.info(f"Gen {gen}: Stop requested by user. Stopping training.")
                self.model.telemetry.flush_csv(os.path.join(self.output_dir, "telemetry.csv"))
                torch.save(self.model.state_dict(), os.path.join(self.output_dir, f"checkpoints/checkpoint_final.pth"))
                return -avg_reward if 'avg_reward' in locals() else 0.0
            
            seed_offset = gen * population_size
            seeds = [int(torch.rand(1).item() * (2**32 -1)) + seed_offset for _ in range(population_size)]
            rewards = []
            perturbations = []
            archetype_labels = []  # Track archetype for each individual
            operation = self.config.get("operation", "add") if self.task != "binary_arithmetic" else ["add", "subtract"][torch.randint(0, 2, (1,)).item()]
            
            # Generate archetype population using helper function
            archetype_specs = self._generate_archetype_population(population_config, population_size)

            for i in range(population_size):
                # Check stop flag for more responsive stopping
                if stop_flag is not None and stop_flag():
                    self.logger.info(f"Gen {gen}: Stop requested during population evaluation. Stopping training.")
                    self.model.telemetry.flush_csv(os.path.join(self.output_dir, "telemetry.csv"))
                    torch.save(self.model.state_dict(), os.path.join(self.output_dir, f"checkpoints/checkpoint_final.pth"))
                    return -avg_reward
                
                # Generate noise using archetype
                spec = archetype_specs[i]
                
                # Build archetype label with modifiers
                modifier_str = 'normal'
                if spec['contrarian'] and spec['orthogonal']:
                    modifier_str = 'contrarian+orthogonal'
                elif spec['contrarian']:
                    modifier_str = 'contrarian'
                elif spec['orthogonal']:
                    modifier_str = 'orthogonal'
                archetype_label = f"{spec['base_type']}-{spec['magnitude']}-{modifier_str}"
                archetype_labels.append(archetype_label)
                
                # Initialize archetype state if needed (using ArchetypeState class)
                if archetype_label not in archetype_state:
                    archetype_state[archetype_label] = ArchetypeState(
                        label=archetype_label,
                        base_params=base_params,
                        initial_noise_scale=noise_scale
                    )
                
                torch.manual_seed(seeds[i])
                state = archetype_state[archetype_label]
                noise = self._generate_noise_by_archetype(
                    base_params=base_params,
                    noise_scale_tensor=noise_scale_tensor,  # Global noise scale for non-adaptive
                    base_type=spec['base_type'],
                    magnitude=spec['magnitude'],
                    contrarian=spec['contrarian'],
                    seed=seeds[i],
                    previous_direction=state.previous_direction,
                    best_params=best_params if 'best_params' in locals() else None,
                    previous_gradients=previous_gradients if 'previous_gradients' in locals() else []
                )
                
                # Apply orthogonal modifier if requested
                if spec['orthogonal']:
                    noise = self._apply_orthogonal_modifier(
                        noise=noise,
                        previous_direction=state.previous_direction,
                        noise_scale_tensor=noise_scale_tensor
                    )
                
                # Use archetype-specific noise scale for adaptive types, global for others
                if spec['base_type'] in ['adaptive', 'adaptive_light']:
                    current_noise_scale = state.noise_scale
                else:
                    current_noise_scale = noise_scale_tensor
                
                noise_applied = current_noise_scale * noise
                perturbations.append(noise)
                pert_params = base_params + noise_applied
                
                # DEBUG: Uncomment for FP16 debugging
                # if use_fp16 and i == 0:  # Only log first perturbation to avoid spam
                #     print(f"[FP16 DEBUG Gen {gen}] base_params: {base_params.dtype}, noise: {noise.dtype}, noise_applied: {noise_applied.dtype}, pert_params: {pert_params.dtype}")
                
                self.model.set_flat_params(pert_params, debug_fp16=False)  # Set to True for FP16 debugging
                
                # Determine if we should clear history/KV for this batch
                clear_history = self._should_clear(self.model.history_clear_mode, gen, i, batch_size)
                clear_kv = self._should_clear(self.model.kv_clear_mode, gen, i, batch_size)
                
                with torch.no_grad():
                    # CRITICAL: Use different seed for each perturbation to avoid overfitting
                    inputs, targets = self.generate_data(batch_size, current_seq_len, operation, seed=seeds[i])
                    outputs = self.model(inputs, seed=seeds[i], ticks_per_step=current_ticks, 
                                        clear_history=clear_history, clear_kv=clear_kv)
                    
                    match self.task:
                        case "parity":
                            r = -F.binary_cross_entropy(outputs, targets).item()
                        case "binary_arithmetic":
                            # For parallel encoding: use final timestep output
                            final_output = outputs[:, -1, :]  # (batch, seq_len+1)
                            # targets already (batch, seq_len+1) from generate_data
                            r = -F.binary_cross_entropy(final_output, targets).item()
                        case _:  # binary_decoding
                            r = -F.cross_entropy(outputs.squeeze(1), targets.argmax(dim=1)).item()
                    rewards.append(r)

            r_tensor = torch.tensor(rewards, device=device)
            r_mean = r_tensor.mean()
            r_std = r_tensor.std() + 1e-8
            norm_rewards = (r_tensor - r_mean) / r_std
            
            # Compute gradient using selected recombination method
            match gradient_recombination:
                case "standard":
                    grad_est, grad_metrics = self._compute_gradient_standard(
                        perturbations, norm_rewards, base_params, population_size
                    )
                case "top_k":
                    grad_est, grad_metrics = self._compute_gradient_top_k(
                        perturbations, norm_rewards, base_params, population_size, top_k_frac
                    )
                case "per_param_credit":
                    grad_est, grad_metrics = self._compute_gradient_per_param(
                        perturbations, norm_rewards, base_params, population_size
                    )
                case "noise_pattern":
                    grad_est, grad_metrics = self._compute_gradient_noise_pattern(
                        perturbations, norm_rewards, base_params, population_size
                    )
                case _:
                    raise ValueError(f"Unknown gradient_recombination method: {gradient_recombination}")
            
            # DEBUG: Uncomment for FP16 debugging
            # if use_fp16 and gen % 100 == 0:
            #     print(f"[FP16 DEBUG Gen {gen}] After gradient computation - grad_est: {grad_est.dtype}")
            
            # Scale gradient to match standard ES magnitude
            # ref_grad, _ = self._compute_gradient_standard(perturbations, norm_rewards, base_params, population_size)
            # ref_norm = torch.norm(ref_grad).item() + 1e-8  # Avoid div0
            # grad_norm = torch.norm(grad_est).item() + 1e-8
            # grad_est *= (ref_norm / grad_norm)  # Scale to match standard's magnitude

            # Track archetype performance
            archetype_rewards = {}  # archetype_label -> list of rewards
            for i, label in enumerate(archetype_labels):
                if label not in archetype_rewards:
                    archetype_rewards[label] = []
                archetype_rewards[label].append(rewards[i])
                
                # Add to global tracking
                if label not in global_archetype_rewards:
                    global_archetype_rewards[label] = []
                global_archetype_rewards[label].append(rewards[i])
            
            # Compute average reward per archetype and find top performers
            archetype_avg = {label: sum(rews)/len(rews) for label, rews in archetype_rewards.items()}
            sorted_archetypes = sorted(archetype_avg.items(), key=lambda x: x[1], reverse=True)
            
            # Log top 10 archetypes every 100 gens
            if gen % 100 == 0:
                self.logger.info(f"\nGen {gen} - Top 10 Archetypes by Avg Reward:")
                for rank, (label, avg_r) in enumerate(sorted_archetypes[:10], 1):
                    count = len(archetype_rewards[label])
                    self.logger.info(f"  {rank}. {label}: {avg_r:.6f} (n={count})")

            # DEBUG: Uncomment for FP16 debugging
            # if use_fp16 and gen % 100 == 0:
            #     print(f"[FP16 DEBUG Gen {gen}] Before update - base_params: {base_params.dtype}, grad_est: {grad_est.dtype}")
            
            base_params += learning_rate_tensor * grad_est
            
            # DEBUG: Uncomment for FP16 debugging
            # if use_fp16 and gen % 100 == 0:
            #     print(f"[FP16 DEBUG Gen {gen}] After update - base_params: {base_params.dtype}")
            
            # Update archetype-specific state for adaptive archetypes using ArchetypeState methods
            current_direction = grad_est > 0
            was_kept = torch.abs(grad_est) >= GRADIENT_KEPT_EPSILON
            
            for label in archetype_state:
                state = archetype_state[label]
                
                if state.base_type == 'adaptive':
                    # Standard Adaptive: Use class method for update
                    damp_frac, kept_frac = state.update_adaptive(
                        current_direction=current_direction,
                        was_kept=was_kept,
                        damp_factor_tensor=damp_factor_tensor,
                        damp_threshold_high=DAMP_THRESHOLD_HIGH,
                        damp_threshold_low=DAMP_THRESHOLD_LOW,
                        kept_threshold_stable=KEPT_THRESHOLD_STABLE,
                        global_mult_adjustment=GLOBAL_MULT_ADJUSTMENT
                    )
                    
                elif state.base_type == 'adaptive_light' and gen > 0:
                    # Adaptive-Light: Use class method for update
                    light_mult = state.update_adaptive_light(
                        current_direction=current_direction,
                        was_kept=was_kept,
                        damp_factor_tensor=damp_factor_tensor,
                        current_loss=current_loss,
                        recent_mean_loss=self.model.telemetry.get_recent_mean("gen_loss"),
                        surprise_threshold=SURPRISE_THRESHOLD,
                        gen=gen
                    )
                else:
                    # Non-adaptive archetypes: update direction only
                    state.update_direction_only(current_direction, was_kept)
            
            # =============================================================================
            # ADAPTIVE NOISE FLOOR (Novel Contribution)
            # =============================================================================
            # The minimum noise scale is dynamically computed from current loss:
            #   min_noise_scale = loss / 125
            # 
            # This creates a loss-aware escape mechanism:
            #   - High loss (4.0) → min floor = 0.032 (aggressive exploration)
            #   - Mid loss (1.0) → min floor = 0.008 (moderate exploration) 
            #   - Low loss (0.1) → min floor = 0.0008 (fine-tuning)
            #   - Converged (0.01) → min floor = 0.00008 (precision polishing)
            #
            # Benefits:
            #   1. Automatic escape from local minima when loss spikes
            #   2. Gradual annealing as training progresses
            #   3. Prevents premature convergence (noise can't collapse too early)
            #   4. Enables arbitrary precision convergence (floor drops with loss)
            #
            # Empirically validated: Enables convergence to loss < 0.00005 or lower
            # without manual noise schedule tuning.
            # Aside from loss, other possible signals could be used (e.g., reward std, surprise).
            # This is a novel contribution to evolutionary strategies for neural network training.
            # The value of 125 was chosen after ablative experiments to balance exploration and convergence.
            # Feel free to experiment with this divisor to adjust sensitivity.
            # Convergence is faster using this and a fixed low noise floor (e.g., 0.0025) than with
            # either alone.
            # =============================================================================

            

            # Clamp adaptive archetype noise scales (they use their own thresholds)
            adaptive_present = False
            for state in archetype_state.values():
                if state.base_type.startswith('adaptive'):
                    # Compute dynamic minimum based on loss (novel loss-aware floor)
                    # min_noise_scale = (-r_mean / MIN_NOISE_SCALE_DIVISOR)  # 125
                    min_noise_scale = MIN_NOISE_SQRT_MULTIPLIER * torch.sqrt(-r_mean)  # Alternative sqrt-based scaling
                    # min_clamp = torch.tensor(max(min_noise_scale, MIN_NOISE_SCALE_FLOOR), dtype=model_dtype)
                    min_clamp = torch.tensor(min_noise_scale, dtype=model_dtype)
                    max_clamp = torch.tensor(MAX_NOISE_SCALE, dtype=model_dtype)
                    # First scale noise by surprise
                    current_loss = -r_mean
                    surprise = abs(current_loss - (self.model.telemetry.get_recent_mean("gen_loss") or current_loss))
                    adaptive_present = True
                    if state.base_type == 'adaptive':
                        # Compute boost as the 1 + quad root of surprise divide 90 (empirically tuned)
                        surprise_boost = 1 + (surprise ** MIN_NOISE_SURPRISE_EXPONENT / MIN_NOISE_SURPRISE_DIVISOR)
                    elif state.base_type == 'adaptive_light':
                        # Compute boost as the 1 + quad root of surprise divide 100 (empirically tuned)
                        surprise_boost = 1 + (surprise ** MIN_NOISE_SURPRISE_EXPONENT_AL / MIN_NOISE_SURPRISE_DIVISOR_AL)
                    state.noise_scale *= surprise_boost
                    # Then clamp to dynamic floor/ceiling
                    state.clamp_noise_scale(min_clamp, max_clamp)

            # Only clamp global noise if no adaptive archetypes are managing it
            if not adaptive_present:
                noise_scale_tensor.clamp_(min=MIN_NOISE_SCALE_FLOOR, max=MAX_NOISE_SCALE)

            # Compute average statistics for logging (from adaptive archetypes if present)
            adaptive_states = [s for s in archetype_state.values() if s.base_type.startswith('adaptive')]
            if adaptive_states:
                avg_noise = torch.stack([torch.tensor(s.get_noise_scale_mean()) for s in adaptive_states]).mean().item()
                # Compute kept/damp fractions for first adaptive archetype (for compatibility)
                first_adaptive = adaptive_states[0]
                changed = (current_direction != first_adaptive.previous_direction) & was_kept
                kept_frac_scalar = was_kept.float().mean().item()
                damp_frac_scalar = changed.float().mean().item()
                global_multiplier = 1.0  # Placeholder for logging
            else:
                avg_noise = noise_scale_tensor.mean().item()
                kept_frac_scalar = was_kept.float().mean().item()
                damp_frac_scalar = 0.0
                global_multiplier = 1.0
            
            # DEBUG: Uncomment for FP16 debugging
            # if use_fp16 and gen % 100 == 0:
            #     print(f"[FP16 DEBUG Gen {gen}] noise_scale_tensor after clamp: {noise_scale_tensor.dtype}")

            # CRITICAL: Set model parameters to updated base_params before evaluating avg_reward
            # DEBUG: Uncomment for FP16 debugging
            # if use_fp16 and gen % 100 == 0:
            #     print(f"[FP16 DEBUG Gen {gen}] Setting model params - base_params: {base_params.dtype}")
            
            self.model.set_flat_params(base_params, debug_fp16=False)  # Set to True for FP16 debugging
            avg_reward = r_tensor.mean().item()
            current_loss = -avg_reward
            
            # Update best_params for historical_best archetype
            if current_loss < best_loss:
                best_loss = current_loss
                best_params = base_params.clone()
                torch.save(self.model.state_dict(), os.path.join(self.output_dir, f"checkpoints/checkpoint_best.pth"))
            
            # Update previous_gradients for momentum archetype
            previous_gradients.append(grad_est.clone())
            if len(previous_gradients) > max_gradient_history:
                previous_gradients.pop(0)
            
            # Record telemetry before adaptive checks
            self.model.telemetry.record_scalar("gen_loss", current_loss)
            self.model.telemetry.record_scalar("avg_reward", avg_reward)
            self.model.telemetry.record_scalar("ticks_per_step", current_ticks)
            self.model.telemetry.record_scalar("seq_len", current_seq_len)
            self.model.telemetry.record_scalar("avg_noise_scale", avg_noise)
            self.model.telemetry.record_scalar("noise_global_multiplier", global_multiplier)
            self.model.telemetry.record_scalar("kept_frac", kept_frac_scalar)
            self.model.telemetry.record_scalar("damp_frac", damp_frac_scalar)
            self.model.telemetry.record_scalar("retrieval_hit_rate", self.model.telemetry.get_rate("retrieval_hits", "retrieval_attempts"))
            self.model.telemetry.record_scalar("surprise", abs(current_loss - (self.model.telemetry.get_recent_mean("gen_loss") or current_loss)))
            self.model.telemetry.record_scalar("reward_std", r_std.item())
            self.model.telemetry.record_scalar("grad_norm", torch.norm(grad_est).item())
            
            # Record gradient recombination metrics
            for key, value in grad_metrics.items():
                if isinstance(value, (int, float)):
                    self.model.telemetry.record_scalar(f"grad_{key}", value)
            
            # Record archetype performance metrics
            if gen % 10 == 0:  # Every 10 gens to reduce telemetry bloat
                for rank, (label, avg_r) in enumerate(sorted_archetypes[:5], 1):  # Top 5
                    self.model.telemetry.record_scalar(f"archetype_top{rank}_reward", avg_r)
                    self.model.telemetry.record_scalar(f"archetype_top{rank}_label_hash", hash(label) % 1000000)
            
            # For binary_arithmetic, log which operation was used
            if self.task == "binary_arithmetic":
                self.model.telemetry.record_scalar("operation_is_add", 1.0 if operation == "add" else 0.0)
            
            # Determine which loss threshold to use
            effective_threshold = final_loss if at_target_config else target_loss
            
            # Handle adaptive training modes
            if current_loss <= effective_threshold:
                match adaptive_mode:
                    case "reduce_ticks":
                        if current_ticks > min_ticks:
                            current_ticks -= 1
                            self.logger.info(f"Gen {gen}: Reduced ticks_per_step to {current_ticks} (loss: {current_loss:.4f})")
                            if current_ticks == min_ticks:
                                at_target_config = True
                                self.logger.info(f"Gen {gen}: Reached min_ticks={min_ticks}. Now training to final_loss={final_loss:.4f}")
                        elif current_ticks == min_ticks:
                            # At minimum ticks and below final threshold - stop training
                            self.logger.info(f"Gen {gen}: At min_ticks={min_ticks} and loss {current_loss:.4f} <= {final_loss:.4f}. Stopping training.")
                            self.model.telemetry.flush_csv(os.path.join(self.output_dir, "telemetry.csv"))
                            torch.save(self.model.state_dict(), os.path.join(self.output_dir, f"checkpoints/checkpoint_final.pth"))
                            return current_loss
                    case "increase_seq_len":
                        if current_seq_len < max_seq_len:
                            old_seq_len = current_seq_len
                            current_seq_len += seq_len_step
                            self.logger.info(f"Gen {gen}: Increased seq_len to {current_seq_len} (loss: {current_loss:.4f})")

                            # For binary_arithmetic, output_dim must match seq_len+1
                            if self.task == "binary_arithmetic":
                                rebuild_result = self._rebuild_model_for_new_seq_len(current_seq_len, noise_scale, gen)
                                if rebuild_result is not None:
                                    base_params, param_indices = rebuild_result
                                    # Reset archetype state for new model dimensions
                                    archetype_state = {}
                                    noise_scale_tensor = torch.full_like(base_params, noise_scale)
                            
                            if current_seq_len >= max_seq_len:
                                at_target_config = True
                                self.logger.info(f"Gen {gen}: Reached max_seq_len={max_seq_len}. Now training to final_loss={final_loss:.4f}")
                        elif current_seq_len >= max_seq_len:
                            # At maximum seq_len and below final threshold - stop training
                            self.logger.info(f"Gen {gen}: At max_seq_len={max_seq_len} and loss {current_loss:.4f} <= {final_loss:.4f}. Stopping training.")
                            self.model.telemetry.flush_csv(os.path.join(self.output_dir, "telemetry.csv"))
                            torch.save(self.model.state_dict(), os.path.join(self.output_dir, f"checkpoints/checkpoint_final.pth"))
                            return current_loss
                    case "stop_training":
                        self.logger.info(f"Gen {gen}: Target loss {target_loss} reached ({current_loss:.4f}). Stopping training.")
                        self.model.telemetry.flush_csv(os.path.join(self.output_dir, "telemetry.csv"))
                        torch.save(self.model.state_dict(), os.path.join(self.output_dir, f"checkpoints/checkpoint_final.pth"))
                        return current_loss
                    # adaptive_mode == "none" does nothing

            if (gen + 1) % 50 == 0 or gen > generations - 10 or gen == 0:
                log_msg = f"Gen {gen}: Loss {current_loss:.4f}, Ticks {current_ticks}, Seq Len {current_seq_len}, Kept frac {kept_frac_scalar:.2f}, Damp frac {damp_frac_scalar:.2f}, Avg noise {avg_noise:.4f}, Noise mult {global_multiplier:.3f}"
                with open(os.path.join(self.output_dir, "log.txt"), "a") as log_file:
                    log_file.write(log_msg + "\n")
                self.logger.info(log_msg)

            extra = {
                "generation": gen,
                "avg_reward": avg_reward,
                "kept_frac": kept_frac_scalar,
                "damp_frac": damp_frac_scalar,
                "avg_noise": avg_noise,
                "population_size": len(rewards),
                "noise_multiplier": global_multiplier,
                "ticks_per_step": current_ticks,
                "seq_len": current_seq_len,
            }
            # quantile() requires FP32/FP64, so convert temporarily
            noise_p10, noise_p50, noise_p90 = torch.quantile(noise_scale_tensor.float(), torch.tensor([0.1, 0.5, 0.9], device=device)).tolist()
            extra.update({"noise_p10": noise_p10, "noise_p50": noise_p50, "noise_p90": noise_p90})
            self.model.telemetry.to_row(extra=extra, reset=True)
            
            # Checkpointing with configurable frequency
            if (gen + 1) % checkpoint_freq == 0:
                self.model.telemetry.flush_csv(os.path.join(self.output_dir, "telemetry.csv"))
                torch.save(self.model.state_dict(), os.path.join(self.output_dir, f"checkpoints/checkpoint_gen_{gen}.pth"))

        # Final flush and save
        self.final_ticks = current_ticks  # Store final ticks for evaluation
        self.model.telemetry.flush_csv(os.path.join(self.output_dir, "telemetry.csv"))
        torch.save(self.model.state_dict(), os.path.join(self.output_dir, f"checkpoints/checkpoint_final.pth"))
        self.logger.info(f"Training complete! Final loss: {-avg_reward:.4f}, Final ticks: {current_ticks}")
        
        # Save comprehensive archetype performance report using helper function
        self._save_archetype_performance_report(global_archetype_rewards)
        
        return -avg_reward
