# testbed_helpers.py
"""Helper functions for testbed operations.

This module contains utility functions for:
- Population generation
- Model rebuilding for sequence length changes
- Transfer metrics computation and saving
- Archetype performance reporting
"""

import torch
import os
import json


def generate_archetype_population(population_config, population_size):
    """Generate archetype specifications for the population.
    
    Args:
        population_config: Dict mapping base_type -> magnitude -> modifier -> count, or None for default
        population_size: Expected total population size
        
    Returns:
        List of archetype spec dicts with keys: base_type, magnitude, contrarian, orthogonal
    """
    if population_config is not None:
        # Use custom population configuration
        archetype_specs = []
        for base_type in population_config:
            for magnitude in population_config[base_type]:
                for modifier_key in population_config[base_type][magnitude]:
                    count = population_config[base_type][magnitude][modifier_key]
                    
                    # Parse modifier key into contrarian and orthogonal flags
                    contrarian = 'contrarian' in modifier_key.lower()
                    orthogonal = 'orthogonal' in modifier_key.lower()
                    
                    # Add specified number of this archetype
                    for _ in range(count):
                        archetype_specs.append({
                            'base_type': base_type,
                            'magnitude': magnitude,
                            'contrarian': contrarian,
                            'orthogonal': orthogonal
                        })
    else:
        # Default: Kitchen sink (9 base × 5 magnitudes × 2 modifiers × 4 copies = 360)
        base_types = ['adaptive', 'adaptive_light', 'rando', 'momentum', 'chaotic',
                     'gaussian_mixture', 'gradient_scaled', 'parameter_aware', 'historical_best']
        magnitudes = ['micro', 'trepid', 'standard', 'explorer', 'macro']
        contrarians = [False, True]
        
        archetype_specs = []
        for base_type in base_types:
            for magnitude in magnitudes:
                for contrarian in contrarians:
                    # Add 4 copies of this archetype
                    for _ in range(4):
                        archetype_specs.append({
                            'base_type': base_type,
                            'magnitude': magnitude,
                            'contrarian': contrarian,
                            'orthogonal': False
                        })
    
    # Verify population size matches
    if len(archetype_specs) != population_size:
        print(f"Warning: Generated {len(archetype_specs)} archetypes but population_size is {population_size}")
        # Trim or warn as needed
        archetype_specs = archetype_specs[:population_size]
    
    return archetype_specs


def compute_transfer_metrics(old_model, new_model, gen):
    """Compute comprehensive metrics for weight transfer between models.
    
    Args:
        old_model: Previous model before rebuilding
        new_model: New model after rebuilding
        gen: Current generation number
        
    Returns:
        dict: Transfer metrics including params transferred, layer breakdown, etc.
    """
    metrics = {
        "generation": gen,
        "params_total": 0,
        "params_transferred": 0,
        "params_reinitialized": 0,
        "params_partially_transferred": 0,
        "layers": {}
    }
    
    for (old_name, old_param), (new_name, new_param) in zip(
        old_model.named_parameters(), new_model.named_parameters()
    ):
        layer_metrics = {
            "old_shape": list(old_param.shape),
            "new_shape": list(new_param.shape),
            "old_params": old_param.numel(),
            "new_params": new_param.numel(),
            "status": "unknown"
        }
        
        metrics["params_total"] += new_param.numel()
        
        if old_param.shape == new_param.shape:
            # Fully transferred
            metrics["params_transferred"] += new_param.numel()
            layer_metrics["status"] = "fully_transferred"
            layer_metrics["transferred"] = new_param.numel()
        else:
            # Partially transferred or fully reinitialized
            # Calculate overlap for output_proj specifically
            if "output_proj" in new_name:
                # For output layer: min(old_dim, new_dim) params transferred
                old_out_dim = old_param.shape[0] if len(old_param.shape) > 0 else 0
                new_out_dim = new_param.shape[0] if len(new_param.shape) > 0 else 0
                min_out_dim = min(old_out_dim, new_out_dim)
                
                if len(old_param.shape) == 2:  # Weight matrix
                    transferred = min_out_dim * new_param.shape[1]
                elif len(old_param.shape) == 1:  # Bias vector
                    transferred = min_out_dim
                else:
                    transferred = 0
                
                metrics["params_transferred"] += transferred
                metrics["params_reinitialized"] += new_param.numel() - transferred
                metrics["params_partially_transferred"] += new_param.numel()
                layer_metrics["status"] = "partially_transferred"
                layer_metrics["transferred"] = transferred
                layer_metrics["reinitialized"] = new_param.numel() - transferred
            else:
                # Other layers with shape mismatch - fully reinitialized
                metrics["params_reinitialized"] += new_param.numel()
                layer_metrics["status"] = "fully_reinitialized"
                layer_metrics["reinitialized"] = new_param.numel()
        
        metrics["layers"][new_name] = layer_metrics
    
    # Compute percentages
    if metrics["params_total"] > 0:
        metrics["transfer_percentage"] = 100.0 * metrics["params_transferred"] / metrics["params_total"]
        metrics["reinit_percentage"] = 100.0 * metrics["params_reinitialized"] / metrics["params_total"]
    else:
        metrics["transfer_percentage"] = 0.0
        metrics["reinit_percentage"] = 0.0
    
    return metrics


def rebuild_model_for_new_seq_len(model, config, current_seq_len, gen, device, seed=None):
    """Rebuild model when seq_len changes (binary_arithmetic only).
    
    Args:
        model: Current ESA model instance
        config: Config dict to be updated
        current_seq_len: New sequence length
        gen: Current generation number
        device: torch device (cuda/cpu)
        seed: Random seed for model initialization
        
    Returns:
        tuple: (new_model, new_base_params, new_param_indices, transfer_metrics) or None if no rebuild needed
    """
    from ESA import ESA  # Import here to avoid loading at module level
    
    new_output_dim = current_seq_len + 1
    old_output_dim = model.output_proj.out_features
    
    if new_output_dim == old_output_dim:
        # No rebuild needed
        return None
    
    print(f"Gen {gen}: Rebuilding model for new output_dim={new_output_dim} (was {old_output_dim})")
    
    # Save current model reference
    old_model = model
    
    # Update config
    config["seq_len"] = current_seq_len
    config["output_dim"] = new_output_dim
    
    # Rebuild model with new dimensions
    new_model = ESA(
        n_neurons=config["n_neurons"],
        input_dim=config["input_dim"],
        output_dim=new_output_dim,
        kv_dim=config["kv_dim"],
        num_heads=config["num_heads"],
        history_len=config.get("history_len", 5),
        history_clear_mode=config.get("history_clear_mode", "per_sequence"),
        kv_clear_mode=config.get("kv_clear_mode", "per_sequence"),
        seed=seed
    ).to(device)
    
    # Smart weight transfer with metrics tracking
    with torch.no_grad():
        for (old_name, old_param), (new_name, new_param) in zip(
            old_model.named_parameters(), new_model.named_parameters()
        ):
            if old_param.shape == new_param.shape:
                # Fully transfer
                new_param.copy_(old_param)
            elif "output_proj" in new_name:
                # Smart partial transfer for output layer
                if "weight" in new_name:
                    # Transfer overlapping rows (output dimensions)
                    min_out = min(old_param.shape[0], new_param.shape[0])
                    new_param[:min_out, :] = old_param[:min_out, :]
                    print(f"  {new_name}: transferred {min_out}/{new_param.shape[0]} output dims")
                elif "bias" in new_name:
                    # Transfer overlapping bias elements
                    min_out = min(old_param.shape[0], new_param.shape[0])
                    new_param[:min_out] = old_param[:min_out]
                    print(f"  {new_name}: transferred {min_out}/{new_param.shape[0]} bias elements")
            else:
                print(f"  {new_name}: shape mismatch {old_param.shape} vs {new_param.shape}, reinitializing")
    
    # Compute and log transfer metrics
    transfer_metrics = compute_transfer_metrics(old_model, new_model, gen)
    print(f"  Transfer: {transfer_metrics['transfer_percentage']:.1f}% params preserved "
          f"({transfer_metrics['params_transferred']}/{transfer_metrics['params_total']})")
    
    # Get new base params for ES
    base_params = new_model.get_flat_params()
    
    # Rebuild param_indices for new model structure
    param_indices = {'main': [], 'attn': []}
    offset = 0
    for name, param in new_model.named_parameters():
        numel = param.numel()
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
    
    print(f"Gen {gen}: Model rebuilt. New param count: {base_params.numel()}")
    
    return (new_model, base_params, param_indices, transfer_metrics)


def save_transfer_metrics(transfer_metrics, output_dir):
    """Save transfer metrics to JSON file.
    
    Args:
        transfer_metrics: Dict containing transfer metrics
        output_dir: Directory to save transfer_history.json
    """
    transfer_file = os.path.join(output_dir, "transfer_history.json")
    if os.path.exists(transfer_file):
        with open(transfer_file, "r") as f:
            transfer_history = json.load(f)
    else:
        transfer_history = []
    transfer_history.append(transfer_metrics)
    with open(transfer_file, "w") as f:
        json.dump(transfer_history, f, indent=2)


def save_archetype_performance_report(global_archetype_rewards, output_dir):
    """Save comprehensive archetype performance report.
    
    Args:
        global_archetype_rewards: Dict mapping archetype labels to list of rewards
        output_dir: Directory to save archetype_performance.json
    """
    archetype_report = {}
    for label, all_rewards in global_archetype_rewards.items():
        archetype_report[label] = {
            'avg_reward': sum(all_rewards) / len(all_rewards),
            'max_reward': max(all_rewards),
            'min_reward': min(all_rewards),
            'count': len(all_rewards),
            'final_100_avg': sum(all_rewards[-100:]) / min(100, len(all_rewards))
        }
    
    # Sort by average reward
    sorted_report = sorted(archetype_report.items(), key=lambda x: x[1]['avg_reward'], reverse=True)
    
    # Save to JSON
    with open(os.path.join(output_dir, "archetype_performance.json"), "w") as f:
        json.dump({
            'sorted_rankings': [
                {'rank': i+1, 'archetype': label, **stats}
                for i, (label, stats) in enumerate(sorted_report)
            ],
            'full_data': archetype_report
        }, f, indent=2)
    
    print(f"\nTop 10 Archetypes (Overall Performance):")
    for i, (label, stats) in enumerate(sorted_report[:10], 1):
        print(f"  {i}. {label}: avg={stats['avg_reward']:.6f}, max={stats['max_reward']:.6f}, n={stats['count']}")
