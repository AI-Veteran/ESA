# ESA Testbed

The **ESA Testbed** is an advanced training framework for the Evolving Synaptic Architecture (ESA) model, featuring sophisticated evolutionary strategies with adaptive noise scheduling, archetype-based population diversity, and comprehensive experiment management.

## 🎯 Overview

The Testbed provides:
- **Advanced ES Training**: Multi-archetype population with adaptive noise control
- **Experiment Management**: Automated configuration saving, checkpointing, and results tracking
- **Adaptive Training**: Dynamic curriculum with tick reduction and sequence length progression
- **Performance Monitoring**: Real-time telemetry and archetype performance analysis
- **Transfer Learning**: Evaluate trained models on different sequence lengths

## 🚀 Quick Start

### Basic Training Run

```python
from testbed import Testbed

# Define configuration
config = {
    "task": "parity",
    "n_neurons": 64,
    "kv_dim": 16,
    "num_heads": 4,
    "history_len": 5,
    "population_size": 64,
    "generations": 2500,
    "learning_rate": 0.03,
    "noise_scale": 0.05,
    "seq_len": 4,
    "ticks_per_step": 8,
    "batch_size": 8,
    "eval_batch_size": 1024,
    "checkpoint_freq": 500,
    "archetypes": ["adaptive-standard-normal"] * 64,
    "seed": 42
}

# Create and run testbed
testbed = Testbed(config, output_dir="results/my_experiment")
final_loss = testbed.train_es()
```

### Using the GUI

For interactive experimentation, use the GUI:

```bash
python testbed_gui_v3.py
```

See [README_GUI.md](README_GUI.md) for detailed GUI usage instructions.

## 📋 Configuration Options

### Model Parameters

| Parameter | Description | Default | Range |
|-----------|-------------|---------|-------|
| `task` | Task type: "parity" or "binary_arithmetic" | "parity" | - |
| `n_neurons` | Number of recurrent neurons | 64 | 16-256 |
| `input_dim` | Input feature dimension (auto-set by task) | 1 | - |
| `output_dim` | Output feature dimension (auto-set by task) | 1 | - |
| `kv_dim` | Attention key/value dimension | 16 | 8-64 |
| `num_heads` | Number of attention heads | 4 | 1-8 |
| `history_len` | Hebbian update history length | 5 | 1-20 |

### Training Parameters

| Parameter | Description | Default | Range |
|-----------|-------------|---------|-------|
| `population_size` | ES population size | 64 | 32-256 |
| `generations` | Maximum training generations | 2500 | 100-10000 |
| `learning_rate` | ES update step size | 0.03 | 0.001-0.3 |
| `noise_scale` | Initial parameter noise | 0.05 | 0.001-0.2 |
| `damp_factor` | Noise damping factor | 0.95 | 0.8-0.99 |
| `batch_size` | Training batch size | 8 | 1-64 |
| `eval_batch_size` | Evaluation batch size | 1024 | 64-2048 |
| `seq_len` | Sequence length | 4 | 2-16 |
| `ticks_per_step` | Recurrent ticks per input | 8 | 1-32 |
| `target_loss` | Early stopping threshold | 0.005 | 0.0001-0.01 |
| `checkpoint_freq` | Checkpoint save frequency | 500 | 10-1000 |

### Adaptive Training Parameters

| Parameter | Description | Default | Range |
|-----------|-------------|---------|-------|
| `adaptive_mode` | Curriculum strategy | "none" | "none", "reduce_ticks", "increase_seq_len", "stop_training" |
| `min_ticks` | Minimum ticks (reduce_ticks mode) | 2 | 1-16 |
| `max_seq_len` | Maximum sequence length (increase_seq_len mode) | 8 | 4-32 |
| `seq_len_step` | Seq len increment | 2 | 1-8 |
| `final_loss` | Target loss after reaching config | 0.005 | 0.0001-0.01 |

## 🧬 Archetype System

The testbed supports **9 archetype types** for population diversity:

### Base Archetypes

1. **`adaptive_light`**: 🏆 **FASTEST CONVERGENCE** - Lightweight adaptive with sign-flip damping
   - **844 generations** (40% faster than full Adaptive!)
   - Minimal overhead (2 bits/param vs 32 bits)
   - Surprise-based escape mechanism
   - Simpler damping → smoother convergence
   - **⚡ RECOMMENDED for all use cases**

2. **`adaptive`**: Full adaptive noise with direction tracking and global modulation
   - 1410 generations (still excellent)
   - Dampens on direction changes
   - Amplifies on high oscillation
   - Reduces on stable convergence
   - More complex state tracking (32 bits/param)
   - Good for general-purpose training

3. **`rando`**: Pure random exploration (baseline)
   - ~2800 generations
   - No adaptation
   - Useful for comparison

4. **`historical_best`**: Noise biased toward historical best parameters
   - Exploits known good regions
   - Good for fine-tuning

5. **`momentum`**: Direction-based momentum tracking
   - Maintains exploration direction
   - Reduces oscillation

6. **`gradient_scaled`**: Scales noise by gradient magnitude
   - More noise where gradients are large
   - Less where gradients are small

7. **`chaotic`**: Chaotic exploration patterns
   - Breaks out of local minima
   - High variance

8. **`orthogonal`**: Maintains orthogonality to previous noise
   - Explores complementary directions
   - Reduces redundancy

9. **`noise_pattern`**: Consensus pattern extraction
   - Finds common patterns in successful perturbations
   - Tier-based aggregation

### Magnitude Modifiers

Each archetype can have a **magnitude scale**:
- **`micro`**: 0.1x - very fine-grained (late training)
- **`trepid`**: 0.5x - cautious exploration
- **`standard`**: 1.0x - baseline (recommended)
- **`explorer`**: 2.0x - aggressive exploration
- **`macro`**: 4.0x - coarse search (early training)

### Direction Modifiers

- **`normal`**: Standard gradient direction
- **`contrarian`**: Opposite of gradient direction (escape mechanism)

### Example Archetype Configurations

```python
# Balanced mixed population
archetypes = (
    ["adaptive-standard-normal"] * 32 +      # 50% adaptive
    ["adaptive_light-standard-normal"] * 16 + # 25% adaptive-light
    ["rando-standard-normal"] * 8 +           # 12.5% random
    ["momentum-standard-normal"] * 8          # 12.5% momentum
)

# Adaptive-only (fastest convergence)
archetypes = ["adaptive-standard-normal"] * 64

# Magnitude exploration
archetypes = (
    ["adaptive-macro-normal"] * 16 +      # Coarse
    ["adaptive-explorer-normal"] * 16 +   # Aggressive
    ["adaptive-standard-normal"] * 16 +   # Balanced
    ["adaptive-trepid-normal"] * 16       # Fine-grained
)

# Contrarian escape
archetypes = (
    ["adaptive-standard-normal"] * 48 +
    ["adaptive-standard-contrarian"] * 16  # 25% contrarian for escape
)
```

## 🔬 Advanced Features

### Adaptive Noise Floor (Novel Contribution)

The testbed implements a **loss-aware adaptive noise floor** that automatically adjusts exploration based on training progress:

```python
# Dynamic floor formula (empirically optimized):
min_noise = 0.015 * sqrt(loss) * (1 + surprise^0.25 / 90)
```
Note, the surprise boost no longer affects the floor, but amplifies the scale to keep
noise off the floor better.

**Benefits:**
- Automatic escape from local minima when loss spikes
- Gradual annealing as training progresses
- No hard floor needed - function self-stabilizes
- Smoother convergence dynamics

**Performance:** Converges in **1410 generations** with superior dynamics compared to linear scaling.

See extensive empirical validation in `testbed.py` lines 81-148.

### Gradient Recombination Methods

The testbed supports multiple gradient estimation strategies:

1. **`standard`**: Classic ES gradient (`sum(reward * noise)`)
2. **`ranked`**: Rank-based weighting (robust to outliers)
3. **`orthogonal`**: Projects out previous gradient directions
4. **`noise_pattern`**: Extracts consensus patterns from successful perturbations

Configure via `config["gradient_recombination_method"]`.

### Transfer Learning Evaluation

Evaluate trained models on different sequence lengths:

```python
# After training on seq_len=4
testbed.evaluate_transfer(
    checkpoint_path="results/my_experiment/checkpoints/checkpoint_best.pth",
    seq_lengths=[2, 4, 6, 8, 12, 16],
    ticks_per_step=8
)
```

Results saved to `transfer_metrics.json` showing generalization capability.

### Experiment Management

The testbed automatically manages:

**Configuration Saving:**
```
results/
└── my_experiment/
    ├── config.json           # Full configuration
    ├── log.txt               # Training log
    ├── training.log          # Detailed debug log
    ├── telemetry.csv         # Training metrics
    ├── checkpoints/
    │   ├── checkpoint_gen_500.pth
    │   ├── checkpoint_best.pth
    │   └── checkpoint_final.pth
    ├── archetype_performance.json  # Archetype rankings
    └── transfer_metrics.json       # Transfer eval results
```

**Checkpoint Management:**
- Regular checkpoints every N generations
- Best checkpoint (lowest loss)
- Final checkpoint at training completion
- Full model state + optimizer state

## 📊 Performance Analysis

### Archetype Performance Tracking

The testbed tracks per-archetype performance:

```python
# View top-performing archetypes
testbed.get_top_archetypes(n=10)

# Archetype performance saved to:
# results/my_experiment/archetype_performance.json
```

Output format:
```json
{
  "adaptive-standard-normal": {
    "avg_reward": 0.342,
    "count": 3240,
    "rank": 1
  },
  ...
}
```

### Telemetry Metrics

Tracked per generation:
- `gen_loss`: Current generation loss
- `avg_reward`: Mean population reward
- `ticks_per_step`: Current tick count
- `seq_len`: Current sequence length
- `avg_noise_scale`: Mean noise scale
- `noise_global_multiplier`: Global noise adjustment
- `kept_frac`: Fraction of non-zero gradients
- `damp_frac`: Fraction of direction changes
- `surprise`: Absolute change in loss
- `reward_std`: Population reward variance
- `grad_norm`: Gradient magnitude

Visualize with:
```bash
python plot_telemetry.py results/my_experiment/telemetry.csv
```

## 🎓 Usage Examples

### Example 1: Standard Training

```python
from testbed import Testbed

config = {
    "task": "parity",
    "n_neurons": 64,
    "population_size": 64,
    "generations": 2500,
    "learning_rate": 0.03,
    "archetypes": ["adaptive-standard-normal"] * 64,
    "seed": 42
}

testbed = Testbed(config, output_dir="results/standard_run")
testbed.train_es()
```

### Example 2: Adaptive Tick Reduction

```python
config = {
    "task": "parity",
    "adaptive_mode": "reduce_ticks",
    "ticks_per_step": 8,      # Start with 8 ticks
    "min_ticks": 2,            # Reduce to 2
    "target_loss": 0.01,       # Threshold for reduction
    "final_loss": 0.005,       # Final target
    ...
}

testbed = Testbed(config, output_dir="results/tick_reduction")
testbed.train_es()
```

### Example 3: Sequence Length Curriculum

```python
config = {
    "task": "parity",
    "adaptive_mode": "increase_seq_len",
    "seq_len": 4,              # Start at 4
    "max_seq_len": 16,         # Progress to 16
    "seq_len_step": 2,         # Increment by 2
    "target_loss": 0.01,       # Threshold for increase
    ...
}

testbed = Testbed(config, output_dir="results/curriculum")
testbed.train_es()
```

### Example 4: Mixed Archetype Population

```python
config = {
    "archetypes": (
        ["adaptive-macro-normal"] * 8 +       # Coarse exploration
        ["adaptive-standard-normal"] * 32 +   # Main population
        ["adaptive-trepid-normal"] * 16 +     # Fine-tuning
        ["adaptive-standard-contrarian"] * 8  # Escape mechanism
    ),
    ...
}
```

## 🔧 Advanced Configuration

### Custom Loss Functions

For custom tasks, implement task-specific loss:

```python
class CustomTestbed(Testbed):
    def generate_data(self, batch_size, seq_len, operation=None, seed=None):
        # Your data generation logic
        pass
    
    def compute_loss(self, model, batch_size, seq_len, ticks_per_step):
        # Your loss computation
        pass
```

### Gradient Estimation Tuning

Configure gradient estimation parameters:

```python
config = {
    "gradient_kept_epsilon": 1e-3,      # Min gradient magnitude
    "gradient_scale_std_mult": 2,       # Std multiplier for scaling
    "gradient_recombination_method": "noise_pattern",  # Method
    ...
}
```

## 📈 Performance Benchmarks

**Parity Task (seq_len=4, ticks=8):**

| Configuration | Convergence (gens) | Loss | Speedup vs Random | Notes |
|---------------|-------------------|------|-------------------|-------|
| **🏆 Adaptive-Light (64)** | **844** | <0.005 | **3.3x** | **FASTEST - Minimal overhead** |
| Adaptive (64) | 1410 | <0.005 | 2.0x | Full adaptive |
| Random (64) | ~2800 | <0.005 | 1.0x | Baseline |
| Mixed population | 1500-1800 | <0.005 | 1.6-1.9x | Good diversity |

**Breakthrough Discovery:**
- 🎯 **Adaptive-Light beats full Adaptive by 40%** (844 vs 1410 gens)
- ⚡ **70% faster than random baseline** (3.3x speedup)
- 💾 **2 bits/param vs 32 bits** for Adaptive (16x memory reduction)
- 🚀 **Counter-intuitive result**: Simpler algorithm = faster convergence

**Training Time (Ryzen 9 5900X):**
- 844 generations (Adaptive-Light): ~15 minutes ⚡
- 1410 generations (Adaptive): ~25 minutes
- 2800 generations (Random): ~50 minutes
- Per generation: ~1.06 seconds
- Evaluation: ~0.5 seconds

**Why Adaptive-Light Wins:**
- Hits noise floor faster due to simpler damping (sign-flip only)
- Conservative surprise boost (divisor=100 vs 90) prevents premature collapse
- Minimal overhead allows more efficient exploration
- Smoother convergence profile with less oscillation

## 🐛 Troubleshooting

### Common Issues

**1. Training not converging:**
- Increase `population_size` (try 128)
- Adjust `learning_rate` (try 0.01-0.05)
- Check `noise_scale` (should be 0.03-0.07)
- Try pure adaptive archetypes
- Increase `ticks_per_step` for harder tasks

**2. Loss oscillating:**
- Decrease `learning_rate`
- Increase `damp_factor` (try 0.98)
- Reduce `noise_scale`
- Check for surprise spikes in telemetry

**3. Slow training:**
- Reduce `population_size`
- Use adaptive-light archetypes
- Decrease `eval_batch_size`
- Reduce checkpoint frequency

**4. Memory issues:**
- Reduce `population_size`
- Decrease `batch_size`
- Lower `n_neurons`
- Use FP16 (experimental, not recommended for ES)

## 📚 See Also

- [README_ESA.md](README_ESA.md) - ESA model architecture details
- [README_GUI.md](README_GUI.md) - GUI usage guide
- [README_TELEMETRY.md](README_TELEMETRY.md) - Telemetry system documentation
- [README.md](README.md) - Main project overview

## 🔬 Research Notes

### Novel Contributions

1. **Adaptive Noise Floor**: Loss-aware dynamic floor with surprise augmentation
2. **Archetype System**: Multi-strategy population diversity framework
3. **Adaptive-Light Algorithm**: Minimal-overhead adaptive ES (2 bits/param)
4. **Gradient Recombination**: Multiple ES gradient estimation strategies

### Citation

If you use the ESA Testbed in your research, please cite:

```bibtex
@software{esa_testbed_2025,
  title={ESA Testbed: Advanced Evolutionary Strategies Training Framework},
  author={Ryan J. Maynes},
  year={2025},
  url={https://github.com/yourusername/ESA}
}
```

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

---

**The ESA Testbed provides production-ready evolutionary strategies training with state-of-the-art adaptive mechanisms for neural architecture optimization.**
