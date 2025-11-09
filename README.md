# ESA: Evolving Synaptic Architecture

> **A comprehensive framework for training neural networks with evolutionary strategies, featuring advanced adaptive mechanisms, multi-archetype populations, and production-ready experiment management.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

## 🎯 Project Overview

The **ESA Project** combines a novel neural architecture with state-of-the-art evolutionary strategies training, providing a complete research and experimentation platform for gradient-free neural network optimization.

### Core Components

1. **ESA Model**: Graph-structured recurrent neural architecture with Hebbian plasticity and multi-head attention
2. **Advanced Testbed**: Production-ready ES training framework with adaptive noise scheduling and multi-archetype populations
3. **Interactive GUI**: User-friendly interface for experiment configuration and real-time monitoring
4. **Telemetry System**: Comprehensive performance tracking and visualization tools

### What Makes This Special?

- **Novel Adaptive Noise Floor**: Loss-aware dynamic noise scheduling (empirically validated over 20+ experiments)
- **Multi-Archetype System**: 9 different exploration strategies with automatic performance tracking
- **Adaptive-Light Algorithm**: Minimal-overhead adaptive ES (2 bits/param, 1.35x faster than random)
- **Production-Ready**: Professional logging, checkpointing, experiment management, and visualization

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/AI-Veteran/ESA.git
cd ESA

# Install dependencies
pip install torch numpy matplotlib pandas
```

### 30-Second Demo

```bash
# Launch GUI for interactive experimentation
python testbed_gui_v3.py
```

**Or run programmatically:**

```python
from testbed import Testbed

# Minimal configuration
config = {
    "task": "parity",
    "n_neurons": 64,
    "population_size": 64,
    "generations": 2500,
    "archetypes": ["adaptive_light-standard-normal"] * 64,  # FASTEST!
    "seed": 42
}

# Train
testbed = Testbed(config, output_dir="results/my_first_experiment")
final_loss = testbed.train_es()  # Converges in ~844 generations (40% faster!)

# For comparison, try full Adaptive:
# "archetypes": ["adaptive-standard-normal"] * 64  # Converges in ~1410 gens
```

### What You Get

After training completes, find in `results/my_first_experiment/`:
- `config.json` - Full configuration
- `telemetry.csv` - Training metrics (loss, noise, rewards, etc.)
- `training.log` - Detailed execution log
- `checkpoints/` - Model snapshots (best, final, periodic)
- `archetype_performance.json` - Population diversity analysis

**Visualize results:**
```bash
python plot_telemetry.py results/my_first_experiment/telemetry.csv
```

## 📚 Documentation

Comprehensive documentation organized by component:

| Document | Description |
|----------|-------------|
| **[README_ESA.md](README_ESA.md)** | ESA model architecture, parameters, and customization |
| **[README_TESTBED.md](README_TESTBED.md)** | Training framework, archetype system, and advanced features |
| **[README_GUI.md](README_GUI.md)** | GUI usage, panels, and experiment management |
| **[README_TELEMETRY.md](README_TELEMETRY.md)** | Telemetry API, metrics, and data analysis |

## ✨ Key Features

### 🧬 Multi-Archetype Population System

**9 exploration strategies** for population diversity:
- **Adaptive**: Full adaptive noise with direction tracking (fastest convergence)
- **Adaptive-Light**: Lightweight 2-bit/param variant (minimal overhead)
- **Random**: Pure exploration baseline
- **Historical Best**: Exploits known good regions
- **Momentum**: Direction-based persistence
- **Gradient Scaled**: Gradient-magnitude-aware
- **Chaotic**: High-variance escape mechanism
- **Orthogonal**: Complementary direction exploration
- **Noise Pattern**: Consensus extraction from successful perturbations

**Magnitude modifiers**: micro (0.1x), trepid (0.5x), standard (1.0x), explorer (2.0x), macro (4.0x)

**Direction modifiers**: normal, contrarian (opposite gradient direction)

### 📈 Adaptive Noise Floor (Novel Contribution)

**Loss-aware dynamic floor** with surprise augmentation:

```python
min_noise = 0.015 * sqrt(loss) * (1 + surprise^0.25 / 90)
```

**Empirically optimized** through 20+ experiments testing:
- Base multipliers: 0.01, 0.0125, 0.015, 0.0175, 0.02, 0.0225, 0.025
- Surprise functions: linear, sqrt, cbrt, quad-root with various divisors
- Result: **1410 generation convergence** with superior dynamics

**Benefits:**
- Automatic escape from local minima
- Gradual annealing as training progresses
- No hard floor needed (self-stabilizing)
- Smoother convergence than piecewise linear

### 🎓 Adaptive Training Modes

**Progressive curriculum** options:
1. **Tick Reduction**: Start with 8 ticks/step, reduce to 2 (more efficient inference)
2. **Sequence Length**: Progress from seq_len=4 to 16 (difficulty increase)
3. **Stop Training**: Early stopping when target loss reached

### 🔬 Advanced Gradient Estimation

Multiple ES gradient methods:
- **Standard**: Classic `sum(reward * noise)`
- **Ranked**: Rank-based weighting (robust to outliers)
- **Orthogonal**: Projects out previous directions
- **Noise Pattern**: Extracts consensus from top/mid tiers

### 📊 Comprehensive Telemetry

**40+ metrics tracked** per generation:
- Training: loss, rewards, convergence state
- Noise: scale, multipliers, damping, kept fractions
- Population: archetype performance, diversity
- Model: forward pass timing, retrieval rates
- Gradients: norms, directions, recombination stats

## 🎯 Performance

### Benchmarks (Parity Task, seq_len=4)

| Configuration | Convergence (gens) | Loss | Time (Ryzen 9 5900X) | Notes |
|---------------|-------------------|------|----------------------|-------|
| **🏆 Adaptive-Light (64)** | **844** | <0.005 | **21 minutes** | **FASTEST** - Minimal overhead |
| Adaptive (64) | 1410 | <0.005 | 25 minutes | Full adaptive - 67% slower |
| Random (64) | ~2800 | <0.005 | 50 minutes | Baseline - 70% slower |
| Mixed Population | 1500-1800 | <0.005 | 27-32 minutes | Good diversity |

**Breakthrough Discovery:**
- 🎯 **Adaptive-Light is 40% faster than full Adaptive** (844 vs 1410 gens)
- ⚡ **70% faster than random baseline** (844 vs 2800 gens)
- 💾 **Minimal memory overhead**: 2 bits/param vs 32 bits for Adaptive
- 🚀 **Counter-intuitive**: Lightweight algorithm outperforms complex adaptive

**Key Metrics:**
- **1.06 seconds/generation** (CPU, 64 population)
- **~0.3 seconds/generation** (GPU, 64 population)
- **Converges to <0.00005 loss** (arbitrary precision with enough generations)
- **Memory: ~200MB** for training (64 population, 64 neurons)

## 🏗️ Architecture

### ESA Model

**Graph-structured recurrent network** with:
- Learnable adjacency matrix (sparse connectivity)
- Hebbian plasticity (meta-learning)
- Multi-head attention (context integration)
- Retrieval-augmented state updates

**Parameters (n_neurons=64):**
- Total: ~12,416 parameters
- Recurrent core: ~8,200 params
- Attention: ~4,100 params
- Hebbian state: ~20KB (5-step history)

**Inspired by:**
- "The Dragon Hatchling" (Kosowski et al., 2025) - Graph recurrence
- "Continuous Thought Machines" (Darlow et al., 2025) - Hebbian plasticity
- "Attention Is All You Need" (Vaswani et al., 2017) - Multi-head attention

## 📁 Project Structure

```
ESA/
├── ESA.py                    # Core model architecture
├── testbed.py                # Advanced training framework
├── testbed_gui_v3.py         # Interactive GUI
├── Telemetry.py              # Performance monitoring
├── plot_telemetry.py         # Visualization tools
├── archetypes.py             # Archetype generation logic
├── archetype_state.py        # Per-archetype state management
├── testbed_helpers.py        # Training utilities
├── gui_panels.py             # GUI panel construction
│
├── README.md                 # This file (project overview)
├── README_ESA.md             # Model architecture documentation
├── README_TESTBED.md         # Training framework documentation
├── README_GUI.md             # GUI usage guide
├── README_TELEMETRY.md       # Telemetry system documentation
│
├── experiments/              # Saved experiment configurations
│   ├── experiment_1/
│   │   ├── config.json
│   │   └── notes.json
│   └── ...
│
├── results/                  # Training outputs
│   ├── experiment_1/
│   │   ├── config.json
│   │   ├── log.txt
│   │   ├── training.log
│   │   ├── telemetry.csv
│   │   ├── checkpoints/
│   │   │   ├── checkpoint_best.pth
│   │   │   ├── checkpoint_final.pth
│   │   │   └── checkpoint_gen_*.pth
│   │   ├── archetype_performance.json
│   │   └── transfer_metrics.json
│   └── ...
│
└── papers/                   # Research papers and references
```

## 🔬 Research Contributions

### Novel Algorithmic Contributions

1. **🏆 Adaptive-Light Algorithm (BREAKTHROUGH)**
   - **Fastest convergence**: 844 generations (40% faster than full Adaptive!)
   - **Minimal overhead**: 2 bits per parameter (16x less than Adaptive)
   - **Counter-intuitive finding**: Simpler algorithm outperforms complex adaptive
   - Sign-flip detection via XOR
   - Optimized surprise boost: `surprise^0.25 / 100`
   - **Production-ready**: Best speed/overhead tradeoff
   - 70% faster than random baseline (3.3x speedup)

2. **Adaptive Noise Floor with Surprise Augmentation**
   - Loss-aware dynamic floor: `sqrt(loss)` base scaling
   - Dual configuration for Adaptive vs Adaptive-Light
   - Adaptive: `surprise^0.25 / 90` (1410 gens)
   - Adaptive-Light: `surprise^0.25 / 100` (844 gens)
   - Empirically validated over 30+ experiments
   - No hard floor needed (self-stabilizing)

3. **Multi-Archetype Population Framework**
   - 9 base strategies × 5 magnitudes × 2 modifiers = 90 variants
   - Automatic performance tracking and ranking
   - Dynamic population adaptation (future work)
   - Clear winner identified: Adaptive-Light

4. **Clamping vs Scaling for Adaptive ES**
   - Empirical demonstration: clamping preserves convergence
   - Scaling amplifies well-tuned parameters (destroys convergence)
   - Counter-intuitive finding (topology preservation doesn't help)

### Performance Results

- **🎯 Best convergence**: 844 generations (Adaptive-Light)
- **Speedup vs random**: 3.3x (70% reduction in training time)
- **Loss precision**: <0.00005 achievable
- **Smooth dynamics**: No floor-riding behavior
- **Computational efficiency**: 1.06 sec/gen on CPU, 0.3 sec/gen on GPU
- **Memory efficiency**: 2 bits/param (Adaptive-Light) vs 32 bits (Adaptive)

## 🎨 Interactive GUI

Launch with: `python testbed_gui_v3.py`

**Features:**
- 📊 Real-time loss visualization (neon color scheme)
- 🎛️ Point-and-click configuration (4 organized panels)
- 💾 Save/load experiment configurations
- 📂 Experiment history browser
- ❓ Context help for all parameters
- ⚡ Start/stop/resume training controls

**Panels:**
1. **Model Configuration**: Architecture and task settings
2. **Training Configuration**: ES parameters and batch sizes
3. **Adaptive Configuration**: Curriculum and stopping criteria
4. **Archetype Configuration**: Population composition with presets

## 📊 Example Workflows

### Workflow 1: Baseline Experiment

```python
# Standard adaptive training
config = {
    "task": "parity",
    "n_neurons": 64,
    "population_size": 64,
    "generations": 2500,
    "learning_rate": 0.03,
    "noise_scale": 0.05,
    "archetypes": ["adaptive-standard-normal"] * 64,
    "seed": 42
}

testbed = Testbed(config, output_dir="results/baseline")
testbed.train_es()
```

### Workflow 2: Adaptive Curriculum

```python
# Tick reduction curriculum
config = {
    "adaptive_mode": "reduce_ticks",
    "ticks_per_step": 8,      # Start
    "min_ticks": 2,            # Target
    "target_loss": 0.01,       # Threshold for reduction
    "final_loss": 0.005,       # Final target
    ...
}

testbed = Testbed(config, output_dir="results/curriculum")
testbed.train_es()
```

### Workflow 3: Population Diversity

```python
# Mixed archetype population
config = {
    "archetypes": (
        ["adaptive-macro-normal"] * 8 +       # Coarse exploration
        ["adaptive-standard-normal"] * 32 +   # Main workers
        ["adaptive-trepid-normal"] * 16 +     # Fine-tuning
        ["adaptive-standard-contrarian"] * 8  # Escape mechanism
    ),
    ...
}
```

### Workflow 4: Transfer Learning

```python
# Train on seq_len=4, evaluate on multiple lengths
testbed.train_es()
testbed.evaluate_transfer(
    checkpoint_path="results/experiment/checkpoints/checkpoint_best.pth",
    seq_lengths=[2, 4, 6, 8, 12, 16],
    ticks_per_step=8
)
# Results saved to transfer_metrics.json
```

## 🐛 Troubleshooting

### Training Issues

**Not converging:**
- ✅ Try pure adaptive archetypes: `["adaptive-standard-normal"] * 64`
- ✅ Increase `population_size` to 128
- ✅ Adjust `learning_rate` (try 0.01-0.05 range)
- ✅ Increase `ticks_per_step` for harder tasks

**Slow training:**
- ✅ Use `adaptive-light` archetypes (minimal overhead)
- ✅ Reduce `population_size` to 32
- ✅ Decrease `eval_batch_size`
- ✅ Lower `checkpoint_freq`

**Memory errors:**
- ✅ Reduce `batch_size` and `population_size`
- ✅ Lower `n_neurons`
- ✅ Decrease `history_len` in model

### GUI Issues

**GUI won't launch:**
- ✅ Install tkinter: `pip install tkinter` (or `apt-get install python3-tk` on Linux)
- ✅ Check Python version (3.10+)

**Plot not updating:**
- ✅ Verify training is running (status indicator)
- ✅ Check `telemetry.csv` being written to results directory

## 📖 Citation

If you use ESA in your research, please cite:

```bibtex
@software{esa_2025,
  title={ESA: Evolving Synaptic Architecture with Advanced Evolutionary Strategies},
  author={Ryan J. Maynes},
  year={2025},
  url={https://github.com/AI-Veteran/ESA},
  note={Adaptive noise floor, multi-archetype populations, and production-ready ES training}
}
```

## 🤝 Contributing

Contributions welcome! Areas of interest:
- New archetype strategies
- Alternative gradient recombination methods
- Scalability improvements (layer-wise updates)
- Multi-task learning extensions
- Additional tasks beyond parity/arithmetic
- UI improvements or features such as KV visualization

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

**Research Inspiration:**
- Kosowski et al. (2025) - "The Dragon Hatchling" (graph recurrence)
- Darlow et al. (2025) - "Continuous Thought Machines" (Hebbian plasticity)
- Vaswani et al. (2017) - "Attention Is All You Need" (multi-head attention)
- Qiu et al. (2025) - "Evolution Strategies at Scale" (ES training)

**Algorithmic Innovations:**
- Adaptive noise floor with surprise augmentation
- Multi-archetype population diversity framework
- Adaptive-Light minimal-overhead algorithm
- Loss-aware dynamic clamping mechanism

## 📬 Contact

**GitHub**: [AI-Veteran/ESA](https://github.com/AI-Veteran/ESA)  
**Issues**: Please open an issue for questions, bugs, or feature requests

---

**ESA provides a complete platform for gradient-free neural network optimization with production-ready tooling, novel adaptive mechanisms, and comprehensive experiment management. Perfect for research, education, and experimentation with evolutionary strategies.**
