# ESA Testbed GUI

A comprehensive graphical user interface for configuring, running, and monitoring ESA training experiments with real-time visualization and experiment management.

## 🎨 Overview

The **ESA Testbed GUI** (`testbed_gui_v3.py`) provides:
- **Interactive Configuration**: Point-and-click experiment setup
- **Real-Time Monitoring**: Live training progress with neon visualizations
- **Experiment Management**: Save/load configurations, browse history
- **Context Help**: Built-in documentation for all parameters
- **Multi-Panel Layout**: Organized by configuration category

## 🚀 Quick Start

### Launch the GUI

```bash
python testbed_gui_v3.py
```

### Basic Workflow

1. **Configure Experiment** (left panel)
   - Set model parameters
   - Choose training settings
   - Configure archetypes
   - Set adaptive training options

2. **Start Training** (top right)
   - Click "Start Training"
   - Monitor real-time progress
   - View live loss plot
   - Track generation counter

3. **Save Configuration** (experiment management)
   - Name your experiment
   - Save for later reuse
   - Browse experiment history

4. **Stop/Continue** (training controls)
   - Pause training anytime
   - Resume from checkpoint
   - Early stopping support

## 📋 GUI Layout

```
┌─────────────────────────────────────────────────────────────┐
│  Experiment Management Panel                                │
│  [Experiment Name] [Save Config] [Load] [History Dropdown]  │
├─────────────────────────────┬───────────────────────────────┤
│                             │  Training Controls            │
│  Configuration Panels       │  [Start/Stop] [Status]        │
│  ━━━━━━━━━━━━━━━━━━━━━━━━━ │  ━━━━━━━━━━━━━━━━━━━━━━━━━━  │
│  1. Model Configuration     │  Real-Time Monitoring         │
│     • Task                  │  ┌──────────────────────────┐ │
│     • Neurons               │  │                          │ │
│     • Architecture          │  │   Live Loss Plot         │ │
│                             │  │   (Neon visualization)   │ │
│  2. Training Configuration  │  │                          │ │
│     • Population            │  └──────────────────────────┘ │
│     • Generations           │                              │
│     • Learning Rate         │  Current Generation: 1234    │
│     • Noise Scale           │  Current Loss: 0.00123       │
│                             │  Time Elapsed: 12:34         │
│  3. Adaptive Configuration  │                              │
│     • Adaptive Mode         │  [Context Help Toggle]       │
│     • Curriculum Settings   │                              │
│                             │  [Experiment History]        │
│  4. Archetype Configuration │  Recent: experiment_1        │
│     • Population Mix        │          experiment_2        │
│     • Magnitude Scales      │          experiment_3        │
│                             │                              │
└─────────────────────────────┴───────────────────────────────┘
```

## 🎛️ Configuration Panels

### 1. Model Configuration

**Task Selection:**
- `Parity`: Cumulative parity sequence task
- `Binary Arithmetic`: Binary addition/subtraction

**Architecture Parameters:**
- **Neurons** (16-256): Recurrent neuron count
  - More neurons → more capacity, slower training
  - Default: 64
- **KV Dim** (8-64): Attention key/value dimension
  - Higher → more expressive attention
  - Default: 16
- **Num Heads** (1-8): Multi-head attention count
  - More heads → richer context
  - Default: 4
- **History Length** (1-20): Hebbian update memory
  - Longer → more stable plasticity
  - Default: 5

**Data Parameters:**
- **Sequence Length** (2-16): Input sequence length
  - Longer → harder task
  - Default: 4
- **Ticks Per Step** (1-32): Recurrent processing ticks
  - More ticks → more computation per input
  - Default: 8

### 2. Training Configuration

**Evolution Strategy:**
- **Population Size** (32-256): ES population
  - Larger → more exploration, slower
  - Default: 64
- **Generations** (100-10000): Max training iterations
  - Stop early if target reached
  - Default: 2500

**Optimization:**
- **Learning Rate** (0.001-0.3): ES step size
  - Higher → faster updates, less stable
  - Default: 0.03
- **Noise Scale** (0.001-0.2): Initial parameter noise
  - Higher → more exploration
  - Default: 0.05
- **Damp Factor** (0.8-0.99): Noise damping rate
  - Higher → slower decay
  - Default: 0.95

**Batch Settings:**
- **Training Batch** (1-64): Samples per generation
  - Higher → more stable gradients
  - Default: 8
- **Eval Batch** (64-2048): Evaluation samples
  - Higher → more accurate metrics
  - Default: 1024

**Stopping:**
- **Target Loss** (0.0001-0.01): Early stopping threshold
  - Lower → better convergence
  - Default: 0.005

### 3. Adaptive Configuration

**Adaptive Mode:**
- `None`: Fixed configuration throughout training
- `Reduce Ticks`: Gradually decrease ticks_per_step
- `Increase Seq Len`: Progressive sequence length curriculum
- `Stop Training`: Stop when target loss reached

**Tick Reduction Settings** (mode: reduce_ticks):
- **Min Ticks** (1-16): Target tick count
  - Lower → more efficient inference
  - Default: 2
- **Target Loss** (0.0001-0.01): Threshold for reduction
  - Reached → reduce ticks by 1
  - Default: 0.01
- **Final Loss** (0.0001-0.01): Final target after reaching min_ticks
  - Default: 0.005

**Sequence Length Curriculum** (mode: increase_seq_len):
- **Max Seq Len** (4-32): Final sequence length
  - Progressive difficulty increase
  - Default: 8
- **Seq Len Step** (1-8): Increment size
  - Larger → fewer curriculum stages
  - Default: 2

### 4. Archetype Configuration

**Population Composition:**

Configure archetype mix using sliders:
- **Adaptive**: Full adaptive with direction tracking
- **Adaptive-Light**: Lightweight (2 bits/param)
- **Random**: Pure random exploration
- **Historical Best**: Bias toward best params
- **Momentum**: Direction-based momentum
- **Gradient Scaled**: Gradient-aware scaling
- **Chaotic**: Chaotic exploration
- **Orthogonal**: Orthogonal directions
- **Noise Pattern**: Consensus extraction

**Magnitude Distribution:**

Set magnitude scale mix:
- **Micro** (0.1x): Very fine-grained
- **Trepid** (0.5x): Cautious
- **Standard** (1.0x): Balanced (recommended)
- **Explorer** (2.0x): Aggressive
- **Macro** (4.0x): Coarse

**Modifiers:**
- **Orthogonal**: Enable orthogonal projection
- **Contrarian**: Add contrarian archetypes (escape mechanism)

**Quick Presets:**
- `Pure Adaptive`: All adaptive-standard-normal (fastest)
- `Mixed`: Balanced population diversity
- `Magnitude Exploration`: Multiple scale levels
- `Lightweight`: All adaptive-light (minimal overhead)

## 🎨 Visualization Features

### Real-Time Loss Plot

**Neon Color Scheme:**
- Training loss: Neon Pink (#FF10F0)
- Loss range: Gradient shading
- Grid: Subtle gray
- Background: Dark theme

**Plot Controls:**
- Auto-scaling Y-axis
- Last 200 generations shown
- Updates every generation
- Min/max shading

### Status Indicators

**Training Status:**
- 🟢 **Idle**: Ready to start
- 🔵 **Running**: Training in progress
- 🟡 **Stopping**: Graceful shutdown
- 🔴 **Error**: Check logs
- ✅ **Complete**: Target reached

**Progress Metrics:**
- Current generation
- Current loss (4 decimal places)
- Elapsed time (HH:MM:SS)
- Average time per generation

## 📁 Experiment Management

### Saving Configurations

1. **Name Experiment**: Enter descriptive name in text field
2. **Click "Save Configuration"**: Saves to `experiments/` directory
3. **Auto-Generated Files:**
   ```
   experiments/
   └── my_experiment/
       ├── config.json      # Full configuration
       └── notes.json       # Metadata (timestamp, description)
   ```

### Loading Configurations

1. **Browse History**: Use dropdown menu
2. **Select Experiment**: Click to load
3. **Auto-Populate**: All fields filled automatically
4. **Modify**: Adjust any parameters before starting

### Experiment History

**Recent Experiments Panel:**
- Shows last 10 experiments
- Click to load configuration
- Displays creation timestamp
- Notes/descriptions shown

### Directory Structure

```
experiments/
├── experiment_1/
│   ├── config.json
│   ├── notes.json
│   └── report.md         (optional, created after training)
├── experiment_2/
│   └── ...
└── experiment_3/
    └── ...

results/
├── experiment_1/
│   ├── config.json       (copy)
│   ├── log.txt
│   ├── training.log
│   ├── telemetry.csv
│   ├── checkpoints/
│   └── archetype_performance.json
└── ...
```

## 🎓 Usage Examples

### Example 1: Quick Start

1. Launch GUI: `python testbed_gui_v3.py`
2. Use default settings
3. Click "Start Training"
4. Monitor progress
5. Wait for completion

### Example 2: Adaptive Tick Reduction

1. Set **Adaptive Mode** → "Reduce Ticks"
2. Set **Ticks Per Step** → 8
3. Set **Min Ticks** → 2
4. Set **Target Loss** → 0.01
5. Set **Final Loss** → 0.005
6. Name: "tick_reduction_experiment"
7. Save configuration
8. Start training

### Example 3: Custom Archetype Mix

1. Go to **Archetype Configuration**
2. Set sliders:
   - Adaptive: 50%
   - Adaptive-Light: 25%
   - Random: 15%
   - Momentum: 10%
3. Set magnitude:
   - Standard: 70%
   - Explorer: 20%
   - Trepid: 10%
4. Enable **Contrarian** (10%)
5. Start training

### Example 4: Sequence Length Curriculum

1. Set **Adaptive Mode** → "Increase Seq Len"
2. Set **Seq Len** → 4 (starting)
3. Set **Max Seq Len** → 16
4. Set **Seq Len Step** → 2
5. Set **Target Loss** → 0.01
6. Increase **Generations** → 5000 (longer curriculum)
7. Start training

## 🔍 Context Help System

### Accessing Help

**Toggle Context Help Button**: Shows/hides detailed documentation for all parameters

**Help Content:**
- Parameter descriptions
- Recommended ranges
- Usage guidelines
- Performance implications
- Example values

### Help Categories

1. **Model Parameters**: Architecture settings
2. **Training Parameters**: ES configuration
3. **Adaptive Settings**: Curriculum options
4. **Archetype System**: Population diversity
5. **Experiment Management**: Save/load workflows

## ⚡ Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Ctrl+S` | Save configuration |
| `Ctrl+L` | Load configuration (if dropdown focused) |
| `Ctrl+Enter` | Start/stop training |
| `F1` | Toggle context help |
| `Ctrl+Q` | Quit application |

## 🐛 Troubleshooting

### GUI Issues

**Problem: GUI won't launch**
- Check Python version (3.10+)
- Install dependencies: `pip install tkinter matplotlib`
- On Linux: `sudo apt-get install python3-tk`

**Problem: Plot not updating**
- Check training is running (status indicator)
- Verify telemetry file being written
- Close and reopen GUI

**Problem: Configuration not saving**
- Check `experiments/` directory exists
- Verify write permissions
- Check experiment name is valid (no special characters)

**Problem: Training starts but immediately stops**
- Check console for error messages
- Verify configuration validity
- Check GPU/CPU availability

### Training Issues

**Problem: Loss not decreasing**
- See [README_TESTBED.md](README_TESTBED.md) troubleshooting section
- Try default configuration first
- Increase population size
- Adjust learning rate

**Problem: Training very slow**
- Reduce population size
- Decrease eval batch size
- Lower checkpoint frequency
- Use adaptive-light archetypes

**Problem: Out of memory**
- Reduce population size
- Decrease batch size
- Lower neuron count
- Close other applications

## 🎨 Customization

### Color Schemes

Edit neon color palette in `testbed_gui_v3.py`:

```python
NEON_COLORS = {
    'Neon Pink': '#FF10F0',      # Training line
    'Neon Blue': '#00D4FF',       # Alternative 1
    'Neon Green': '#39FF14',      # Alternative 2
    'Neon Yellow': '#FFFF00',     # Highlights
    'Neon Orange': '#FF6600',     # Warnings
    'Neon Red': '#FF073A',        # Errors
    'Neon Purple': '#BC13FE',     # Alternative 3
    'Neon Cyan': '#00FFFF'        # Grid lines
}
```

### Layout Modifications

The GUI uses a **dual-panel layout**:
- Left: Configuration notebooks (4 tabs)
- Right: Training controls + monitoring

Modify panel sizes in `__init__`:
```python
# Adjust pane division ratio (0.0 to 1.0)
self.main_paned.sashpos(0, 600)  # Left panel width in pixels
```

### Adding Custom Presets

Add preset configurations to archetype panel:

```python
def apply_preset(self, preset_name):
    if preset_name == "My Custom Preset":
        # Set your custom archetype mix
        self.archetype_vars["adaptive"].set(40)
        self.archetype_vars["momentum"].set(30)
        # ...
```

## 📊 Integration with Analysis Tools

### Export for Visualization

After training completes:

```bash
# Generate plots
python plot_telemetry.py results/my_experiment/telemetry.csv

# View in GUI
# File → Open → results/my_experiment/telemetry.csv
```

### Jupyter Notebook Integration

```python
import pandas as pd
import matplotlib.pyplot as plt

# Load telemetry
df = pd.read_csv('results/my_experiment/telemetry.csv')

# Custom analysis
plt.plot(df['generation'], df['gen_loss'])
plt.show()
```

## 📚 See Also

- [README_TESTBED.md](README_TESTBED.md) - Testbed API and configuration
- [README_TELEMETRY.md](README_TELEMETRY.md) - Telemetry system
- [README_ESA.md](README_ESA.md) - ESA model architecture
- [README.md](README.md) - Project overview

## 🔧 Advanced Features

### Batch Experiment Runs

Create configuration files programmatically:

```python
from testbed_gui_v3 import save_experiment_config

configs = [
    {"name": "exp1", "learning_rate": 0.01, ...},
    {"name": "exp2", "learning_rate": 0.03, ...},
    {"name": "exp3", "learning_rate": 0.05, ...}
]

for cfg in configs:
    save_experiment_config(cfg)

# Then load and run each via GUI
```

### Remote Monitoring

For headless training with GUI monitoring:

1. Train on server: `python testbed.py --config exp1.json`
2. Copy telemetry: `scp server:results/exp1/telemetry.csv .`
3. Monitor locally: Open telemetry.csv in GUI plot viewer

### Configuration Validation

The GUI validates configurations before starting:
- Range checks for all numeric parameters
- Population size validation
- Archetype sum validation (must equal population_size)
- Sequence length vs task compatibility

Invalid configurations show error dialogs with specific issues.

## 📝 Tips & Best Practices

### Configuration Management

✅ **Do:**
- Use descriptive experiment names
- Save configurations before running
- Document parameter changes in notes
- Keep experiment history organized

❌ **Don't:**
- Use special characters in names
- Delete experiments directory while training
- Modify config files manually (use GUI)
- Run multiple trainings to same output_dir

### Training Workflow

✅ **Do:**
- Start with default settings
- Monitor first 100 generations closely
- Save best checkpoints
- Use early stopping (target_loss)
- Test on smaller generations first

❌ **Don't:**
- Use extreme parameter values without testing
- Ignore warning messages
- Stop training without saving
- Modify config during training

### Performance Optimization

✅ **Do:**
- Profile with smaller populations first
- Use adaptive-light for resource constraints
- Checkpoint frequently for long runs
- Monitor memory usage

❌ **Don't:**
- Max out all parameters simultaneously
- Run without GPU if available
- Ignore slow convergence warnings
- Train indefinitely without target_loss

### Citation

If you use the Testbed GUI 'Neural Evolution Workstation' in your research, please cite:

```bibtex
@software{Neural_Evolution_Workstation_2025,
  title={Neural Evolution Workstation: Telemetry Based GUI for Evolutionary Strategies},
  author={Ryan J. Maynes},
  year={2025},
  url={https://github.com/yourusername/ESA}
}
```

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

---

**The ESA Testbed GUI makes evolutionary strategies training accessible through an intuitive interface with professional visualization and experiment management capabilities.**
