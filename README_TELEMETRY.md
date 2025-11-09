# ESA Telemetry System

A comprehensive performance monitoring and metrics tracking system for ESA training, providing real-time statistics, historical data, and CSV export capabilities.

## 📊 Overview

The **Telemetry** class (`Telemetry.py`) provides:
- **Scalar Tracking**: Record and aggregate numeric metrics
- **Counter Management**: Track event occurrences
- **Timer Utilities**: Measure operation durations
- **Historical Data**: Rolling window of recent values
- **CSV Export**: Structured data export for analysis
- **Statistical Aggregation**: Min/max/mean/sum computations

## 🚀 Quick Start

### Basic Usage

```python
from Telemetry import TELEMETRY

# Record scalar metrics
TELEMETRY.record_scalar("loss", 0.123)
TELEMETRY.record_scalar("reward", 0.456)

# Increment counters
TELEMETRY.incr("forward_passes")
TELEMETRY.incr("successful_retrievals", 5)

# Time operations
TELEMETRY.time_start("training_step")
# ... do work ...
duration = TELEMETRY.time_end("training_step")

# Get statistics
recent_loss = TELEMETRY.get_recent_mean("loss")
hit_rate = TELEMETRY.get_rate("cache_hits", "cache_attempts")

# Export to CSV
TELEMETRY.to_row(extra={"generation": 100}, reset=True)
TELEMETRY.flush_csv("telemetry.csv")
```

### Integration with ESA

The telemetry system is automatically integrated:

```python
from ESA import ESA

model = ESA(n_neurons=64)

# Telemetry automatically tracks:
# - Forward pass timing
# - Retrieval hit rates
# - Hebbian update statistics
# - Attention weights
# - State magnitudes

# Access via model
model.telemetry.record_scalar("custom_metric", value)
```

## 📋 API Reference

### Core Methods

#### `record_scalar(name, value)`

Record a numeric metric value.

**Parameters:**
- `name` (str): Metric identifier
- `value` (float): Numeric value to record

**Behavior:**
- Accumulates sum, count, min, max
- Maintains rolling history (default: 200 values)
- Automatically converts to float

**Example:**
```python
TELEMETRY.record_scalar("loss", 0.123)
TELEMETRY.record_scalar("accuracy", 0.95)
TELEMETRY.record_scalar("learning_rate", 0.01)
```

#### `incr(name, n=1)`

Increment a counter.

**Parameters:**
- `name` (str): Counter identifier
- `n` (int): Increment amount (default: 1)

**Example:**
```python
TELEMETRY.incr("epochs")
TELEMETRY.incr("samples_processed", 32)
TELEMETRY.incr("cache_hits")
```

#### `time_start(name)`

Start timing an operation.

**Parameters:**
- `name` (str): Timer identifier

**Example:**
```python
TELEMETRY.time_start("forward_pass")
```

#### `time_end(name)`

End timing and record duration.

**Parameters:**
- `name` (str): Timer identifier (must match `time_start`)

**Returns:**
- `float`: Duration in seconds, or `None` if timer not found

**Behavior:**
- Automatically records `{name}_sec` scalar
- Removes timer from active timers

**Example:**
```python
TELEMETRY.time_start("forward_pass")
output = model(input)
duration = TELEMETRY.time_end("forward_pass")
print(f"Forward pass took {duration:.4f} seconds")
```

#### `get_recent_mean(name)`

Get mean of recent values.

**Parameters:**
- `name` (str): Metric identifier

**Returns:**
- `float`: Mean of values in history window, or `None` if no data

**Example:**
```python
recent_loss = TELEMETRY.get_recent_mean("loss")
if recent_loss is not None:
    print(f"Recent average loss: {recent_loss:.4f}")
```

#### `get_rate(numerator_name, denominator_name)`

Compute rate from two counters.

**Parameters:**
- `numerator_name` (str): Numerator counter
- `denominator_name` (str): Denominator counter

**Returns:**
- `float`: Rate (numerator / denominator), or 0.0 if denominator is 0

**Example:**
```python
hit_rate = TELEMETRY.get_rate("cache_hits", "cache_attempts")
print(f"Cache hit rate: {hit_rate:.2%}")
```

#### `to_row(extra=None, reset=True)`

Build CSV row from current metrics.

**Parameters:**
- `extra` (dict, optional): Additional key-value pairs to include
- `reset` (bool): Whether to reset accumulators after row creation

**Behavior:**
- Computes means for all scalars
- Includes all counters
- Adds extra fields
- Optionally resets for next row

**Example:**
```python
TELEMETRY.to_row(
    extra={
        "generation": 100,
        "population_size": 64,
        "learning_rate": 0.03
    },
    reset=True
)
```

#### `flush_csv(filepath)`

Write accumulated rows to CSV file.

**Parameters:**
- `filepath` (str): Output CSV file path

**Behavior:**
- Creates file if it doesn't exist
- Writes header on first call
- Appends all buffered rows
- Clears row buffer after writing

**Example:**
```python
# Every generation
TELEMETRY.to_row(extra={"gen": gen}, reset=True)

# Periodically flush to disk
if gen % 100 == 0:
    TELEMETRY.flush_csv("telemetry.csv")

# Final flush
TELEMETRY.flush_csv("telemetry.csv")
```

### Configuration

#### History Length

Control rolling window size:

```python
from Telemetry import Telemetry

# Custom history length (default: 200)
telemetry = Telemetry(hist_len=500)
```

**Trade-offs:**
- Larger: More stable recent means, more memory
- Smaller: More responsive to changes, less memory

## 📊 Standard Metrics

### ESA Model Metrics

The ESA model automatically tracks:

| Metric | Description | Unit |
|--------|-------------|------|
| `forward_pass_sec` | Forward pass duration | seconds |
| `retrieval_hits` | Successful memory retrievals | count |
| `retrieval_attempts` | Total retrieval attempts | count |
| `state_magnitude` | Mean neuron state magnitude | float |
| `hebbian_update_magnitude` | Mean Hebbian weight change | float |
| `attention_entropy` | Attention distribution entropy | nats |

### Testbed Training Metrics

The testbed tracks additional metrics:

| Metric | Description | Unit |
|--------|-------------|------|
| `gen_loss` | Current generation loss | float |
| `avg_reward` | Mean population reward | float |
| `reward_std` | Reward standard deviation | float |
| `ticks_per_step` | Current tick count | int |
| `seq_len` | Current sequence length | int |
| `avg_noise_scale` | Mean parameter noise scale | float |
| `noise_global_multiplier` | Global noise multiplier | float |
| `kept_frac` | Fraction of non-zero gradients | float (0-1) |
| `damp_frac` | Fraction of direction changes | float (0-1) |
| `surprise` | Absolute loss change | float |
| `grad_norm` | Gradient L2 norm | float |
| `operation_is_add` | Binary arithmetic operation | 0 or 1 |

### Archetype Performance Metrics

Per-archetype tracking (every 10 generations):

| Metric | Description |
|--------|-------------|
| `archetype_top1_reward` | Best archetype reward |
| `archetype_top1_label_hash` | Best archetype identifier |
| `archetype_top2_reward` | 2nd best reward |
| ... | ... |
| `archetype_top5_reward` | 5th best reward |

### Gradient Recombination Metrics

Method-specific gradient statistics:

| Metric | Description |
|--------|-------------|
| `grad_method` | Method name (hashed) |
| `grad_top_tier_count` | Top-tier population size |
| `grad_mid_tier_count` | Mid-tier population size |
| `grad_bottom_tier_count` | Bottom-tier size |
| `grad_avg_contribution` | Mean gradient contribution |
| `grad_top_pattern_strength` | Top-tier pattern magnitude |
| `grad_mid_pattern_strength` | Mid-tier pattern magnitude |

## 📈 Data Analysis

### Loading Telemetry Data

```python
import pandas as pd
import matplotlib.pyplot as plt

# Load CSV
df = pd.read_csv('telemetry.csv')

# Basic statistics
print(df.describe())

# Plot training curve
plt.figure(figsize=(10, 6))
plt.plot(df['generation'], df['gen_loss'])
plt.xlabel('Generation')
plt.ylabel('Loss')
plt.title('Training Progress')
plt.show()
```

### Common Analyses

#### Training Progress

```python
# Loss over time
plt.plot(df['generation'], df['gen_loss'], label='Loss')
plt.plot(df['generation'], df['avg_reward'], label='Reward')
plt.legend()
plt.show()

# Convergence check
final_100_loss = df['gen_loss'].tail(100).mean()
print(f"Final 100 gen average loss: {final_100_loss:.6f}")
```

#### Noise Dynamics

```python
# Noise scale evolution
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))

ax1.plot(df['generation'], df['avg_noise_scale'])
ax1.set_ylabel('Avg Noise Scale')

ax2.plot(df['generation'], df['noise_global_multiplier'])
ax2.set_ylabel('Global Multiplier')

ax3.plot(df['generation'], df['kept_frac'], label='Kept')
ax3.plot(df['generation'], df['damp_frac'], label='Damped')
ax3.set_ylabel('Fraction')
ax3.legend()

plt.xlabel('Generation')
plt.tight_layout()
plt.show()
```

#### Surprise Analysis

```python
# Surprise events
surprise_threshold = 0.5
high_surprise = df[df['surprise'] > surprise_threshold]

print(f"High surprise events: {len(high_surprise)}")
print(f"Generations: {high_surprise['generation'].tolist()}")

# Correlation with loss
plt.scatter(df['surprise'], df['gen_loss'], alpha=0.5)
plt.xlabel('Surprise')
plt.ylabel('Loss')
plt.title('Surprise vs Loss')
plt.show()
```

#### Archetype Performance

```python
# Top archetype trends
fig, axes = plt.subplots(5, 1, figsize=(12, 15), sharex=True)

for i in range(5):
    col = f'archetype_top{i+1}_reward'
    if col in df.columns:
        axes[i].plot(df['generation'], df[col])
        axes[i].set_ylabel(f'Top {i+1} Reward')

plt.xlabel('Generation')
plt.tight_layout()
plt.show()
```

### Statistical Tests

```python
import numpy as np
from scipy import stats

# Test for convergence
early_loss = df['gen_loss'].head(100).mean()
late_loss = df['gen_loss'].tail(100).mean()
improvement = (early_loss - late_loss) / early_loss * 100

print(f"Improvement: {improvement:.2f}%")

# Stationarity test (for convergence detection)
window = 50
rolling_mean = df['gen_loss'].rolling(window=window).mean()
rolling_std = df['gen_loss'].rolling(window=window).std()

# Check if std is decreasing (converging)
convergence_point = None
for i in range(len(rolling_std) - 1):
    if rolling_std.iloc[i+1] < rolling_std.iloc[i] * 0.5:
        convergence_point = df['generation'].iloc[i]
        break

if convergence_point:
    print(f"Convergence detected at generation {convergence_point}")
```

## 🔧 Advanced Usage

### Custom Telemetry Subclass

```python
from Telemetry import Telemetry

class CustomTelemetry(Telemetry):
    def __init__(self, hist_len=200):
        super().__init__(hist_len)
        self.custom_data = []
    
    def record_custom(self, data):
        """Record custom structured data"""
        self.custom_data.append(data)
    
    def export_custom(self, filepath):
        """Export custom data"""
        import json
        with open(filepath, 'w') as f:
            json.dump(self.custom_data, f)

# Use custom telemetry
custom_tel = CustomTelemetry(hist_len=500)
model.telemetry = custom_tel
```

### Conditional Recording

```python
# Only record if condition met
if loss < previous_loss:
    TELEMETRY.record_scalar("improvement", previous_loss - loss)

# Sample-based recording (reduce overhead)
if generation % 10 == 0:
    TELEMETRY.record_scalar("detailed_metric", expensive_computation())
```

### Multi-Run Aggregation

```python
import pandas as pd
import glob

# Load multiple runs
runs = []
for filepath in glob.glob('results/*/telemetry.csv'):
    df = pd.read_csv(filepath)
    df['run'] = filepath.split('/')[1]  # Extract run name
    runs.append(df)

# Combine
all_runs = pd.concat(runs, ignore_index=True)

# Aggregate statistics
mean_loss = all_runs.groupby('generation')['gen_loss'].mean()
std_loss = all_runs.groupby('generation')['gen_loss'].std()

# Plot with confidence intervals
plt.plot(mean_loss.index, mean_loss.values, label='Mean')
plt.fill_between(
    mean_loss.index,
    mean_loss - std_loss,
    mean_loss + std_loss,
    alpha=0.3,
    label='±1 Std'
)
plt.legend()
plt.show()
```

### Real-Time Monitoring

```python
import time
import pandas as pd

def monitor_training(telemetry_path, interval=5):
    """Monitor training in real-time"""
    last_gen = -1
    
    while True:
        try:
            df = pd.read_csv(telemetry_path)
            current_gen = df['generation'].iloc[-1]
            
            if current_gen > last_gen:
                loss = df['gen_loss'].iloc[-1]
                reward = df['avg_reward'].iloc[-1]
                print(f"Gen {current_gen}: Loss={loss:.6f}, Reward={reward:.6f}")
                last_gen = current_gen
            
            time.sleep(interval)
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(interval)

# Run in separate thread/process
monitor_training('results/experiment/telemetry.csv')
```

## 📊 Visualization Tools

### Using plot_telemetry.py

```bash
# Generate all plots
python plot_telemetry.py results/experiment/telemetry.csv

# Save to directory
python plot_telemetry.py results/experiment/telemetry.csv --save-dir plots

# Show summary only
python plot_telemetry.py results/experiment/telemetry.csv --summary

# Custom window size
python plot_telemetry.py results/experiment/telemetry.csv --window 100
```

### Custom Plotting

```python
import matplotlib.pyplot as plt
import pandas as pd

def plot_training_dashboard(telemetry_path):
    """Create comprehensive training dashboard"""
    df = pd.read_csv(telemetry_path)
    
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Loss curve
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(df['generation'], df['gen_loss'], linewidth=2)
    ax1.set_title('Training Loss', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Generation')
    ax1.set_ylabel('Loss')
    ax1.grid(alpha=0.3)
    
    # Noise dynamics
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(df['generation'], df['avg_noise_scale'], label='Avg Scale')
    ax2.plot(df['generation'], df['noise_global_multiplier'], label='Multiplier')
    ax2.set_title('Noise Dynamics')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    # Reward statistics
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(df['generation'], df['avg_reward'], label='Mean')
    ax3.plot(df['generation'], df['reward_std'], label='Std')
    ax3.set_title('Reward Statistics')
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    # Gradient metrics
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.plot(df['generation'], df['kept_frac'], label='Kept')
    ax4.plot(df['generation'], df['damp_frac'], label='Damped')
    ax4.set_title('Gradient Fractions')
    ax4.legend()
    ax4.grid(alpha=0.3)
    
    # Surprise
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.plot(df['generation'], df['surprise'])
    ax5.set_title('Surprise (Loss Delta)')
    ax5.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='Threshold')
    ax5.legend()
    ax5.grid(alpha=0.3)
    
    plt.savefig('training_dashboard.png', dpi=150, bbox_inches='tight')
    plt.show()

plot_training_dashboard('results/experiment/telemetry.csv')
```

## 🐛 Troubleshooting

### Common Issues

**Problem: CSV not flushing**
- Call `flush_csv()` explicitly
- Check write permissions
- Verify file path is valid

**Problem: Memory usage growing**
- Reduce `hist_len` in constructor
- Flush to CSV more frequently
- Reset accumulator with `to_row(reset=True)`

**Problem: Missing metrics**
- Verify metric name spelling
- Check if metric was actually recorded
- Ensure `to_row()` called before `flush_csv()`

**Problem: Incorrect statistics**
- Check `reset=True` in `to_row()` if computing per-generation stats
- Verify history length is appropriate for window
- Check for numeric overflow (use float64 if needed)

## 📚 See Also

- [README_TESTBED.md](README_TESTBED.md) - Testbed training framework
- [README_GUI.md](README_GUI.md) - GUI for experiment management
- [README_ESA.md](README_ESA.md) - ESA model architecture
- [plot_telemetry.py](plot_telemetry.py) - Visualization scripts

### Citation

If you use the Telemetry system in your research, please cite:

```bibtex
@software{esa_telemetry_2025,
  title={ESA Telemetry: Real-Time Signal Telemetry Module},
  author={Ryan J. Maynes},
  year={2025},
  url={https://github.com/yourusername/ESA}
}
```

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

---

**The ESA Telemetry system provides production-grade performance monitoring with minimal overhead and comprehensive analytics capabilities.**
