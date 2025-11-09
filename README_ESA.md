# ESA: Evolving Synaptic Architecture (Model Documentation)

The **ESA Model** is an advanced recurrent neural architecture integrating graph-structured recurrence, Hebbian plasticity, and multi-head attention for sequence processing tasks.

## 🧠 Architecture Overview

ESA combines three key components:

1. **Graph-Structured Recurrence**: Neurons connected via learnable adjacency matrix
2. **Hebbian Plasticity**: Dynamic synaptic weights based on co-activation
3. **Multi-Head Attention**: Context integration across temporal sequences

### Architectural Inspiration

- **Graph Recurrence**: "The Dragon Hatchling" (Kosowski et al., 2025)
- **Hebbian Learning**: "Continuous Thought Machines" (Darlow et al., 2025)
- **Attention Mechanisms**: "Attention Is All You Need" (Vaswani et al., 2017)

## 🏗️ Model Components

### 1. Recurrent Processing Core

```python
ESA(
    n_neurons=64,       # Number of recurrent neurons
    input_dim=1,        # Input feature dimension
    output_dim=1,       # Output feature dimension
    kv_dim=16,          # Attention key/value dimension
    num_heads=4,        # Number of attention heads
    history_len=5,      # Hebbian update history length
    seed=None           # Random seed for reproducibility
)
```

**Recurrent Neurons:**
- Learnable adjacency matrix defines connectivity
- Each neuron processes weighted inputs from connected neurons
- Non-linear activation (tanh) for state updates
- Supports variable number of processing ticks per input

**State Evolution:**
```
h_t = tanh(W_input @ x + W_recurrent @ (A ⊙ h_{t-1}))
```
Where:
- `h_t`: Neuron states at time t
- `A`: Adjacency matrix (learnable connectivity)
- `⊙`: Element-wise multiplication
- `W_input`, `W_recurrent`: Learnable weight matrices

### 2. Hebbian Plasticity

**Dynamic Synaptic Weights:**
```python
# Hebbian update (covariance-based)
hebbian_update = (state @ state.T) / batch_size
hebbian_weights = moving_average(hebbian_update, history_len=5)
```

**Properties:**
- Captures co-activation patterns between neurons
- Maintains rolling history for stability
- Modulates recurrent connectivity dynamically
- Enables learning of temporal dependencies

**Update Rule:**
```
ΔW_ij = η * h_i * h_j  (Hebbian learning)
W_ij(t) = α * W_ij(t-1) + (1-α) * ΔW_ij  (moving average)
```

### 3. Multi-Head Attention

**Context Integration:**
```python
MultiHeadAttention(
    embed_dim=n_neurons,
    num_heads=4,
    kv_dim=16,
    batch_first=True
)
```

**Mechanism:**
- Query: Current neuron states
- Key/Value: Historical states (context buffer)
- Outputs: Context-aware state representations
- Multiple attention heads capture different patterns

**Attention Computation:**
```
Attention(Q, K, V) = softmax(Q @ K^T / √d_k) @ V
MultiHead = Concat(head_1, ..., head_h) @ W_o
```

### 4. Retrieval System

**Episodic Memory Retrieval:**
- Key-based retrieval from historical states
- Similarity-based memory access
- Hebbian-weighted state matching
- Optional probabilistic sampling

**Retrieval Process:**
```python
def retrieve(self, query, context_buffer):
    # Compute similarity scores
    scores = query @ context_buffer.T
    
    # Apply Hebbian weights (if available)
    if self.use_hebbian_for_retrieval:
        scores = scores * hebbian_weights
    
    # Sample based on similarity
    probs = softmax(scores / temperature)
    retrieved = sample(context_buffer, probs)
    
    return retrieved
```

## 🔧 Model Parameters

### Core Parameters

| Parameter | Description | Default | Recommended Range |
|-----------|-------------|---------|-------------------|
| `n_neurons` | Recurrent neuron count | 64 | 16-256 |
| `input_dim` | Input feature dimension | 1 | 1-128 |
| `output_dim` | Output feature dimension | 1 | 1-128 |
| `kv_dim` | Attention key/value size | 16 | 8-64 |
| `num_heads` | Attention head count | 4 | 1-8 |
| `history_len` | Hebbian memory window | 5 | 1-20 |
| `seed` | Random seed | None | Any int |

### Derived Parameters

- **Total Parameters**: ~O(n_neurons²) (dominated by adjacency and recurrent weights)
- **Attention Parameters**: `num_heads * kv_dim * n_neurons`
- **Hebbian Storage**: `n_neurons²` per timestep in history

### Parameter Count Example (n_neurons=64)

```
Adjacency Matrix:     64 × 64    = 4,096
Input Projection:     1 × 64     = 64
Recurrent Weights:    64 × 64    = 4,096
Output Projection:    64 × 1     = 64
Attention (4 heads):  4 × 16 × 64 = 4,096
─────────────────────────────────────
Total:                            ~12,416 parameters
```

## 🚀 Usage Examples

### Basic Training

```python
import torch
from ESA import ESA, device

# Create model
model = ESA(
    n_neurons=64,
    input_dim=1,
    output_dim=1,
    kv_dim=16,
    num_heads=4,
    history_len=5,
    seed=42
)

# Generate sample data
batch_size = 8
seq_len = 4
x = torch.randn(batch_size, seq_len, 1, device=device)

# Forward pass with 8 recurrent ticks per step
output = model(x, ticks_per_step=8)

print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")
# Output: torch.Size([batch_size, seq_len, output_dim])
```

### Inspection and Analysis

```python
# Get model state
state = model.get_state()
print(f"Neuron states: {state.shape}")  # [n_neurons]

# Access Hebbian weights
hebbian = model.hebbian_weights
print(f"Hebbian connectivity: {hebbian.shape}")  # [n_neurons, n_neurons]

# Inspect adjacency (learned connectivity)
adjacency = model.adjacency
print(f"Adjacency matrix: {adjacency.shape}")  # [n_neurons, n_neurons]

# Check attention weights
# Available after forward pass in model.attention module
```

### Custom Forward Pass

```python
# Variable tick processing
for ticks in [2, 4, 8, 16]:
    output = model(x, ticks_per_step=ticks)
    print(f"Ticks={ticks}, Output mean: {output.mean():.4f}")

# Access intermediate states
model.reset_state()
outputs = []
for i in range(seq_len):
    x_t = x[:, i:i+1, :]
    out = model(x_t, ticks_per_step=8)
    outputs.append(out)
    state = model.get_state()
    print(f"Step {i}, State magnitude: {state.abs().mean():.4f}")
```

### Serialization

```python
# Save model
torch.save(model.state_dict(), 'esa_model.pth')

# Load model
new_model = ESA(n_neurons=64, input_dim=1, output_dim=1)
new_model.load_state_dict(torch.load('esa_model.pth'))
new_model.eval()
```

## 🔬 Technical Details

### State Management

**Context Buffer:**
- Rolling window of recent neuron states
- Used for attention queries
- Configurable size (default: 10 timesteps)
- GPU-efficient circular buffer implementation

**State Reset:**
```python
model.reset_state()  # Clear hidden states
model.clear_context()  # Clear context buffer
```

### Numerical Stability

**Safeguards:**
- Gradient clipping in recurrent connections
- Hebbian weight normalization
- Attention temperature scaling
- Optional dropout (not in current implementation)

**Precision:**
- Default: FP32
- FP16 tested but not recommended for ES training
  - Reduces exploration diversity
  - Better for gradient-based methods

### Memory Complexity

**Forward Pass:**
- O(n_neurons²) for recurrent connections
- O(seq_len × n_neurons²) for Hebbian history
- O(seq_len × n_neurons × kv_dim × num_heads) for attention

**Storage:**
- Model parameters: ~12KB (for n_neurons=64, FP32)
- Hebbian history: ~5 × n_neurons² × 4 bytes
- Context buffer: ~10 × batch_size × n_neurons × 4 bytes

## 🧪 Research Insights

### Graph-Structured Recurrence

**Advantages:**
- More expressive than fully-connected RNNs
- Learned sparsity patterns
- Specialized neuron roles emerge
- Better gradient flow than dense connections

**Observations:**
- Adjacency matrix learns clustered structures
- Some neurons become "hub" nodes
- Others specialized for specific patterns

### Hebbian Plasticity

**Advantages:**
- Captures statistical dependencies
- Meta-learning capability
- No backpropagation required for weight updates
- Biologically plausible

**Observations:**
- Stabilizes after ~500 forward passes
- Co-activation patterns align with task structure
- History length critically important (5-10 optimal)

### Multi-Head Attention

**Advantages:**
- Context-aware state updates
- Long-range dependency handling
- Interpretable attention patterns

**Observations:**
- Different heads specialize in different ranges
- Some attend to recent states, others to distant
- Attention entropy correlates with task difficulty

## 🎯 Performance Characteristics

### Computational Cost

**Forward Pass (n_neurons=64, seq_len=4, ticks=8, batch=8):**
- CPU (Ryzen 9 5900X): ~10ms
- GPU (modern NVIDIA): ~2ms
- Memory: ~50MB peak

**Scaling:**
- O(n_neurons²) per tick
- O(seq_len × ticks_per_step) total
- O(batch_size) parallelism

### Training Efficiency

**ES Training (population_size=64):**
- ~1.06 seconds per generation (CPU)
- ~0.3 seconds per generation (GPU)
- Memory: ~200MB for population

**Convergence:**
- Parity task (seq_len=4): 1410 generations
- Binary arithmetic: ~2000 generations
- Sequence length scales roughly linearly

## 🛠️ Customization

### Modifying Architecture

**Add Layers:**
```python
class MultiLayerESA(ESA):
    def __init__(self, n_neurons=64, n_layers=2, **kwargs):
        super().__init__(n_neurons=n_neurons, **kwargs)
        self.layers = nn.ModuleList([
            ESA(n_neurons, **kwargs) for _ in range(n_layers)
        ])
    
    def forward(self, x, ticks_per_step=8):
        for layer in self.layers:
            x = layer(x, ticks_per_step)
        return x
```

**Custom Attention:**
```python
# Replace MultiHeadAttention with custom mechanism
model.attention = CustomAttentionModule(...)
```

**Modify Hebbian Update:**
```python
class CustomHebbianESA(ESA):
    def update_hebbian(self, state):
        # Your custom Hebbian rule
        update = custom_correlation(state)
        self.hebbian_weights = moving_average(update, self.history_len)
```

### Task-Specific Adaptations

**Binary Input:**
```python
model = ESA(input_dim=2, output_dim=1)  # For binary strings
```

**Multi-Class Output:**
```python
model = ESA(input_dim=1, output_dim=10)  # 10-class classification
logits = model(x)
probs = F.softmax(logits, dim=-1)
```

**Sequence-to-Sequence:**
```python
encoder = ESA(n_neurons=64, input_dim=input_dim, output_dim=latent_dim)
decoder = ESA(n_neurons=64, input_dim=latent_dim, output_dim=output_dim)

# Encode
latent = encoder(src_seq)
# Decode
output = decoder(latent)
```

## 📊 Telemetry Integration

The model automatically tracks:

```python
# Recorded during forward pass
model.telemetry.record_scalar("forward_pass_sec", duration)
model.telemetry.record_scalar("state_magnitude", state.abs().mean())
model.telemetry.incr("retrieval_attempts")
model.telemetry.incr("retrieval_hits", n_hits)

# Access telemetry
recent_time = model.telemetry.get_recent_mean("forward_pass_sec")
hit_rate = model.telemetry.get_rate("retrieval_hits", "retrieval_attempts")
```

See [README_TELEMETRY.md](README_TELEMETRY.md) for full documentation.

## 🐛 Troubleshooting

### Common Issues

**Problem: NaN losses during training**
- Reduce learning rate
- Check input data normalization
- Verify gradient clipping enabled
- Inspect Hebbian weights for instability

**Problem: No convergence**
- Increase ticks_per_step (more processing per input)
- Increase n_neurons (more capacity)
- Check task difficulty vs architecture
- Verify data generation correctness

**Problem: Slow forward pass**
- Reduce ticks_per_step
- Decrease n_neurons
- Lower batch_size
- Consider GPU acceleration

**Problem: Memory errors**
- Reduce batch_size
- Lower n_neurons
- Decrease history_len
- Clear context more frequently

## 📚 See Also

- [README_TESTBED.md](README_TESTBED.md) - Advanced training framework
- [README_GUI.md](README_GUI.md) - Interactive experiment GUI
- [README_TELEMETRY.md](README_TELEMETRY.md) - Performance monitoring
- [README.md](README.md) - Project overview

## 📖 Citation

If you use ESA in your research, please cite:

```bibtex
@software{esa_2025,
  title={ESA: Evolving Synaptic Architecture},
  author={Ryan J. Maynes},
  year={2025},
  url={https://github.com/AI-Veteran/ESA}
}
```

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

---

**The ESA model provides a flexible, biologically-inspired architecture for sequence processing with graph-structured recurrence, Hebbian plasticity, and attention mechanisms.**
