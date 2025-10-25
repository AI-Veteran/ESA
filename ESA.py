import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import time
from Telemetry import TELEMETRY

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ESA(nn.Module):
    """
    Evolving Synaptic Architecture
    An advanced recurrent neural architecture integrating Hebbian plasticity,
    multi-head attention, and evolutionary strategies for training.
    Designed for sequence processing tasks with evolutionary strategies (ES) as written.
    This can be adapted for supervised learning, reinforcement learning, or other paradigms.
    Or adapted to alternate tasks as needed. There is a lot of flexibility here.
    For instance, you could swap out the ES training for backpropagation through time (BPTT).
    Or you could adapt the architecture for transformer-style processing by modifying the recurrence.
    Or you could add convolutional layers for spatial data processing.
    It is a highly flexible architecture that can be tailored to a wide range of tasks.
    As is, this is a demonstration of the core ESA architecture trained with ES on a simple parity task.
    It also serves as a foundation for future extensions, such as adding hierarchical self-aware episodic memory (HSAM).

    Features include:
    - Graph-structured recurrent connections. ("The Dragon Hatchling", Kosowski et al., 2025)
    - Hebbian synaptic plasticity for dynamic state updates. ("Continuous Thought Machines", Darlow et al., 2025)
    - Multi-head attention for context integration. ("Attention Is All You Need", Vaswani et al., 2017)
    - Evolutionary Strategies (ES) for training. ("Evolution Strategies at Scale", Qiu et al., 2025)
    - Optional hierarchical episodic memory (HSAM) for enhanced recall. (In progress, not included in this version)
    """
    def __init__(self,
                 n_neurons=32,
                 input_dim=1,
                 output_dim=1,
                 kv_dim=16,
                 num_heads=4,
                 history_len=5,
                 seed=None):
        super().__init__()
        """
        ESA Initialization
        Initializes the ESA model with specified parameters.
        Args:
            n_neurons (int): Number of neurons in the recurrent layer.
            input_dim (int): Dimensionality of the input features.
            output_dim (int): Dimensionality of the output features.
            kv_dim (int): Dimensionality of keys and values for attention.
            num_heads (int): Number of attention heads.
            history_len (int): Length of history for Hebbian updates.
            seed (int, optional): Random seed for reproducibility.
        Returns:
            None
        """
        # NOTE [LOCKED LOGIC]: The ESA core (state update, attention fusion, and ES loop)
        # is the current best-performing configuration. Avoid modifying this path unless
        # you run the short ESA test and full training and confirm equal-or-better results.
        if seed is not None:
            torch.manual_seed(seed) # Set seed for reproducibility
        self.adj = (torch.rand(n_neurons, n_neurons) > 0.5).float().to(device) # Random adjacency
        self.G = nn.Parameter(torch.rand(n_neurons, n_neurons).to(device) * self.adj) # Weighted connections
        self.u = 0.1 # Hebbian update rate (could be converted to a learnable parameter)
        self.input_embed = nn.Linear(input_dim, n_neurons).to(device) # Input embedding
        self.output_proj = nn.Linear(n_neurons, output_dim).to(device) # Output projection
        self.history_len = history_len # History length for Hebbian updates
        self.kv_dim = kv_dim # Key/value dimensionality for attention
        self.key_proj = nn.Linear(n_neurons, kv_dim).to(device) # Key projection
        self.value_proj = nn.Linear(n_neurons, kv_dim).to(device) # Value projection
        self.query_proj = nn.Linear(n_neurons, kv_dim).to(device) # Query projection
        self.attn = nn.MultiheadAttention(kv_dim, num_heads).to(device) # Multi-head attention
        self.out_attn_proj = nn.Linear(kv_dim, n_neurons).to(device) # Attention output projection
        
        self.ln = nn.LayerNorm(n_neurons).to(device) # Layer normalization
        # use the global telemetry singleton
        self.telemetry = TELEMETRY


    def forward(self, input_seq, seed=None, ticks_per_step: int = 8):
        """
        Forward pass through the ESA model.
        Args:
            input_seq (torch.Tensor): Input sequence of shape (batch_size, seq_len, input_dim).
            seed (int, optional): Random seed for reproducibility.
            ticks_per_step (int): Number of ticks per input step.
        Returns:
            torch.Tensor: Output sequence of shape (batch_size, seq_len, output_dim).
        """
        # NOTE [LOCKED LOGIC]: Do not change the tick loop count, normalization order,
        # or the attention addition site without validating convergence.
        
        self.telemetry.time_start("forward")
        if seed is not None:
            torch.manual_seed(seed)
        batch_size, seq_len, _ = input_seq.shape
        outputs = []
        sigma = torch.randn(batch_size, self.G.size(0), self.G.size(1)).to(device) * 0.01 + 0.1
        x = torch.zeros(batch_size, self.G.size(0)).to(device)
        history = deque(maxlen=self.history_len)
        keys_list = []
        values_list = []
        for t in range(seq_len):
            inp = input_seq[:, t, :]
            embed = self.input_embed(inp)
            x = x + embed
            x = self.ln(x)
            for tick in range(ticks_per_step):
                """
                Ticks in ESA are the core recurrent updates where the state message is updated.
                The input embedding is added once per step, followed by multiple ticks of state updates.
                This effectively allows the network to refine its internal state before producing an output.
                For the memory system, a query is made at specified intervals to retrieve relevant episodic information.
                Ideally, the number of ticks per step and query frequency are tuned for the task at hand.
                For robotics, increasing ticks in response to task complexity can improve performance.
                In theory, you can train on more ticks then reduce once loss reaches the loss threshold.
                This teaches the network to make efficient use of its recurrent dynamics.
                Over time, the network can learn to minimize the number of ticks needed for accurate outputs.
                Inspired by Continuous Thought Machines by Darlow, et al. (2025) who reference four other papers:
                * Louis Kirsch and Jürgen Schmidhuber. Meta learning backpropagation and improving it. (2021)
                * Pedersen, et al. Structurally flexible neural networks: Evolving the building blocks for general agents (2024)
                * Kirsch, et al. Introducing symmetries to black box meta reinforcement learning. (2022)
                * Schwarzschild, et al. Can you learn an algorithm? generalizing from easy to hard problems with recurrent networks (2021)
                """
                # NOTE [LOCKED LOGIC]: State message update and Hebbian plasticity.
                messages = torch.bmm(sigma * self.G.unsqueeze(0), x.unsqueeze(2)).squeeze(2) # message: (B, N)
                y = F.relu(messages) # relu activation (B, N)
                history.append(x.clone()) # Store pre-update x for Hebbian updates
                if len(history) > 0: # Hebbian update
                    hist_stack = torch.stack(list(history), dim=1) # (B, H, N) stack history
                    x_hist_mean = hist_stack.mean(dim=1) # (B, N) mean over history
                    hebb = torch.bmm(x_hist_mean.unsqueeze(2), y.unsqueeze(1)) # (B, N, N) Hebbian update
                    sigma = (1 - self.u) * sigma + self.u * hebb # (B, N, N) Hebbian update
                    sigma = torch.clamp(sigma, -10, 10) # prevent explosion
                K = self.key_proj(x).unsqueeze(1) # (B, 1, kv_dim) state key
                V = self.value_proj(x).unsqueeze(1) # (B, 1, kv_dim) state value
                keys_list.append(K) # (B, 1, kv_dim) state key
                values_list.append(V) # (B, 1, kv_dim) state value
                """
                This last block of code regarding messages and history updates is crucial for the recurrent dynamics of the network.
                It implements a form of Hebbian plasticity to update the state message, allowing the network to adapt its internal state over time.
                The keys and values are then projected for use in the memory retrieval system.
                Note that these updates occur at every tick, enabling the network to refine its state continuously. 
                Even at test time, this dynamic adaptation can enhance performance.
                This mechanism allows the model to evolve its internal representations in response to the input,
                enabling more flexible and context-aware processing, a layer of adaptability beyond static weights.
                This is a layer of plasticity that complements the fixed recurrent connections defined by G.
                This enables a form of short-term memory that can capture temporal dependencies in the input sequence.
                The keys and values collected here form the basis for the attention mechanism,
                allowing the network to selectively focus on relevant past states.
                This also means that in future training, the G matrix which was updated at test time will influence learning.
                Essentially, this helps transition from short-term plasticity to longer-term weight updates during training.
                Running nightly training on a day's worth of test-time data helps the model consolidate these dynamics into its weights.
                This can enable robots that adapt and improve their performance over time as they encounter more data and gain experience.
                On top of the continuous learning benefits, this Hebbian mechanism also enriches the representational capacity of the network.
                It allows for real-time adaptation to inputs, which is particularly valuable in dynamic environments.
                Also inspired by Continuous Thought Machines by Darlow, et al. (2025). Thanks guys!
                """

                if len(keys_list) > 0: # Apply attention fusion
                    """
                    This block applies multi-head attention to fuse information from the collected keys and values.
                    Notably, the attention output is added to the state message before normalization.
                    This attention mechanism allows the network to integrate relevant past information
                    from the keys and values from the current sequence, the hebbian-updated state, and any retrieved episodic memory.
                    This ties together the recurrent dynamics with the memory retrieval system, enabling a rich
                    interplay between short-term adaptation and long-term memory.
                    All of this feeds into future training steps, enhancing the model's ability to learn temporal dependencies,
                    and continuously learning from new experiences during test time as well as training.
                    The model can learn at test time, then use that learning to improve future performance during training.
                    This frees up the memory and history to learn new information the next test time cycle, as what previously
                    took up that space is now consolidated into the weights. This should help prevent catastrophic forgetting,
                    allowing the model to lean nuance over time without losing prior knowledge.
                    Continuous Thought Machines by Darlow, et al. (2025) discusses similar mechanisms, but not integration 
                    with episodic memory as done here, or will be done once I get it working well.
                    """
                    cat_keys = torch.cat(keys_list, dim=1) # (B, total_keys, kv_dim)
                    cat_values = torch.cat(values_list, dim=1) # (B, total_keys, kv_dim)
                    Q = self.query_proj(y).unsqueeze(1) # (B, 1, kv_dim)
                    attn_out, _ = self.attn(Q.permute(1, 0, 2), cat_keys.permute(1, 0, 2), cat_values.permute(1, 0, 2)) # (1, B, kv_dim)
                    attn_out = attn_out.permute(1, 0, 2).squeeze(1) # (B, kv_dim) 
                    attn_add = self.out_attn_proj(attn_out) # (B, N) add attention output
                    x = x + attn_add # (B, N) add attention output
                    x = self.ln(x) # Normalize after attention addition
            out = torch.sigmoid(self.output_proj(y)).unsqueeze(1).clamp(1e-6, 1-1e-6) # (B, 1, output_dim) generate output
            outputs.append(out) # (B, 1, output_dim) append output to outputs

            keys_list = [] # Reset keys and values for next step
            values_list = []
        outputs = torch.cat(outputs, dim=1).clamp(1e-6, 1-1e-6) # (B, seq_len, output_dim) clamp outputs to avoid extremes
        self.telemetry.time_end("forward") # End timing for forward pass
        return outputs # (torch.Tensor): Output sequence of shape (batch_size, seq_len, output_dim). Ta da!

def generate_parity_data(batch_size, seq_len, seed=None):
    """
    Generate a batch of parity data sequences.
    Args:
        batch_size (int): Number of sequences to generate.
        seq_len (int): Length of each sequence.
        seed (int, optional): Random seed for reproducibility.
    Returns:
        tuple: (bits, parities) where bits is the input sequence and parities is the target parity sequence.

    Used for testing ESA with evolutionary strategies in a simple yet challenging task, the parity problem.    
    """
    if seed is not None:
        torch.manual_seed(seed)
    bits = torch.randint(0, 2, (batch_size, seq_len, 1), device=device).float()
    cum = torch.cumsum(bits, dim=1)
    parities = (cum % 2).float()
    return bits, parities

def get_flat_params(model):
    """
    Get flattened parameters from the model.
    Args:
        model (nn.Module): The model to extract parameters from.
    Returns:
        torch.Tensor: Flattened parameters.
    """
    return torch.cat([p.view(-1) for p in model.parameters() if p.requires_grad])

def set_flat_params(model, flat_params):
    """
    Set flattened parameters to the model.
    Args:
        model (nn.Module): The model to set parameters to.
        flat_params (torch.Tensor): Flattened parameters.
    """
    offset = 0
    for p in model.parameters():
        if not p.requires_grad: continue
        numel = p.numel()
        p.data.copy_(flat_params[offset:offset + numel].view(p.shape))
        offset += numel

def train_es(model,
             generations=500,
             population_size=64,
             noise_scale=0.05,
             damp_factor=0.95, 
             learning_rate=0.03,
             batch_size=8,
             seq_len=16, seed=None,
             target_loss=0.005,
             ticks_per_step=8):
    """
    Train the ESA model using Evolutionary Strategies (ES).
    Args:
        model (ESA): The ESA model to train.
        generations (int): Number of generations to train.
        population_size (int): Number of perturbations per generation.
        noise_scale (float): Initial noise scale for parameter perturbations.
        damp_factor (float): Damping factor for noise adjustment.
        learning_rate (float): Learning rate for parameter updates.
        batch_size (int): Batch size for training data.
        seq_len (int): Sequence length for training data.
        seed (int, optional): Random seed for reproducibility.
        target_loss (float): Target loss to potentially early stop training.
        ticks_per_step (int): Number of ticks per input step.
    Returns:
        None
    Inspired by "Evolution Strategies at Scale" by Xin Qiu, et al. (2025)
    I haven't yet implemented their layer-by-layer updates yet, this is still global parameter updates.
    I will include that for scalability to larger models in future work. For now, I wanted to validate
    the ES approach on ESA with the simpler global update method first. I'm also not using it strictly
    for post training, but throughout initial training as well. Further, they train FFNs with ES, I train
    this recurrent ESA model with ES.
    I also added my own improvements around boolean direction tracking and noise adjustment, which
    help stabilize training and improve convergence speed. I learned 1000 ways not to converge before
    arriving at this method! Well, I learned a few dozen ways to either not converge or to converge slowly.
    This is the fastest and most reliable method I found after extensive experimentation.
    Note that a lighterweight version did faairly well; I track two bools per param, if the previous change was positive
    and if the previous change was an improvement (was kept in the generational estimate). If both are true, we keep the direction,
    else if they differ we damp the noise for that param and bias the noise direction to change.
    This is a simpler approach that still captures much of the benefit and is more memory efficient.
    I just converge slightly faster using the method below.
    """
    if seed is not None:
        torch.manual_seed(seed)
    
    # NOTE [LOCKED LOGIC]: ES loop with boolean direction tracking and guarded noise.
    # Do not change core update rules (direction/damp/global multiplier/clamp) without
    # head-to-head telemetry validation.
    base_params = get_flat_params(model).clone()
    previous_direction = torch.zeros_like(base_params, dtype=torch.bool)  # True for positive
    noise_scale_tensor = torch.full_like(base_params, noise_scale)
    
    # Parameter grouping for telemetry
    param_indices = {'main': [], 'attn': []}
    param_names = {'main': [], 'attn': []}
    offset = 0
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        numel = p.numel()
        indices = list(range(offset, offset + numel))
        if name.startswith('attn.') or name in ['key_proj.weight', 'key_proj.bias', 'value_proj.weight', 'value_proj.bias', 'query_proj.weight', 'query_proj.bias', 'out_attn_proj.weight', 'out_attn_proj.bias']:
            param_indices['attn'].extend(indices)
            param_names['attn'].append(name)
        else:
            param_indices['main'].extend(indices)
            param_names['main'].append(name)
        offset += numel
    
    # Convert index lists to tensors for efficient masking
    for net in param_indices:
        param_indices[net] = torch.tensor(param_indices[net], device=device, dtype=torch.long)

    kept_threshold = 1e-3  # Min abs(grad_est) to consider kept
    
    for gen in range(generations):
        """ Early stopping if target loss achieved """
        seed_offset = gen * population_size # To ensure different seeds each generation
        seeds = [int(torch.rand(1).item() * (2**32 -1)) + seed_offset for _ in range(population_size)]
                
        rewards = []  # Rewards for each perturbation
        perturbations = []  # Perturbations applied to base parameters
        
        """ Evaluate population with perturbed parameters """
        for i in range(population_size):
            torch.manual_seed(seeds[i]) # Seed for reproducibility
            noise = torch.randn_like(base_params).to(device) # Standard normal noise
            # Each perturbation has its own noise magnitude per parameter
            noise_applied = noise_scale_tensor * noise # Scale noise by current noise scale tensor
            perturbations.append(noise) # Store raw noise for gradient estimate
            pert_params = base_params + noise_applied # Perturbed parameters
            set_flat_params(model, pert_params) # Set model to perturbed params
            with torch.no_grad():
                inputs, targets = generate_parity_data(batch_size, seq_len, seed=seeds[i]) # Generate data
                outputs = model(inputs, seed=seeds[i], ticks_per_step=ticks_per_step) # Forward pass
                r = -F.binary_cross_entropy(outputs, targets).item()  # Negative loss as reward
            rewards.append(r) # Store reward
        
        r_tensor = torch.tensor(rewards, device=device) # (population_size, ) rewards tensor
        r_mean = r_tensor.mean() # Mean reward
        r_std = r_tensor.std() + 1e-8 # Std reward with epsilon to prevent div by zero
        norm_rewards = (r_tensor - r_mean) / r_std # Normalized rewards
        
        grad_est = torch.zeros_like(base_params) # Gradient estimate initialization
        for i in range(population_size): # Compute gradient estimate
            grad_est += norm_rewards[i] * perturbations[i] # Weighted sum of perturbations
        grad_est /= population_size # Average over population
        
        # --- Boolean tracking logic for direction and noise adjustment ---
        current_direction = grad_est > 0 # True for positive direction
        was_kept = torch.abs(grad_est) >= kept_threshold # True if change was significant enough to be kept
        changed = (current_direction != previous_direction) & was_kept # True if direction changed and was kept
        kept_frac_scalar = was_kept.float().mean().item() # Fraction of params kept (tends to sit around 99%)
        damp_frac_scalar = changed.float().mean().item() # Fraction of params that changed direction (tends to sit at 50%)
        
        # Update parameters directly using the raw gradient estimate
        # This preserves the reactive nature of the original method (the two boolean method described in the notes)
        base_params += learning_rate * grad_est # Update base parameters directly with gradient estimate (introduces noise implicitly)
        
        # Adjust noise scale - reduce for parameters that changed direction
        noise_scale_tensor = torch.where(changed,
                                         noise_scale_tensor * damp_factor,
                                         noise_scale_tensor)

        # Global modulation to prevent collapse/explosion. Encourage exploration when
        # many params are flipping, and contract when things are steady.
        # WARNING: MAGIC NUMBERS AHEAD! These were validated through ablation studies. Feel free to test alternatives.
        # I'll fix the magic number issue in future work, but for now this works well.
        global_multiplier = 1.0 # Start neutral, magic number but validated through ablation, feel free to test
        if damp_frac_scalar > 0.4: # More than 40% changed direction, increase noise to encourage exploration (in practice tends to sit around 50%, so this is a mild boost)
            global_multiplier += 0.11 * min(1.0, (damp_frac_scalar - 0.4) / 0.6) # Max boost of 0.11 at 100% changed, again a magic number but validated, test freely
        elif kept_frac_scalar > 0.95 and damp_frac_scalar < 0.2: # Very stable, reduce noise to refine, play with magic numbers here too if desired
            global_multiplier -= 0.11 * min(1.0, (0.2 - damp_frac_scalar) / 0.2) # Max reduction of 0.11 at 0% changed and high kept fraction

        noise_scale_tensor.mul_(global_multiplier) # Apply global multiplier to noise scales

        # Set min threshold for noise scale relative to loss (min noise_scale = loss / 125)
        min_noise_scale = (-r_mean / 125)  # Dynamic min noise scale based on current loss, encourages finer search as loss decreases. Magic number 125 validated through ablation, feel free to test.
        noise_scale_tensor.clamp_(min=max(min_noise_scale, 0.0025), max=0.05) # Clamp noise scale to reasonable bounds. Keeps noise from vanishing or exploding. Feel free to adjust as needed.
        
        # Update direction tracking for next generation
        previous_direction = torch.where(was_kept, current_direction, previous_direction)
        
        # Evaluate average reward with updated base parameters
        set_flat_params(model, base_params)
        avg_reward = r_tensor.mean().item()
        
        # Record telemetry (scalars are aggregated during the generation)
        model.telemetry.record_scalar("gen_loss", -avg_reward)
        model.telemetry.record_scalar("avg_noise_scale", noise_scale_tensor.mean().item())
        model.telemetry.record_scalar("noise_global_multiplier", global_multiplier)
        retrieval_hit_rate = model.telemetry.get_rate("retrieval_hits", "retrieval_attempts")
        model.telemetry.record_scalar("retrieval_hit_rate", retrieval_hit_rate)
        model.telemetry.record_scalar("surprise", abs(-avg_reward - (model.telemetry.get_recent_mean("gen_loss") or -avg_reward)))

        # Logging every 50 generations and final 10 gens. Not strictly necessary, but useful for monitoring.
        if ((gen + 1) % 50 == 0 or gen > generations - 10 or gen == 0):
            log_msg = f"Gen {gen}: Loss {-avg_reward:.4f}, Kept frac {kept_frac_scalar:.2f}, Damp frac {damp_frac_scalar:.2f}, Avg noise {noise_scale_tensor.mean():.4f}, Noise mult {global_multiplier:.3f}"
            print(log_msg)

        # Build a telemetry row for this generation and flush to disk every 10 generations.
        # Include a few extra useful fields.
        """
        Note that the telemetry system already aggregates many fields automatically.
        Telemetry reporting is important for tracking training progress and diagnosing issues.
        It provides insights into how different parameters and components are evolving over time.
        However, it isn't strictly necessary for the core ES algorithm to function.
        I'll make a flag to disable telemetry in future work for minimal setups.
        It will take less time than I spent writing this explanation! :)
        This wasn't really inspired by more than my own experience in comms in the US Army Signal Corps.
        I intend to leverage the telemetry system in HSAM, for the self-monitoring and adaptation mechanisms.
        Essentially, the model will be able to track its own performance and adjust its memory strategies accordingly.
        That's a form of basic self-awareness, which could be quite powerful. Signal-driven adaptation in real-time.
        Give me another week or two and I'll have that working, I think. That or the DnD AI project I'm also working on. :)
        I do this stuff for fun, after all. No one pays me to do this (yet).
        """
        extra = {
            "generation": gen,
            "avg_reward": avg_reward,
            "kept_frac": kept_frac_scalar,
            "damp_frac": damp_frac_scalar,
            "avg_noise": noise_scale_tensor.mean().item(),
            "population_size": len(rewards),
            "noise_multiplier": global_multiplier,
        }
        # Add noise quantiles
        noise_p10, noise_p50, noise_p90 = torch.quantile(noise_scale_tensor, torch.tensor([0.1, 0.5, 0.9], device=device)).tolist()
        extra.update({
            "noise_p10": noise_p10,
            "noise_p50": noise_p50,
            "noise_p90": noise_p90,
        })

        row = model.telemetry.to_row(extra=extra, reset=True)
        # Flush every 10 generations to reduce I/O
        if (gen + 1) % 10 == 0:
            model.telemetry.flush_csv("telemetry.csv")

        if -avg_reward <= target_loss:
            print(f"Target loss {target_loss} reached at generation {gen} with loss of {-avg_reward:.4f}. Stopping training.")
            break
    
    # Final flush
    model.telemetry.flush_csv("telemetry.csv")
    final_loss = -avg_reward
    return final_loss

def evaluate(model, batch_size=32, seq_len=16, seed=None):
    """
    Evaluate the ESA model on parity data.
    Args:
        model (ESA): The ESA model to evaluate.
        batch_size (int): Batch size for evaluation data.
        seq_len (int): Sequence length for evaluation data.
        seed (int, optional): Random seed for reproducibility.
    Returns:
        tuple: (loss, accuracy, per_position_accuracy)
    Straightforward evaluation function to assess model performance.
    """
    with torch.no_grad():
        if seed is not None:
            torch.manual_seed(seed) # Seed for reproducibility  
        inputs, targets = generate_parity_data(batch_size, seq_len, seed=seed) # Generate data
        outputs = model(inputs, seed=seed) # Forward pass
        loss = F.binary_cross_entropy(outputs, targets).item() # Compute loss
        acc = (outputs.round() == targets).float().mean().item() # Overall accuracy
        pos_acc = (outputs.round() == targets).float().mean(dim=0).squeeze().cpu().numpy()  # Per position accuracy
        print(f"Eval Loss: {loss:.4f}, Acc: {acc:.4f}, Per-position Acc:", pos_acc) # Print results
    return loss, acc, pos_acc

# Example usage
if __name__ == "__main__":
    start_time = time.time()

    seed = 1

    model = ESA(n_neurons=64, seed=seed).to(device)

    model_build_time = time.time() - start_time
    print(f"Model built in {int(model_build_time / 3600)}h {int(model_build_time / 60 % 60)}m {model_build_time % 60:.2f}s)")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Training model with {} total parameters.".format(total_params))
    # display the sources of params
    for name, param in model.named_parameters():
        if param.requires_grad:
            print("Parameter '{}' has {} elements.".format(name, param.numel()))

    train_es(model,
             generations=2500,
             population_size=64,
             noise_scale=0.05,
             damp_factor=0.95,
             learning_rate=0.03,
             batch_size=8,
             seq_len=4,
             seed=seed,
             target_loss=0.0050 # I'm picking a very low target loss to show off, but feel free to adjust as needed. Realistic target losses for parity are around 0.01 to 0.02.
             )

    model_train_time = time.time() - start_time - model_build_time
    print(f"Model trained in {int(model_train_time / 3600)}h {int(model_train_time / 60 % 60)}m {model_train_time % 60:.2f}s)")

    print("Evaluating with seq_len=4, batch_size=1024:")
    evaluate(model, batch_size=1024, seq_len=4, seed=seed)

    end_time = time.time()
    total_time = end_time - start_time
    print(f"Total time: {int(total_time / 3600)}h {int(total_time / 60 % 60)}m {total_time % 60:.2f}s")