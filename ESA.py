# ESA.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from Telemetry import TELEMETRY

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ESA(nn.Module):
    def __init__(self,
                 n_neurons=32,
                 input_dim=1,
                 output_dim=1,
                 kv_dim=16,
                 num_heads=4,
                 history_len=5,
                 history_clear_mode="per_sequence",  # never, per_sequence, per_batch, per_generation, every_n
                 kv_clear_mode="per_sequence",       # never, per_sequence, per_batch, per_generation, every_n
                 seed=None
                 ):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.adj = (torch.rand(n_neurons, n_neurons) > 0.5).float().to(device)
        self.G = nn.Parameter(torch.rand(n_neurons, n_neurons).to(device) * self.adj)
        self.u = 0.1
        self.input_embed = nn.Linear(input_dim, n_neurons).to(device)
        self.output_proj = nn.Linear(n_neurons, output_dim).to(device)
        self.history_len = history_len
        self.history_clear_mode = history_clear_mode
        self.kv_clear_mode = kv_clear_mode
        self.kv_dim = kv_dim
        self.key_proj = nn.Linear(n_neurons, kv_dim).to(device)
        self.value_proj = nn.Linear(n_neurons, kv_dim).to(device)
        self.query_proj = nn.Linear(n_neurons, kv_dim).to(device)
        self.attn = nn.MultiheadAttention(kv_dim, num_heads).to(device)
        self.out_attn_proj = nn.Linear(kv_dim, n_neurons).to(device)
        self.ln = nn.LayerNorm(n_neurons).to(device)
        self.telemetry = TELEMETRY

    def forward(self, input_seq, seed=None, ticks_per_step=8, clear_history=False, clear_kv=False):
        """
        Forward pass with optional history and KV cache clearing.
        
        Args:
            input_seq: Input tensor (batch, seq_len, input_dim)
            seed: Random seed for reproducibility
            ticks_per_step: Number of recurrent ticks per sequence step
            clear_history: Force clear history deque (overrides history_clear_mode)
            clear_kv: Force clear KV cache (overrides kv_clear_mode)
        """
        self.telemetry.time_start("forward")
        if seed is not None:
            torch.manual_seed(seed)
        
        batch_size, seq_len, _ = input_seq.shape
        outputs = []
        
        # Match dtype to model parameters for FP16 compatibility
        model_dtype = self.G.dtype
        sigma = torch.randn(batch_size, self.G.size(0), self.G.size(1), device=device, dtype=model_dtype) * 0.01 + 0.1
        x = torch.zeros(batch_size, self.G.size(0), device=device, dtype=model_dtype)
        
        # Clear history if requested or if None
        if clear_history or self._history is None:
            self._history = deque(maxlen=self.history_len)
        
        # For per_timestep KV clearing, use local variables (original behavior)
        # For other modes, use instance variables
        use_local_kv = (self.kv_clear_mode == "per_timestep")
        
        if use_local_kv:
            keys_list = []
            values_list = []
        else:
            # Use instance variables for persistence
            if clear_kv or self._keys_list is None:
                self._keys_list = []
                self._values_list = []
            keys_list = self._keys_list
            values_list = self._values_list
        
        for t in range(seq_len):
            inp = input_seq[:, t, :]
            embed = self.input_embed(inp)
            x = x + embed
            x = self.ln(x)
            
            for tick in range(ticks_per_step):
                messages = torch.bmm(sigma * self.G.unsqueeze(0), x.unsqueeze(2)).squeeze(2)
                y = F.relu(messages)
                
                # Hebbian update
                self._history.append(x.clone())
                if len(self._history) > 0:
                    hist_stack = torch.stack(list(self._history), dim=1)
                    x_hist_mean = hist_stack.mean(dim=1)
                    hebb = torch.bmm(x_hist_mean.unsqueeze(2), y.unsqueeze(1))
                    sigma = (1 - self.u) * sigma + self.u * hebb
                    sigma = torch.clamp(sigma, -10, 10)
                
                # Attention
                K = self.key_proj(x).unsqueeze(1)
                V = self.value_proj(x).unsqueeze(1)
                keys_list.append(K)
                values_list.append(V)
                
                if len(keys_list) > 0:
                    cat_keys = torch.cat(keys_list, dim=1)
                    cat_values = torch.cat(values_list, dim=1)
                    Q = self.query_proj(y).unsqueeze(1)
                    attn_out, _ = self.attn(Q.permute(1, 0, 2), 
                                           cat_keys.permute(1, 0, 2), 
                                           cat_values.permute(1, 0, 2))
                    attn_out = attn_out.permute(1, 0, 2).squeeze(1)
                    attn_add = self.out_attn_proj(attn_out)
                    x = x + attn_add
                    x = self.ln(x)
            
            # Output for this timestep
            out = torch.sigmoid(self.output_proj(y)).unsqueeze(1).clamp(1e-6, 1-1e-6)
            outputs.append(out)
            
            # ✅ CRITICAL: Clear KV per timestep if using per_timestep mode
            if use_local_kv:
                keys_list = []
                values_list = []
        
        # Update instance variables if not using local
        if not use_local_kv:
            self._keys_list = keys_list
            self._values_list = values_list
        
        # Clear history at end if requested
        if clear_history:
            self._history = deque(maxlen=self.history_len)
        
        outputs = torch.cat(outputs, dim=1).clamp(1e-6, 1-1e-6)
        self.telemetry.time_end("forward")
        return outputs

    def get_flat_params(self):
        return torch.cat([p.view(-1) for p in self.parameters() if p.requires_grad])

    def set_flat_params(self, flat_params, debug_fp16=False):
        if debug_fp16:
            print(f"[FP16 DEBUG] set_flat_params called with flat_params dtype: {flat_params.dtype}, shape: {flat_params.shape}")
        
        offset = 0
        param_count = 0
        for i, p in enumerate(self.parameters()):
            if not p.requires_grad: continue
            
            param_count += 1
            
            if debug_fp16 and param_count == 1:
                print(f"[FP16 DEBUG] First param: dtype={p.dtype}, requires_grad={p.requires_grad}, shape={p.shape}")
            
            numel = p.numel()
            
            if debug_fp16 and param_count == 1:
                print(f"[FP16 DEBUG] About to slice flat_params[{offset}:{offset + numel}]")
            
            try:
                param_slice = flat_params[offset:offset + numel].view(p.shape)
            except Exception as e:
                print(f"[FP16 ERROR] Failed to slice/view at param {param_count} (iterator index {i})")
                print(f"  offset={offset}, numel={numel}, p.shape={p.shape}")
                print(f"  flat_params.shape={flat_params.shape}, flat_params.dtype={flat_params.dtype}")
                print(f"  Error: {e}")
                raise
            
            if debug_fp16 and param_count == 1:
                print(f"[FP16 DEBUG] param_slice created: dtype={param_slice.dtype}, shape={param_slice.shape}")
            
            # Debug dtype mismatch - check BEFORE the copy for ALL parameters
            if debug_fp16 and p.data.dtype != param_slice.dtype:
                print(f"[FP16 ERROR] Dtype mismatch at param {param_count} (iterator index {i}):")
                print(f"  Target dtype: {p.data.dtype}, Source dtype: {param_slice.dtype}")
                print(f"  flat_params dtype: {flat_params.dtype}")
                print(f"  param shape: {p.shape}, param_slice shape: {param_slice.shape}")
                # Print parameter name
                for name, param in self.named_parameters():
                    if param is p:
                        print(f"  Parameter name: {name}")
                        break
                raise RuntimeError(f"Dtype mismatch in set_flat_params at param {param_count}: target={p.data.dtype}, source={param_slice.dtype}")
            
            try:
                p.data.copy_(param_slice)
            except RuntimeError as e:
                print(f"[FP16 ERROR] Failed to copy at param {param_count} (iterator index {i})")
                print(f"  Error: {e}")
                print(f"  p.data.dtype: {p.data.dtype}, param_slice.dtype: {param_slice.dtype}")
                for name, param in self.named_parameters():
                    if param is p:
                        print(f"  Parameter name: {name}")
                        break
                raise
            
            if debug_fp16 and param_count == 1:
                print(f"[FP16 DEBUG] Successfully copied first param")
            
            offset += numel
        
        if debug_fp16:
            print(f"[FP16 DEBUG] Successfully set all {param_count} parameters")