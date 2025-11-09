# testbed_gui_v3.py - Enhanced ESA Testbed with Dual Panels and Context Help
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import pandas as pd
import threading
import os
import json
import glob
from datetime import datetime
from testbed import Testbed
from gui_panels import (
    build_experiment_management,
    build_history_management,
    build_model_config,
    build_training_config,
    build_adaptive_config
)

# Neon color palette
NEON_COLORS = {
    'Neon Pink': '#FF10F0',
    'Neon Blue': '#00D4FF',
    'Neon Green': '#39FF14',
    'Neon Yellow': '#FFFF00',
    'Neon Orange': '#FF6600',
    'Neon Red': '#FF073A',
    'Neon Purple': '#BC13FE',
    'Neon Cyan': '#00FFFF'
}

# Context help text
HELP_TEXT = {
    # Model Architecture
    "n_neurons": "Number of recurrent neurons in the ESA network.\nMore neurons = more capacity but slower training.\nTypical: 32-128",
    "input_dim": "Dimensionality of input features.\n• parity: 1 (single bit)\n• binary_arithmetic: 2 (A, B signed channels)\n• binary_decoding: 1 (single bit)",
    "output_dim": "Dimensionality of output features.\n• parity: 1 (single bit)\n• binary_arithmetic: seq_len+1 (signed result bits)\n• binary_decoding: 2^seq_len (classes)",
    "kv_dim": "Key/Value dimension for attention mechanism.\nTypically 1/4 to 1/2 of n_neurons.\nAffects attention memory capacity.",
    "num_heads": "Number of parallel attention heads.\nMore heads = more diverse attention patterns.\nMust divide kv_dim evenly. Typical: 4-8",
    "history_len": "Length of Hebbian plasticity history.\nLonger = more stable but slower adaptation.\nTypical: 3-10",
    "history_clear_mode": "When to clear Hebbian history:\n• never: Accumulate forever\n• per_sequence: Clear after each forward pass (default)\n• per_batch: Clear every batch_size samples\n• per_generation: Clear once per generation\n• every_n: Clear every N generations",
    "kv_clear_mode": "When to clear attention KV cache:\n• never: Accumulate forever\n• per_timestep: Clear after each input (original behavior)\n• per_sequence: Clear after each forward pass\n• per_batch: Clear every batch_size samples\n• per_generation: Clear once per generation\n• every_n: Clear every N generations",
    "seed": "Random seed for reproducibility.\nUse same seed to reproduce results.\nChange to explore different initializations.",
    
    # Experiment Management
    "new_experiment": "Create a new experiment with timestamp.\nClears notes and starts fresh.",
    "load_experiment": "Load existing experiment or create new.\nRestores notes and allows adding tests.",
    
    # Training Parameters
    "task": "parity: Cumulative XOR of binary sequence\nbinary_decoding: Convert binary to decimal\nbinary_arithmetic: Signed addition (two's complement)",
    "generations": "Number of ES training iterations.\nMore = better convergence but longer training.\nTypical: 1000-10000",
    "population": "ES population size per generation.\nLarger = more accurate gradients but slower.\nTypical: 32-128",
    "batch_size": "Number of sequences per evaluation.\nLarger = smoother gradients.\nTypical: 4-32",
    "seq_len": "Initial sequence length for training.\nStarts here, may increase with adaptive training.\nTypical: 4-16",
    "ticks_per_step": "Recurrent processing ticks per input.\nMore ticks = deeper computation per step.\nTypical: 2-16",
    "noise_scale": "Initial parameter perturbation magnitude.\nLarger = more exploration, less stability.\nTypical: 0.01-0.1",
    "damp_factor": "Noise reduction on direction reversal.\nHigher = more conservative adaptation.\nTypical: 0.9-0.99",
    "learning_rate": "ES parameter update step size.\nLarger = faster learning, less stability.\nTypical: 0.01-0.1",
    "gradient_method": "ES gradient recombination method:\nstandard: Classical ES (all population)\ntop_k: Only use top-performing models\nper_param_credit: Track per-parameter success\nnoise_pattern: Consensus patterns in tiers\nNOVEL: per_param_credit & noise_pattern!",
    "top_k_frac": "Fraction of population to use (top_k only).\n0.5 = top 50%, 0.25 = top 25%\nLower = more selective, faster convergence.\nTypical: 0.3-0.7",
    "target_loss": "Adaptive loss threshold for tick/seq changes.\nTriggers tick reduction or seq_len increase.\nUse higher value for faster transitions.\nTypical: 0.01",
    "final_loss": "Final loss threshold for stopping training.\nAfter reaching target config, trains to this.\nUse lower value for higher final quality.\nTypical: 0.005",
    
    # Adaptive Training
    "adaptive_mode": "reduce_ticks: Reduce processing time at target\nincrease_seq_len: Increase difficulty at target\nstop_training: End when target reached\nnone: No adaptive behavior",
    "min_ticks": "Minimum ticks_per_step allowed.\nPrevents over-reduction.\nTypical: 1-4",
    "max_seq_len": "Maximum sequence length allowed.\nPrevents unbounded growth.\nTypical: 16-64",
    "seq_step": "Sequence length increment per step.\nLarger = bigger difficulty jumps.\nTypical: 2-8",
    "checkpoint_freq": "Save model every N generations.\nLower = more checkpoints but slower I/O.\nTypical: 10-100",
    "use_fp16": "Use FP16 (half) precision for training.\nMatches training/inference precision to reduce\nthe training-inference mismatch.\nFaster on modern GPUs with minimal quality loss.\nBased on: 'Defeating the Training-Inference\nMismatch via FP16' (arXiv 2510.26788)",
    
    # Evaluation
    "eval_batch_size": "Batch size for final evaluation.\nLarger = more reliable accuracy estimate.\nTypical: 64-1024",
    "eval_seq_len": "Sequence length for evaluation.\nTest generalization to different lengths.\nCan differ from training seq_len.",
    
    # Telemetry
    "gen_loss": "Training loss (negative reward).\nLower is better. Tracks convergence.",
    "avg_reward": "Average reward (negative loss).\nHigher is better. Mirrors gen_loss.",
    "surprise": "Absolute difference from expected loss.\nHigh = unexpected performance change.",
    "ticks_per_step": "Current recurrent ticks per input.\nDecreases with adaptive training.",
    "seq_len": "Current training sequence length.\nIncreases with adaptive training.",
    "avg_noise_scale": "Mean parameter perturbation magnitude.\nAdapts during training for optimal exploration.",
    "noise_global_multiplier": "Global noise scaling factor.\n>1: Increasing exploration\n<1: Decreasing exploration",
    "kept_frac": "Fraction of parameter updates kept.\nHigh = consistent gradient direction.\nLow = noisy/oscillating gradients.",
    "damp_frac": "Fraction of parameters with damped noise.\nHigh = many direction reversals.\nLow = stable gradient direction.",
    "forward_sec": "Forward pass computation time.\nTracks performance efficiency.",
    "retrieval_hit_rate": "Memory retrieval success rate.\n(Future feature for HSAM integration)",
    "reward_std": "Standard deviation of population rewards.\nHigh = diverse exploration.\nLow = convergence.",
    "grad_norm": "L2 norm of ES gradient estimate.\nTracks update magnitude.",
    "operation_is_add": "Binary: 1=addition, 0=subtraction.\nOnly for binary_arithmetic task.",
}

class NeonStyle:
    """Dark theme with neon accents"""
    BG = '#0a0a0a'
    FG = '#00D4FF'
    ACCENT = '#FF10F0'
    PANEL_BG = '#1a1a1a'
    BORDER = '#00D4FF'
    TEXT = '#e0e0e0'
    HELP_BG = '#2a2a2a'
    HELP_FG = '#39FF14'
    FIELD_BG = '#2a2a2a'

class HelpPopup:
    """Context-sensitive help popup"""
    def __init__(self, parent, text, x, y):
        self.popup = tk.Toplevel(parent)
        self.popup.wm_overrideredirect(True)
        self.popup.wm_geometry(f"+{x}+{y}")
        
        frame = tk.Frame(self.popup, bg=NeonStyle.HELP_BG, 
                        highlightbackground=NeonStyle.HELP_FG, 
                        highlightthickness=2)
        frame.pack()
        
        label = tk.Label(frame, text=text, bg=NeonStyle.HELP_BG, 
                        fg=NeonStyle.HELP_FG, font=('Consolas', 9),
                        justify=tk.LEFT, padx=10, pady=5)
        label.pack()
        
    def destroy(self):
        self.popup.destroy()

class TestbedGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("⚡ ESA Testbed v3 - Neural Evolution Workstation ⚡")
        self.root.configure(bg=NeonStyle.BG)
        self.testbed = None
        self.current_telemetry_path = None  # Track current data source
        self.current_experiment = None  # Track current experiment
        self.experiment_notes = {"hypothesis": "", "setup": "", "results": ""}
        self.running = False
        self.stop_requested = False  # Flag for graceful stop
        self.update_job = None
        self.help_popup = None
        
        # Configure style
        self.setup_styles()
        
        # Main container with 3 columns: Controls | Graph 1 | Graph 2
        main_container = tk.Frame(self.root, bg=NeonStyle.BG)
        main_container.pack(fill=tk.BOTH, expand=True)
        
        # Left column: Collapsible controls (dynamically sized)
        self.controls_frame = tk.Frame(main_container, bg=NeonStyle.BG, width=400)
        self.controls_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        self.controls_frame.pack_propagate(False)  # Maintain explicit width
        
        # Collapse/Expand button for controls
        self.controls_visible = True
        self.toggle_controls_btn = tk.Button(self.controls_frame, text="◀", 
            command=self.toggle_controls, bg=NeonStyle.BORDER, fg=NeonStyle.BG,
            font=('Consolas', 10, 'bold'), width=2, cursor='hand2')
        self.toggle_controls_btn.pack(anchor=tk.NE, padx=5, pady=5)
        
        self.controls_content = tk.Frame(self.controls_frame, bg=NeonStyle.BG)
        self.controls_content.pack(fill=tk.BOTH, expand=True)
        
        # Right side: Two graphs vertically stacked
        graphs_container = tk.Frame(main_container, bg=NeonStyle.BG)
        graphs_container.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Top right: Graph 1
        graph1_container = tk.Frame(graphs_container, bg=NeonStyle.BG)
        graph1_container.pack(fill=tk.BOTH, expand=True, pady=(0, 5))
        
        # Bottom right: Graph 2
        graph2_container = tk.Frame(graphs_container, bg=NeonStyle.BG)
        graph2_container.pack(fill=tk.BOTH, expand=True, pady=(5, 0))
        
        # Build UI
        self.build_controls(self.controls_content)
        self.build_graph_panel(graph1_container, panel_id=1)
        self.build_graph_panel(graph2_container, panel_id=2)
        
        # Set initial auto-configuration based on default task
        self.on_task_changed()
        
    def setup_styles(self):
        """Configure ttk styles for dark/neon theme"""
        style = ttk.Style()
        style.theme_use('clam')
        
        style.configure('Neon.TLabelframe', background=NeonStyle.PANEL_BG, 
                       foreground=NeonStyle.FG, bordercolor=NeonStyle.BORDER, 
                       borderwidth=2, relief='solid')
        style.configure('Neon.TLabelframe.Label', background=NeonStyle.PANEL_BG, 
                       foreground=NeonStyle.ACCENT, font=('Consolas', 9, 'bold'))
        style.configure('Neon.TLabel', background=NeonStyle.PANEL_BG, 
                       foreground=NeonStyle.TEXT, font=('Consolas', 8))
        style.configure('Neon.TEntry', fieldbackground=NeonStyle.FIELD_BG, 
                       foreground=NeonStyle.TEXT, bordercolor=NeonStyle.BORDER)
        style.configure('Neon.TCombobox', fieldbackground=NeonStyle.FIELD_BG, 
                       foreground=NeonStyle.TEXT, bordercolor=NeonStyle.BORDER)
        style.configure('Neon.TCheckbutton', background=NeonStyle.PANEL_BG, 
                       foreground=NeonStyle.TEXT, font=('Consolas', 8))
        
    def toggle_controls(self):
        """Collapse/expand control panel"""
        if self.controls_visible:
            self.controls_content.pack_forget()
            self.toggle_controls_btn.config(text="▶")
            self.controls_visible = False
        else:
            self.controls_content.pack(fill=tk.BOTH, expand=True)
            self.toggle_controls_btn.config(text="◀")
            self.controls_visible = True
    
    def show_help(self, event, key):
        """Show context help popup"""
        if key in HELP_TEXT:
            x = event.widget.winfo_rootx() + 20
            y = event.widget.winfo_rooty() + 20
            self.help_popup = HelpPopup(self.root, HELP_TEXT[key], x, y)
    
    def hide_help(self, event):
        """Hide context help popup"""
        if self.help_popup:
            self.help_popup.destroy()
            self.help_popup = None
    
    def create_neon_frame(self, parent, text):
        """Create a neon-bordered frame"""
        frame = ttk.LabelFrame(parent, text=text, style='Neon.TLabelframe')
        frame.pack(padx=5, pady=3, fill=tk.X)
        return frame
        
    def create_entry_row(self, parent, label, default, row, help_key, return_widget=False):
        """Create a labeled entry field with help"""
        lbl = ttk.Label(parent, text=label, style='Neon.TLabel')
        lbl.grid(row=row, column=0, sticky=tk.W, padx=5, pady=1)
        lbl.bind('<Enter>', lambda e: self.show_help(e, help_key))
        lbl.bind('<Leave>', self.hide_help)
        
        var = tk.StringVar(value=default)
        entry = ttk.Entry(parent, textvariable=var, style='Neon.TEntry', width=12)
        entry.grid(row=row, column=1, padx=5, pady=1)
        entry.bind('<Enter>', lambda e: self.show_help(e, help_key))
        entry.bind('<Leave>', self.hide_help)
        
        if return_widget:
            return var, entry
        return var
    
    def on_task_changed(self):
        """Auto-configure input/output dimensions based on selected task"""
        task = self.task_var.get()
        
        try:
            seq_len = int(self.seq_len_var.get())
        except:
            seq_len = 4
        
        if task == "parity":
            self.input_dim_var.set("1")
            self.output_dim_var.set("1")
            self.input_dim_entry.config(state='disabled', foreground='gray')
            self.output_dim_entry.config(state='disabled', foreground='gray')
            
        elif task == "binary_arithmetic":
            # Parallel encoding with signed arithmetic: Always 2 input features (A, B only)
            self.input_dim_var.set("2")
            self.output_dim_var.set(str(seq_len + 1))
            self.input_dim_entry.config(state='disabled', foreground=NeonStyle.ACCENT)
            self.output_dim_entry.config(state='disabled', foreground=NeonStyle.ACCENT)
            
        elif task == "binary_decoding":
            self.input_dim_var.set("1")
            self.output_dim_var.set(str(2 ** seq_len))
            self.input_dim_entry.config(state='disabled', foreground='gray')
            self.output_dim_entry.config(state='disabled', foreground=NeonStyle.ACCENT)
        
        else:
            # Unknown task - enable manual entry
            self.input_dim_entry.config(state='normal', foreground=NeonStyle.TEXT)
            self.output_dim_entry.config(state='normal', foreground=NeonStyle.TEXT)
    
    def on_seq_len_changed(self):
        """Update dimensions when seq_len changes for tasks that depend on it"""
        task = self.task_var.get()
        
        if task in ["binary_arithmetic", "binary_decoding"]:
            # Trigger task-based auto-configuration
            self.on_task_changed()
    
    def on_gradient_method_changed(self):
        """Handle gradient method selection - could enable/disable top_k_frac"""
        # Currently just for future extensibility
        # Could add validation or UI updates here
        pass
    
    def build_controls(self, parent):
        """Build all control panels"""
        # Scrollable frame
        canvas = tk.Canvas(parent, bg=NeonStyle.BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg=NeonStyle.BG)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Build sections using gui_panels module
        build_experiment_management(scrollable_frame, self)
        build_history_management(scrollable_frame, self)
        build_model_config(scrollable_frame, self)
        build_training_config(scrollable_frame, self)
        self.build_population_config(scrollable_frame)  # Keep inline (complex state)
        build_adaptive_config(scrollable_frame, self)
        self.build_eval_config(scrollable_frame)  # Keep inline (checkbox logic)
        self.build_control_buttons(scrollable_frame)
    
    def build_experiment_management(self, parent):
        """Experiment Management"""
        frame = self.create_neon_frame(parent, "🔬 Experiment")
        
        # Experiment name with dropdown for existing experiments
        lbl = ttk.Label(frame, text="Experiment:", style='Neon.TLabel')
        lbl.grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
        
        self.experiment_name_var = tk.StringVar(value=f"Experiment_{datetime.now().strftime('%Y%m%d')}")
        experiment_combo = ttk.Combobox(frame, textvariable=self.experiment_name_var, 
            width=23, font=('Consolas', 8))
        experiment_combo.grid(row=0, column=1, padx=5, pady=2, sticky=tk.EW)
        experiment_combo.bind('<<ComboboxSelected>>', lambda e: self.load_experiment())
        self.experiment_combo = experiment_combo
        
        # Populate with existing experiments
        self.refresh_experiments()
        
        # New/Load buttons
        btn_frame1 = tk.Frame(frame, bg=NeonStyle.PANEL_BG)
        btn_frame1.grid(row=0, column=2, pady=2, padx=2)
        
        new_btn = tk.Button(btn_frame1, text="📝", 
            command=self.new_experiment,
            bg='#39FF14', fg=NeonStyle.BG, font=('Consolas', 8, 'bold'),
            width=2, cursor='hand2')
        new_btn.pack(side=tk.LEFT, padx=1)
        new_btn.bind('<Enter>', lambda e: self.show_help(e, 'new_experiment'))
        new_btn.bind('<Leave>', self.hide_help)
        
        load_btn = tk.Button(btn_frame1, text="📂", 
            command=self.load_experiment,
            bg=NeonStyle.FG, fg=NeonStyle.BG, font=('Consolas', 8, 'bold'),
            width=2, cursor='hand2')
        load_btn.pack(side=tk.LEFT, padx=1)
        load_btn.bind('<Enter>', lambda e: self.show_help(e, 'load_experiment'))
        load_btn.bind('<Leave>', self.hide_help)
        
        # Action buttons
        btn_frame2 = tk.Frame(frame, bg=NeonStyle.PANEL_BG)
        btn_frame2.grid(row=1, column=0, columnspan=3, pady=2)
        
        view_btn = tk.Button(btn_frame2, text="📊 View", command=self.open_experiment_viewer,
            bg=NeonStyle.ACCENT, fg=NeonStyle.BG, font=('Consolas', 8, 'bold'),
            cursor='hand2')
        view_btn.pack(side=tk.LEFT, padx=2)
        
        notes_btn = tk.Button(btn_frame2, text="📝 Notes", command=self.open_notes_editor,
            bg=NeonStyle.FG, fg=NeonStyle.BG, font=('Consolas', 8, 'bold'),
            cursor='hand2')
        notes_btn.pack(side=tk.LEFT, padx=2)
        
        report_btn = tk.Button(btn_frame2, text="📄 Report", command=self.generate_report,
            bg='#39FF14', fg=NeonStyle.BG, font=('Consolas', 8, 'bold'),
            cursor='hand2')
        report_btn.pack(side=tk.LEFT, padx=2)
        
        frame.columnconfigure(1, weight=1)
    
    def refresh_experiments(self):
        """Refresh list of existing experiments"""
        experiments = []
        if os.path.exists("experiments"):
            experiments = [os.path.basename(d) for d in sorted(glob.glob("experiments/*"), reverse=True) 
                          if os.path.isdir(d)]
        
        self.experiment_combo['values'] = experiments
    
    def new_experiment(self):
        """Create a new experiment with fresh name"""
        new_name = f"Experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.experiment_name_var.set(new_name)
        self.experiment_notes = {"hypothesis": "", "setup": "", "results": ""}
        self.current_experiment = new_name
        self.update_experiment_status()
        messagebox.showinfo("New Experiment", f"Created new experiment:\n{new_name}\n\nRun tests to add them to this experiment.")
    
    def load_experiment(self):
        """Load an existing experiment"""
        exp_name = self.experiment_name_var.get()
        if not exp_name:
            messagebox.showwarning("No Selection", "Please select or enter an experiment name")
            return
        
        exp_dir = f"experiments/{exp_name}/"
        if not os.path.exists(exp_dir):
            response = messagebox.askyesno("Create Experiment", 
                f"Experiment '{exp_name}' doesn't exist.\n\nCreate it?")
            if response:
                os.makedirs(exp_dir, exist_ok=True)
                self.experiment_notes = {"hypothesis": "", "setup": "", "results": ""}
                self.current_experiment = exp_name
                self.update_experiment_status()
                messagebox.showinfo("Created", f"Created experiment:\n{exp_name}")
            return
        
        # Load notes if they exist
        notes_path = os.path.join(exp_dir, "notes.json")
        if os.path.exists(notes_path):
            try:
                with open(notes_path, 'r') as f:
                    self.experiment_notes = json.load(f)
            except:
                self.experiment_notes = {"hypothesis": "", "setup": "", "results": ""}
        else:
            self.experiment_notes = {"hypothesis": "", "setup": "", "results": ""}
        
        self.current_experiment = exp_name
        
        # Count existing tests
        test_count = len([d for d in glob.glob(os.path.join(exp_dir, "*")) if os.path.isdir(d)])
        
        self.update_experiment_status()
        messagebox.showinfo("Loaded", f"Loaded experiment:\n{exp_name}\n\nExisting tests: {test_count}\n\nRun new tests to add them to this experiment.")
    
    def update_experiment_status(self):
        """Update the experiment status indicator"""
        if self.current_experiment:
            exp_dir = f"experiments/{self.current_experiment}/"
            if os.path.exists(exp_dir):
                test_count = len([d for d in glob.glob(os.path.join(exp_dir, "*")) if os.path.isdir(d)])
                self.exp_status_label.config(text=f"🔬 {self.current_experiment} ({test_count} tests)")
            else:
                self.exp_status_label.config(text=f"🔬 {self.current_experiment} (new)")
        else:
            self.exp_status_label.config(text="")

    
    def build_history_management(self, parent):
        """Test History Management"""
        frame = self.create_neon_frame(parent, "📁 Test History")
        
        # Refresh button
        refresh_btn = tk.Button(frame, text="🔄", command=self.refresh_history,
            bg=NeonStyle.BORDER, fg=NeonStyle.BG, font=('Consolas', 8, 'bold'),
            width=3, cursor='hand2')
        refresh_btn.grid(row=0, column=0, padx=5, pady=2, sticky=tk.W)
        
        # History dropdown
        self.history_var = tk.StringVar()
        self.history_combo = ttk.Combobox(frame, textvariable=self.history_var,
            values=[], state='readonly', width=30, font=('Consolas', 7))
        self.history_combo.grid(row=0, column=1, padx=5, pady=2, sticky=tk.EW)
        self.history_combo.bind('<<ComboboxSelected>>', self.on_history_selected)
        
        # Load and View buttons
        btn_frame = tk.Frame(frame, bg=NeonStyle.PANEL_BG)
        btn_frame.grid(row=1, column=0, columnspan=2, pady=2)
        
        load_btn = tk.Button(btn_frame, text="Load Config", command=self.load_config,
            bg=NeonStyle.FG, fg=NeonStyle.BG, font=('Consolas', 8, 'bold'),
            cursor='hand2')
        load_btn.pack(side=tk.LEFT, padx=2)
        
        view_btn = tk.Button(btn_frame, text="View Data", command=self.view_history,
            bg=NeonStyle.ACCENT, fg=NeonStyle.BG, font=('Consolas', 8, 'bold'),
            cursor='hand2')
        view_btn.pack(side=tk.LEFT, padx=2)
        
        frame.columnconfigure(1, weight=1)
        self.refresh_history()
    
    def refresh_history(self):
        """Scan results directory for test runs"""
        results_dirs = sorted(glob.glob("results/*/"), reverse=True)
        test_names = [os.path.basename(os.path.dirname(d)) for d in results_dirs]
        self.history_combo['values'] = test_names
        if test_names:
            self.history_var.set(test_names[0])
    
    def on_history_selected(self, event=None):
        """When user selects a test from history"""
        pass  # Placeholder for future enhancements
    
    def load_config(self):
        """Load configuration from selected test"""
        selected = self.history_var.get()
        if not selected:
            messagebox.showwarning("No Selection", "Please select a test from history")
            return
        
        config_path = f"results/{selected}/config.json"
        if not os.path.exists(config_path):
            messagebox.showerror("Error", f"Config file not found:\n{config_path}")
            return
        
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            # Populate UI fields from config
            self.task_var.set(config.get("task", "parity"))
            self.n_neurons_var.set(str(config.get("n_neurons", 64)))
            # Don't manually set input/output_dim - let auto-config handle it after task is set
            self.kv_dim_var.set(str(config.get("kv_dim", 16)))
            self.num_heads_var.set(str(config.get("num_heads", 4)))
            self.history_len_var.set(str(config.get("history_len", 5)))
            self.history_clear_mode_var.set(config.get("history_clear_mode", "per_sequence"))
            self.kv_clear_mode_var.set(config.get("kv_clear_mode", "per_sequence"))
            self.seed_var.set(str(config.get("seed", 42)))
            self.seq_len_var.set(str(config.get("seq_len", 4)))
            self.ticks_var.set(str(config.get("ticks_per_step", 8)))
            
            # Trigger auto-configuration based on loaded task and seq_len
            self.on_task_changed()
            
            # Training params (if present)
            self.generations_var.set(str(config.get("generations", 5000)))
            self.population_var.set(str(config.get("population_size", 64)))
            self.batch_size_var.set(str(config.get("batch_size", 8)))
            self.noise_scale_var.set(str(config.get("noise_scale", 0.02)))
            self.damp_factor_var.set(str(config.get("damp_factor", 0.95)))
            self.learning_rate_var.set(str(config.get("learning_rate", 0.05)))
            self.gradient_method_var.set(config.get("gradient_recombination", "standard"))
            self.top_k_frac_var.set(str(config.get("top_k_frac", 0.5)))
            self.target_loss_var.set(str(config.get("target_loss", 0.01)))
            self.final_loss_var.set(str(config.get("final_loss", 0.005)))
            
            # Adaptive params (if present)
            self.adaptive_mode_var.set(config.get("adaptive_mode", "reduce_ticks"))
            self.min_ticks_var.set(str(config.get("min_ticks", 1)))
            self.max_seq_len_var.set(str(config.get("max_seq_len", 32)))
            self.seq_step_var.set(str(config.get("seq_len_step", 1)))
            self.checkpoint_freq_var.set(str(config.get("checkpoint_freq", 10)))
            
            # Population config (if present)
            if "population_config" in config:
                pop_config = config["population_config"]
                for base_type in pop_config:
                    if base_type in self.pop_entries:
                        for magnitude in pop_config[base_type]:
                            if magnitude in self.pop_entries[base_type]:
                                for modifier in pop_config[base_type][magnitude]:
                                    if modifier in self.pop_entries[base_type][magnitude]:
                                        count = pop_config[base_type][magnitude][modifier]
                                        self.pop_entries[base_type][magnitude][modifier].set(str(count))
                self.preset_var.set("Custom")
                self.update_population_total()
            
            messagebox.showinfo("Success", f"Loaded configuration from:\n{selected}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load config:\n{e}")
    
    def view_history(self):
        """View telemetry from selected test"""
        selected = self.history_var.get()
        if not selected:
            messagebox.showwarning("No Selection", "Please select a test from history")
            return
        
        telemetry_path = f"results/{selected}/telemetry.csv"
        if not os.path.exists(telemetry_path):
            messagebox.showerror("Error", f"Telemetry file not found:\n{telemetry_path}")
            return
        
        # Load and display the selected test's telemetry
        self.current_telemetry_path = telemetry_path
        self.update_single_panel(1)
        self.update_single_panel(2)
        messagebox.showinfo("Viewing", f"Now displaying data from:\n{selected}")
    
    def open_experiment_viewer(self):
        """Open experiment viewer window"""
        viewer = tk.Toplevel(self.root)
        viewer.title("📊 Experiment Viewer")
        viewer.geometry("900x600")
        viewer.configure(bg=NeonStyle.BG)
        
        # Create treeview
        tree_frame = tk.Frame(viewer, bg=NeonStyle.BG)
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Scrollbars
        vsb = ttk.Scrollbar(tree_frame, orient="vertical")
        hsb = ttk.Scrollbar(tree_frame, orient="horizontal")
        
        # Tree with columns
        tree = ttk.Treeview(tree_frame, columns=("Name", "Tests", "Status", "Best Loss"),
                           yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        vsb.config(command=tree.yview)
        hsb.config(command=tree.xview)
        
        # Configure columns
        tree.heading("#0", text="Experiments")
        tree.heading("Name", text="Name")
        tree.heading("Tests", text="# Tests")
        tree.heading("Status", text="Status")
        tree.heading("Best Loss", text="Best Loss")
        
        tree.column("#0", width=200)
        tree.column("Name", width=250)
        tree.column("Tests", width=80)
        tree.column("Status", width=100)
        tree.column("Best Loss", width=100)
        
        # Pack tree and scrollbars
        tree.grid(row=0, column=0, sticky='nsew')
        vsb.grid(row=0, column=1, sticky='ns')
        hsb.grid(row=1, column=0, sticky='ew')
        tree_frame.grid_rowconfigure(0, weight=1)
        tree_frame.grid_columnconfigure(0, weight=1)
        
        # Populate tree
        self.populate_experiment_tree(tree)
        
        # Button frame
        btn_frame = tk.Frame(viewer, bg=NeonStyle.BG)
        btn_frame.pack(fill=tk.X, padx=10, pady=5)
        
        load_test_btn = tk.Button(btn_frame, text="📊 Load Test Data", 
            command=lambda: self.load_from_tree(tree),
            bg=NeonStyle.FG, fg=NeonStyle.BG, font=('Consolas', 9, 'bold'))
        load_test_btn.pack(side=tk.LEFT, padx=5)
        
        continue_exp_btn = tk.Button(btn_frame, text="🔬 Continue Experiment", 
            command=lambda: self.continue_experiment_from_tree(tree, viewer),
            bg='#39FF14', fg=NeonStyle.BG, font=('Consolas', 9, 'bold'))
        continue_exp_btn.pack(side=tk.LEFT, padx=5)
        
        refresh_btn = tk.Button(btn_frame, text="🔄 Refresh", 
            command=lambda: self.populate_experiment_tree(tree),
            bg=NeonStyle.BORDER, fg=NeonStyle.BG, font=('Consolas', 9, 'bold'))
        refresh_btn.pack(side=tk.LEFT, padx=5)

    
    def populate_experiment_tree(self, tree):
        """Populate experiment tree with experiments and tests"""
        # Clear existing items
        for item in tree.get_children():
            tree.delete(item)
        
        # Scan experiments/ directory
        if os.path.exists("experiments"):
            for exp_dir in sorted(glob.glob("experiments/*"), reverse=True):
                if not os.path.isdir(exp_dir):
                    continue
                
                exp_name = os.path.basename(exp_dir)
                test_dirs = sorted(glob.glob(os.path.join(exp_dir, "*")))
                num_tests = len([d for d in test_dirs if os.path.isdir(d)])
                
                # Calculate best loss across all tests
                best_loss = float('inf')
                for test_dir in test_dirs:
                    if not os.path.isdir(test_dir):
                        continue
                    telemetry_path = os.path.join(test_dir, "telemetry.csv")
                    if os.path.exists(telemetry_path):
                        try:
                            df = pd.read_csv(telemetry_path)
                            if "gen_loss_mean" in df.columns:
                                min_loss = df["gen_loss_mean"].min()
                                best_loss = min(best_loss, min_loss)
                        except:
                            pass
                
                best_loss_str = f"{best_loss:.6f}" if best_loss < float('inf') else "N/A"
                
                # Insert experiment node
                exp_id = tree.insert("", "end", text=exp_name, 
                    values=(exp_name, num_tests, "Complete" if num_tests > 0 else "Empty", best_loss_str),
                    tags=('experiment',))
                
                # Insert test nodes
                for test_dir in sorted(test_dirs, reverse=True):
                    if not os.path.isdir(test_dir):
                        continue
                    test_name = os.path.basename(test_dir)
                    telemetry_path = os.path.join(test_dir, "telemetry.csv")
                    
                    if os.path.exists(telemetry_path):
                        try:
                            df = pd.read_csv(telemetry_path)
                            final_loss = df["gen_loss_mean"].iloc[-1] if "gen_loss_mean" in df else "N/A"
                            min_loss = df["gen_loss_mean"].min() if "gen_loss_mean" in df else "N/A"
                            convergence_gen = df[df["gen_loss_mean"] <= 0.01].index[0] if any(df["gen_loss_mean"] <= 0.01) else "N/A"
                            status = "Complete"
                        except:
                            final_loss = min_loss = convergence_gen = "N/A"
                            status = "Error"
                    else:
                        final_loss = min_loss = convergence_gen = "N/A"
                        status = "No Data"
                    
                    tree.insert(exp_id, "end", text=test_name,
                        values=(test_name, f"Gen: {convergence_gen}", status, f"{final_loss}" if isinstance(final_loss, str) else f"{final_loss:.6f}"),
                        tags=('test', test_dir))
        
        # Also scan old results/ directory for backward compatibility
        if os.path.exists("results"):
            results_id = tree.insert("", "end", text="[Legacy Results]",
                values=("results/", "N/A", "Legacy", "N/A"),
                tags=('legacy',))
            
            for test_dir in sorted(glob.glob("results/*"), reverse=True)[:20]:  # Limit to 20 most recent
                if not os.path.isdir(test_dir):
                    continue
                test_name = os.path.basename(test_dir)
                telemetry_path = os.path.join(test_dir, "telemetry.csv")
                
                if os.path.exists(telemetry_path):
                    try:
                        df = pd.read_csv(telemetry_path)
                        final_loss = df["gen_loss_mean"].iloc[-1] if "gen_loss_mean" in df else "N/A"
                        status = "Complete"
                    except:
                        final_loss = "N/A"
                        status = "Error"
                else:
                    final_loss = "N/A"
                    status = "No Data"
                
                tree.insert(results_id, "end", text=test_name,
                    values=(test_name, "", status, f"{final_loss}" if isinstance(final_loss, str) else f"{final_loss:.6f}"),
                    tags=('test', test_dir))
    
    def load_from_tree(self, tree):
        """Load selected test from tree into telemetry viewer"""
        selection = tree.selection()
        if not selection:
            messagebox.showwarning("No Selection", "Please select a test to load")
            return
        
        item = selection[0]
        tags = tree.item(item, 'tags')
        
        if 'test' in tags:
            test_dir = tags[1]  # Second tag is the directory path
            telemetry_path = os.path.join(test_dir, "telemetry.csv")
            
            if os.path.exists(telemetry_path):
                self.current_telemetry_path = telemetry_path
                self.update_single_panel(1)
                self.update_single_panel(2)
                messagebox.showinfo("Loaded", f"Now viewing:\n{test_dir}")
            else:
                messagebox.showerror("Error", f"Telemetry file not found:\n{telemetry_path}")
        else:
            messagebox.showinfo("Info", "Please select a test (not an experiment folder)")
    
    def continue_experiment_from_tree(self, tree, viewer_window):
        """Continue an experiment selected from the tree"""
        selection = tree.selection()
        if not selection:
            messagebox.showwarning("No Selection", "Please select an experiment to continue")
            return
        
        item = selection[0]
        tags = tree.item(item, 'tags')
        
        # If it's a test, get its parent experiment
        if 'test' in tags:
            parent = tree.parent(item)
            if parent:
                item = parent
                tags = tree.item(item, 'tags')
        
        # Now we should have an experiment
        if 'experiment' in tags:
            exp_name = tree.item(item, 'values')[0]  # Get experiment name from values
            self.experiment_name_var.set(exp_name)
            
            # Load the experiment
            exp_dir = f"experiments/{exp_name}/"
            if os.path.exists(exp_dir):
                # Load notes
                notes_path = os.path.join(exp_dir, "notes.json")
                if os.path.exists(notes_path):
                    try:
                        with open(notes_path, 'r') as f:
                            self.experiment_notes = json.load(f)
                    except:
                        self.experiment_notes = {"hypothesis": "", "setup": "", "results": ""}
                else:
                    self.experiment_notes = {"hypothesis": "", "setup": "", "results": ""}
                
                self.current_experiment = exp_name
                test_count = len([d for d in glob.glob(os.path.join(exp_dir, "*")) if os.path.isdir(d)])
                
                self.update_experiment_status()
                viewer_window.destroy()  # Close viewer
                messagebox.showinfo("Experiment Loaded", 
                    f"Continuing experiment:\n{exp_name}\n\nExisting tests: {test_count}\n\nRun new tests to add them to this experiment.")
            else:
                messagebox.showerror("Error", f"Experiment directory not found:\n{exp_dir}")
        else:
            messagebox.showinfo("Info", "Please select an experiment folder")

    
    def open_notes_editor(self):
        """Open notes editor for current experiment"""
        notes_window = tk.Toplevel(self.root)
        notes_window.title(f"📝 Notes - {self.experiment_name_var.get()}")
        notes_window.geometry("700x500")
        notes_window.configure(bg=NeonStyle.BG)
        
        # Create notebook for tabs
        notebook = ttk.Notebook(notes_window)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Hypothesis tab
        hyp_frame = tk.Frame(notebook, bg=NeonStyle.PANEL_BG)
        notebook.add(hyp_frame, text="Hypothesis")
        
        hyp_label = tk.Label(hyp_frame, text="Research Hypothesis:", 
            bg=NeonStyle.PANEL_BG, fg=NeonStyle.ACCENT, font=('Consolas', 10, 'bold'))
        hyp_label.pack(anchor=tk.W, padx=10, pady=5)
        
        hyp_text = tk.Text(hyp_frame, bg='#2a2a2a', fg=NeonStyle.TEXT, 
            font=('Consolas', 9), wrap=tk.WORD, height=15)
        hyp_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        hyp_text.insert('1.0', self.experiment_notes.get("hypothesis", ""))
        
        # Setup tab
        setup_frame = tk.Frame(notebook, bg=NeonStyle.PANEL_BG)
        notebook.add(setup_frame, text="Setup")
        
        setup_label = tk.Label(setup_frame, text="Experimental Setup:", 
            bg=NeonStyle.PANEL_BG, fg=NeonStyle.ACCENT, font=('Consolas', 10, 'bold'))
        setup_label.pack(anchor=tk.W, padx=10, pady=5)
        
        setup_text = tk.Text(setup_frame, bg='#2a2a2a', fg=NeonStyle.TEXT, 
            font=('Consolas', 9), wrap=tk.WORD, height=15)
        setup_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        setup_text.insert('1.0', self.experiment_notes.get("setup", ""))
        
        # Results tab
        results_frame = tk.Frame(notebook, bg=NeonStyle.PANEL_BG)
        notebook.add(results_frame, text="Results & Analysis")
        
        results_label = tk.Label(results_frame, text="Results & Analysis:", 
            bg=NeonStyle.PANEL_BG, fg=NeonStyle.ACCENT, font=('Consolas', 10, 'bold'))
        results_label.pack(anchor=tk.W, padx=10, pady=5)
        
        results_text = tk.Text(results_frame, bg='#2a2a2a', fg=NeonStyle.TEXT, 
            font=('Consolas', 9), wrap=tk.WORD, height=15)
        results_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        results_text.insert('1.0', self.experiment_notes.get("results", ""))
        
        # Save button
        def save_notes():
            self.experiment_notes["hypothesis"] = hyp_text.get('1.0', tk.END).strip()
            self.experiment_notes["setup"] = setup_text.get('1.0', tk.END).strip()
            self.experiment_notes["results"] = results_text.get('1.0', tk.END).strip()
            
            # Save to file
            exp_name = self.experiment_name_var.get()
            exp_dir = f"experiments/{exp_name}/"
            os.makedirs(exp_dir, exist_ok=True)
            
            with open(os.path.join(exp_dir, "notes.json"), "w") as f:
                json.dump(self.experiment_notes, f, indent=4)
            
            messagebox.showinfo("Saved", f"Notes saved to:\n{exp_dir}notes.json")
            notes_window.destroy()
        
        save_btn = tk.Button(notes_window, text="💾 Save Notes", command=save_notes,
            bg='#39FF14', fg=NeonStyle.BG, font=('Consolas', 10, 'bold'))
        save_btn.pack(pady=10)
    
    def generate_report(self):
        """Generate markdown report for current experiment"""
        exp_name = self.experiment_name_var.get()
        exp_dir = f"experiments/{exp_name}/"
        
        if not os.path.exists(exp_dir):
            messagebox.showwarning("No Experiment", f"Experiment directory not found:\n{exp_dir}")
            return
        
        # Load notes if they exist
        notes_path = os.path.join(exp_dir, "notes.json")
        if os.path.exists(notes_path):
            with open(notes_path, 'r') as f:
                notes = json.load(f)
        else:
            notes = self.experiment_notes
        
        # Generate report
        report_lines = []
        report_lines.append(f"# Experiment Report: {exp_name}\n")
        report_lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Hypothesis
        if notes.get("hypothesis"):
            report_lines.append("## Hypothesis\n")
            report_lines.append(f"{notes['hypothesis']}\n\n")
        
        # Setup
        if notes.get("setup"):
            report_lines.append("## Experimental Setup\n")
            report_lines.append(f"{notes['setup']}\n\n")
        
        # Tests summary
        report_lines.append("## Tests\n\n")
        test_dirs = sorted(glob.glob(os.path.join(exp_dir, "*")))
        
        for test_dir in test_dirs:
            if not os.path.isdir(test_dir):
                continue
            
            test_name = os.path.basename(test_dir)
            config_path = os.path.join(test_dir, "config.json")
            telemetry_path = os.path.join(test_dir, "telemetry.csv");
            
            report_lines.append(f"### {test_name}\n\n")
            
            # Config
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    config = json.load(f)
                report_lines.append("**Configuration:**\n")
                report_lines.append(f"- Task: {config.get('task', 'N/A')}\n")
                report_lines.append(f"- Seq Length: {config.get('seq_len', 'N/A')}\n")
                report_lines.append(f"- Ticks/Step: {config.get('ticks_per_step', 'N/A')}\n")
                report_lines.append(f"- Neurons: {config.get('n_neurons', 'N/A')}\n")
                report_lines.append(f"- Population: {config.get('population_size', 'N/A')}\n")
                report_lines.append(f"- Adaptive Mode: {config.get('adaptive_mode', 'N/A')}\n\n")
            
            # Results
            if os.path.exists(telemetry_path):
                try:
                    df = pd.read_csv(telemetry_path)
                    report_lines.append("**Results:**\n")
                    report_lines.append(f"- Generations: {len(df)}\n")
                    if "gen_loss_mean" in df.columns:
                        final_loss = df["gen_loss_mean"].iloc[-1]
                        min_loss = df["gen_loss_mean"].min()
                        report_lines.append(f"- Final Loss: {final_loss:.6f}\n")
                        report_lines.append(f"- Best Loss: {min_loss:.6f}\n")
                        if any(df["gen_loss_mean"] <= 0.005):
                            conv_gen = df[df["gen_loss_mean"] <= 0.005].index[0]
                            report_lines.append(f"- Convergence (loss<0.005): Generation {conv_gen}\n")
                    report_lines.append(f"- Telemetry: `{test_name}/telemetry.csv`\n\n")
                except Exception as e:
                    report_lines.append(f"*Error reading telemetry: {e}*\n\n")
        
        # Results & Analysis
        if notes.get("results"):
            report_lines.append("## Results & Analysis\n")
            report_lines.append(f"{notes['results']}\n\n")
        
        # Save report
        report_path = os.path.join(exp_dir, "report.md")
        with open(report_path, 'w') as f:
            f.writelines(report_lines)
        
        messagebox.showinfo("Report Generated", f"Report saved to:\n{report_path}")

        
    def build_model_config(self, parent):
        """Model Architecture Configuration"""
        frame = self.create_neon_frame(parent, "🧠 Model Architecture")
        
        self.n_neurons_var = self.create_entry_row(frame, "Neurons:", "64", 0, "n_neurons")
        self.input_dim_var, self.input_dim_entry = self.create_entry_row(frame, "Input Dim:", "1", 1, "input_dim", return_widget=True)
        self.output_dim_var, self.output_dim_entry = self.create_entry_row(frame, "Output Dim:", "1", 2, "output_dim", return_widget=True)
        
        ttk.Label(frame, text="─── Attention ───", style='Neon.TLabel',
                 foreground=NeonStyle.ACCENT).grid(row=3, column=0, columnspan=2, pady=3)
        self.kv_dim_var = self.create_entry_row(frame, "KV Dim:", "16", 4, "kv_dim")
        self.num_heads_var = self.create_entry_row(frame, "Num Heads:", "4", 5, "num_heads")
        
        ttk.Label(frame, text="─── Plasticity ───", style='Neon.TLabel',
                 foreground=NeonStyle.ACCENT).grid(row=6, column=0, columnspan=2, pady=3)
        self.history_len_var = self.create_entry_row(frame, "History Len:", "5", 7, "history_len")
        
        # History clearing mode
        lbl = ttk.Label(frame, text="History Clear:", style='Neon.TLabel')
        lbl.grid(row=8, column=0, sticky=tk.W, padx=5, pady=1)
        lbl.bind('<Enter>', lambda e: self.show_help(e, "history_clear_mode"))
        lbl.bind('<Leave>', self.hide_help)
        
        self.history_clear_mode_var = tk.StringVar(value="per_sequence")
        hist_combo = ttk.Combobox(frame, textvariable=self.history_clear_mode_var,
            values=["never", "per_sequence", "per_batch", "per_generation", "every_n"],
            state='readonly', width=12)
        hist_combo.grid(row=8, column=1, padx=5, pady=1)
        hist_combo.bind('<Enter>', lambda e: self.show_help(e, "history_clear_mode"))
        hist_combo.bind('<Leave>', self.hide_help)
        
        # KV cache clearing mode
        lbl = ttk.Label(frame, text="KV Clear:", style='Neon.TLabel')
        lbl.grid(row=9, column=0, sticky=tk.W, padx=5, pady=1)
        lbl.bind('<Enter>', lambda e: self.show_help(e, "kv_clear_mode"))
        lbl.bind('<Leave>', self.hide_help)
        
        self.kv_clear_mode_var = tk.StringVar(value="per_timestep")
        kv_combo = ttk.Combobox(frame, textvariable=self.kv_clear_mode_var,
            values=["never", "per_timestep", "per_sequence", "per_batch", "per_generation", "every_n"],
            state='readonly', width=12, style='Neon.TCombobox')
        kv_combo.grid(row=9, column=1, padx=5, pady=1)
        kv_combo.bind('<Enter>', lambda e: self.show_help(e, "kv_clear_mode"))
        kv_combo.bind('<Leave>', self.hide_help)
        
        self.seed_var = self.create_entry_row(frame, "Seed:", "1", 10, "seed")
            
    def build_training_config(self, parent):
        """Training Parameters Configuration"""
        frame = self.create_neon_frame(parent, "⚙️ Training Parameters")
        
        # Task selection
        lbl = ttk.Label(frame, text="Task:", style='Neon.TLabel')
        lbl.grid(row=0, column=0, sticky=tk.W, padx=5, pady=1)
        lbl.bind('<Enter>', lambda e: self.show_help(e, "task"))
        lbl.bind('<Leave>', self.hide_help)
        
        self.task_var = tk.StringVar(value="parity")
        task_combo = ttk.Combobox(frame, textvariable=self.task_var, 
            values=["parity", "binary_decoding", "binary_arithmetic"],
            state='readonly', width=10)
        task_combo.grid(row=0, column=1, padx=5, pady=1)
        task_combo.bind('<Enter>', lambda e: self.show_help(e, "task"))
        task_combo.bind('<Leave>', self.hide_help)
        task_combo.bind('<<ComboboxSelected>>', lambda e: self.on_task_changed())
        
        self.generations_var = self.create_entry_row(frame, "Generations:", "5000", 1, "generations")
        self.population_var = self.create_entry_row(frame, "Population:", "720", 2, "population")
        self.batch_size_var = self.create_entry_row(frame, "Batch Size:", "8", 3, "batch_size")
        self.seq_len_var, self.seq_len_entry = self.create_entry_row(frame, "Seq Length:", "4", 4, "seq_len", return_widget=True)
        # Add trace to seq_len for tasks that depend on it
        self.seq_len_var.trace_add('write', lambda *args: self.on_seq_len_changed())
        self.ticks_var = self.create_entry_row(frame, "Ticks/Step:", "8", 5, "ticks_per_step")
            
        ttk.Label(frame, text="─── ES Dynamics ───", style='Neon.TLabel',
                 foreground=NeonStyle.ACCENT).grid(row=6, column=0, columnspan=2, pady=3)
        self.noise_scale_var = self.create_entry_row(frame, "Noise Scale:", "0.05", 7, "noise_scale")
        self.damp_factor_var = self.create_entry_row(frame, "Damp Factor:", "0.95", 8, "damp_factor")
        self.learning_rate_var = self.create_entry_row(frame, "Learn Rate:", "0.03", 9, "learning_rate")
        
        # Gradient Recombination Method
        lbl = ttk.Label(frame, text="Gradient Method:", style='Neon.TLabel')
        lbl.grid(row=10, column=0, sticky=tk.W, padx=5, pady=1)
        lbl.bind('<Enter>', lambda e: self.show_help(e, "gradient_method"))
        lbl.bind('<Leave>', self.hide_help)
        
        self.gradient_method_var = tk.StringVar(value="standard")
        method_combo = ttk.Combobox(frame, textvariable=self.gradient_method_var,
            values=["standard", "top_k", "per_param_credit", "noise_pattern"],
            state='readonly', width=10)
        method_combo.grid(row=10, column=1, padx=5, pady=1)
        method_combo.bind('<Enter>', lambda e: self.show_help(e, "gradient_method"))
        method_combo.bind('<Leave>', self.hide_help)
        method_combo.bind('<<ComboboxSelected>>', lambda e: self.on_gradient_method_changed())
        
        # Top-K fraction (only visible for top_k method)
        self.top_k_frac_var = self.create_entry_row(frame, "Top-K Frac:", "0.5", 11, "top_k_frac")
        
        ttk.Label(frame, text="─── Loss Thresholds ───", style='Neon.TLabel',
                 foreground=NeonStyle.ACCENT).grid(row=12, column=0, columnspan=2, pady=3)
        self.target_loss_var = self.create_entry_row(frame, "Adaptive Loss:", "0.01", 13, "target_loss")
        self.final_loss_var = self.create_entry_row(frame, "Final Loss:", "0.005", 14, "final_loss")
    
    def build_population_config(self, parent):
        """Population Configuration Panel"""
        # Main collapsible frame
        main_frame = tk.Frame(parent, bg=NeonStyle.BG)
        main_frame.pack(padx=5, pady=3, fill=tk.X)
        
        # Header with collapse button
        header = tk.Frame(main_frame, bg=NeonStyle.PANEL_BG, relief='solid', borderwidth=2)
        header.pack(fill=tk.X)
        
        self.pop_config_visible = False
        self.pop_toggle_btn = tk.Button(header, text="▶", 
            command=self.toggle_population_config, bg=NeonStyle.BORDER, fg=NeonStyle.BG,
            font=('Consolas', 8, 'bold'), width=2, cursor='hand2')
        self.pop_toggle_btn.pack(side=tk.LEFT, padx=2, pady=2)
        
        title_lbl = tk.Label(header, text="👥 Population Configuration", 
            bg=NeonStyle.PANEL_BG, fg=NeonStyle.ACCENT, 
            font=('Consolas', 9, 'bold'))
        title_lbl.pack(side=tk.LEFT, padx=5)
        
        # Total population display
        self.total_pop_var = tk.StringVar(value="Total: 320")
        total_lbl = tk.Label(header, textvariable=self.total_pop_var,
            bg=NeonStyle.PANEL_BG, fg=NeonStyle.FG,
            font=('Consolas', 8, 'bold'))
        total_lbl.pack(side=tk.RIGHT, padx=10)
        
        # Collapsible content frame
        self.pop_config_content = tk.Frame(main_frame, bg=NeonStyle.PANEL_BG, relief='solid', borderwidth=2)
        
        # Preset controls at top
        preset_frame = tk.Frame(self.pop_config_content, bg=NeonStyle.PANEL_BG)
        preset_frame.pack(fill=tk.X, padx=5, pady=5)
        
        tk.Label(preset_frame, text="Preset:", bg=NeonStyle.PANEL_BG, 
                fg=NeonStyle.TEXT, font=('Consolas', 8)).pack(side=tk.LEFT, padx=5)
        
        self.preset_var = tk.StringVar(value="Legacy Adaptive (64)")
        preset_combo = ttk.Combobox(preset_frame, textvariable=self.preset_var,
            values=["Legacy Adaptive (64)", "Kitchen Sink (320)", "Balanced (80)", "Contrarian Heavy (160)", "Minimal (40)", "Custom"],
            state='readonly', width=22)
        preset_combo.pack(side=tk.LEFT, padx=5)
        preset_combo.bind('<<ComboboxSelected>>', lambda e: self.load_population_preset())
        
        tk.Button(preset_frame, text="Save Config", command=self.save_population_config,
            bg=NeonStyle.BORDER, fg=NeonStyle.BG, font=('Consolas', 7, 'bold'),
            cursor='hand2').pack(side=tk.LEFT, padx=5)
        
        tk.Button(preset_frame, text="Load Config", command=self.load_population_config_file,
            bg=NeonStyle.BORDER, fg=NeonStyle.BG, font=('Consolas', 7, 'bold'),
            cursor='hand2').pack(side=tk.LEFT, padx=2)
        
        # Scrollable population grid
        canvas = tk.Canvas(self.pop_config_content, bg=NeonStyle.PANEL_BG, 
                          highlightthickness=0, height=400)
        scrollbar = ttk.Scrollbar(self.pop_config_content, orient="vertical", command=canvas.yview)
        pop_grid_frame = tk.Frame(canvas, bg=NeonStyle.PANEL_BG)
        
        pop_grid_frame.bind("<Configure>", 
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        
        canvas.create_window((0, 0), window=pop_grid_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Build population grid
        self.pop_entries = {}  # {base_type: {magnitude: {modifier: StringVar}}}
        
        base_types = ['adaptive', 'adaptive_light', 'rando', 'momentum', 'chaotic',
                     'gaussian_mixture', 'gradient_scaled', 'parameter_aware', 'historical_best']
        magnitudes = ['micro', 'trepid', 'standard', 'explorer', 'macro']
        modifiers = ['normal', 'contrarian', 'orthogonal', 'both']
        
        # Header row
        tk.Label(pop_grid_frame, text="Archetype", bg=NeonStyle.PANEL_BG, fg=NeonStyle.ACCENT,
                font=('Consolas', 8, 'bold'), width=17, anchor=tk.W).grid(row=0, column=0, padx=2, pady=2, sticky=tk.W)
        tk.Label(pop_grid_frame, text="Magnitude", bg=NeonStyle.PANEL_BG, fg=NeonStyle.ACCENT,
                font=('Consolas', 8, 'bold'), width=10).grid(row=0, column=1, padx=2, pady=2)
        for i, mod in enumerate(modifiers):
            tk.Label(pop_grid_frame, text=mod.capitalize(), bg=NeonStyle.PANEL_BG, fg=NeonStyle.ACCENT,
                    font=('Consolas', 8, 'bold'), width=10).grid(row=0, column=2+i, padx=2, pady=2)
        
        row = 1
        for base_type in base_types:
            self.pop_entries[base_type] = {}
            
            # Archetype label (spans first magnitude row)
            tk.Label(pop_grid_frame, text=base_type, bg=NeonStyle.PANEL_BG, fg=NeonStyle.FG,
                    font=('Consolas', 8, 'bold'), width=17, anchor=tk.W).grid(row=row, column=0, 
                    rowspan=len(magnitudes), padx=2, pady=2, sticky=tk.W)
            
            for mag_idx, magnitude in enumerate(magnitudes):
                self.pop_entries[base_type][magnitude] = {}
                
                # Magnitude label
                tk.Label(pop_grid_frame, text=magnitude, bg=NeonStyle.PANEL_BG, fg=NeonStyle.TEXT,
                        font=('Consolas', 7), width=10).grid(row=row, column=1, padx=2, pady=1)
                
                # Entry fields for each modifier
                for mod_idx, modifier in enumerate(modifiers):
                    var = tk.StringVar(value="0")
                    var.trace_add('write', lambda *args: self.update_population_total())
                    
                    entry = tk.Entry(pop_grid_frame, textvariable=var, width=8,
                                   bg='#2a2a2a', fg=NeonStyle.TEXT, font=('Consolas', 8),
                                   relief='solid', borderwidth=1, justify='center')
                    entry.grid(row=row, column=2+mod_idx, padx=2, pady=1)
                    
                    self.pop_entries[base_type][magnitude][modifier] = var
                
                row += 1
            
            # Separator after each base type
            if base_type != base_types[-1]:
                ttk.Separator(pop_grid_frame, orient='horizontal').grid(
                    row=row, column=0, columnspan=6, sticky='ew', pady=2)
                row += 1
        
        # Initialize with kitchen sink preset
        self.load_population_preset()
            
    def toggle_population_config(self):
        """Toggle population config panel visibility and resize controls frame"""
        if self.pop_config_visible:
            self.pop_config_content.pack_forget()
            self.pop_toggle_btn.config(text="▶")
            self.pop_config_visible = False
            # Collapse back to normal width
            self.controls_frame.config(width=400)
        else:
            self.pop_config_content.pack(fill=tk.BOTH, expand=True)
            self.pop_toggle_btn.config(text="▼")
            self.pop_config_visible = True
            # Expand to fit population grid
            self.controls_frame.config(width=600)
    
    def update_population_total(self):
        """Calculate and display total population from entries"""
        total = 0
        for base_type in self.pop_entries:
            for magnitude in self.pop_entries[base_type]:
                for modifier in self.pop_entries[base_type][magnitude]:
                    try:
                        count = int(self.pop_entries[base_type][magnitude][modifier].get())
                        total += count
                    except:
                        pass
        
        self.total_pop_var.set(f"Total: {total}")
        self.population_var.set(str(total))
    
    def load_population_preset(self):
        """Load a population configuration preset"""
        preset = self.preset_var.get()
        
        # Clear all entries first
        for base_type in self.pop_entries:
            for magnitude in self.pop_entries[base_type]:
                for modifier in self.pop_entries[base_type][magnitude]:
                    self.pop_entries[base_type][magnitude][modifier].set("0")
        
        base_types = ['adaptive', 'rando', 'momentum', 'chaotic',
                     'gaussian_mixture', 'gradient_scaled', 'parameter_aware', 'historical_best']
        magnitudes = ['micro', 'trepid', 'standard', 'explorer', 'macro']
        
        if preset == "Legacy Adaptive (64)":
            # Original behavior: 64 adaptive-standard-normal only
            self.pop_entries['adaptive']['standard']['normal'].set("64")
        
        elif preset == "Kitchen Sink (320)":
            # 8 base × 5 magnitudes × 2 (normal/contrarian) × 4 copies = 320
            for base_type in base_types:
                for magnitude in magnitudes:
                    self.pop_entries[base_type][magnitude]['normal'].set("4")
                    self.pop_entries[base_type][magnitude]['contrarian'].set("4")
        
        elif preset == "Balanced (80)":
            # Focus on standard magnitude, 2 of each base type
            for base_type in base_types:
                self.pop_entries[base_type]['standard']['normal'].set("2")
                self.pop_entries[base_type]['trepid']['normal'].set("1")
                self.pop_entries[base_type]['explorer']['normal'].set("1")
                self.pop_entries[base_type]['standard']['contrarian'].set("1")
        
        elif preset == "Contrarian Heavy (160)":
            # Emphasize contrarian and both modifiers
            for base_type in base_types:
                for magnitude in magnitudes:
                    self.pop_entries[base_type][magnitude]['contrarian'].set("3")
                    self.pop_entries[base_type][magnitude]['both'].set("1")
        
        elif preset == "Minimal (40)":
            # 1 of each base type at standard magnitude
            for base_type in base_types:
                self.pop_entries[base_type]['standard']['normal'].set("2")
                self.pop_entries[base_type]['standard']['contrarian'].set("1")
                self.pop_entries[base_type]['trepid']['normal'].set("1")
                self.pop_entries[base_type]['explorer']['normal'].set("1")
        
        self.update_population_total()
    
    def save_population_config(self):
        """Save current population configuration to JSON"""
        from tkinter import filedialog
        
        config = {}
        for base_type in self.pop_entries:
            config[base_type] = {}
            for magnitude in self.pop_entries[base_type]:
                config[base_type][magnitude] = {}
                for modifier in self.pop_entries[base_type][magnitude]:
                    try:
                        count = int(self.pop_entries[base_type][magnitude][modifier].get())
                        config[base_type][magnitude][modifier] = count
                    except:
                        config[base_type][magnitude][modifier] = 0
        
        filepath = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            title="Save Population Configuration"
        )
        
        if filepath:
            with open(filepath, 'w') as f:
                json.dump(config, f, indent=2)
            messagebox.showinfo("Success", f"Population config saved to:\n{filepath}")
    
    def load_population_config_file(self):
        """Load population configuration from JSON file"""
        from tkinter import filedialog
        
        filepath = filedialog.askopenfilename(
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            title="Load Population Configuration"
        )
        
        if filepath:
            try:
                with open(filepath, 'r') as f:
                    config = json.load(f)
                
                # Apply loaded config
                for base_type in config:
                    if base_type in self.pop_entries:
                        for magnitude in config[base_type]:
                            if magnitude in self.pop_entries[base_type]:
                                for modifier in config[base_type][magnitude]:
                                    if modifier in self.pop_entries[base_type][magnitude]:
                                        count = config[base_type][magnitude][modifier]
                                        self.pop_entries[base_type][magnitude][modifier].set(str(count))
                
                self.preset_var.set("Custom")
                self.update_population_total()
                messagebox.showinfo("Success", f"Population config loaded from:\n{filepath}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load config:\n{str(e)}")
            
    def build_adaptive_config(self, parent):
        """Adaptive Training Configuration"""
        frame = self.create_neon_frame(parent, "🎯 Adaptive Training")
        
        lbl = ttk.Label(frame, text="On Target:", style='Neon.TLabel')
        lbl.grid(row=0, column=0, sticky=tk.W, padx=5, pady=1)
        lbl.bind('<Enter>', lambda e: self.show_help(e, "adaptive_mode"))
        lbl.bind('<Leave>', self.hide_help)
        
        self.adaptive_mode_var = tk.StringVar(value="stop_training")
        mode_combo = ttk.Combobox(frame, textvariable=self.adaptive_mode_var,
            values=["reduce_ticks", "increase_seq_len", "stop_training", "none"],
            state='readonly', width=10)
        mode_combo.grid(row=0, column=1, padx=5, pady=1)
        mode_combo.bind('<Enter>', lambda e: self.show_help(e, "adaptive_mode"))
        mode_combo.bind('<Leave>', self.hide_help)
        
        self.min_ticks_var = self.create_entry_row(frame, "Min Ticks:", "2", 1, "min_ticks")
        self.max_seq_len_var = self.create_entry_row(frame, "Max Seq Len:", "16", 2, "max_seq_len")
        self.seq_step_var = self.create_entry_row(frame, "Seq Step:", "1", 3, "seq_step")
        self.checkpoint_freq_var = self.create_entry_row(frame, "Checkpoint:", "100", 4, "checkpoint_freq")
        
        # FP16 training mode
        self.use_fp16_var = tk.BooleanVar(value=False)
        fp16_cb = ttk.Checkbutton(frame, text="FP16 Training (match train/inference precision)", 
            variable=self.use_fp16_var, style='Neon.TCheckbutton')
        fp16_cb.grid(row=5, column=0, columnspan=2, sticky=tk.W, padx=5, pady=3)
        fp16_cb.bind('<Enter>', lambda e: self.show_help(e, "use_fp16"))
        fp16_cb.bind('<Leave>', self.hide_help)
    
    def build_eval_config(self, parent):
        """Evaluation Configuration"""
        frame = self.create_neon_frame(parent, "📊 Post-Training Evaluation")
        
        self.run_eval_var = tk.BooleanVar(value=True)
        cb = ttk.Checkbutton(frame, text="Run evaluation after training", 
            variable=self.run_eval_var, style='Neon.TCheckbutton')
        cb.grid(row=0, column=0, columnspan=2, sticky=tk.W, padx=5, pady=3)
        
        self.eval_batch_size_var = self.create_entry_row(frame, "Eval Batch:", "1024", 1, "eval_batch_size")
        self.eval_seq_len_var = self.create_entry_row(frame, "Eval Seq Len:", "4", 2, "eval_seq_len")
        self.eval_ticks_var = self.create_entry_row(frame, "Eval Ticks:", "auto", 3, "ticks_per_step")
        
        # Add help note
        note = tk.Label(frame, text="('auto' uses final training ticks)",
                       bg=NeonStyle.PANEL_BG, fg=NeonStyle.TEXT,
                       font=('Consolas', 7, 'italic'))
        note.grid(row=4, column=0, columnspan=2, sticky=tk.W, padx=5, pady=1)
            
    def build_control_buttons(self, parent):
        """Control Buttons"""
        button_frame = tk.Frame(parent, bg=NeonStyle.BG)
        button_frame.pack(pady=10, fill=tk.X, padx=5)
        
        self.run_btn = tk.Button(button_frame, text="▶ RUN TEST", 
            command=self.run_test, bg=NeonStyle.FG, fg=NeonStyle.BG,
            font=('Consolas', 10, 'bold'), relief='raised', bd=3,
            activebackground=NeonStyle.ACCENT, cursor='hand2')
        self.run_btn.pack(fill=tk.X, pady=2)
        
        self.stop_btn = tk.Button(button_frame, text="⏹ STOP", 
            command=self.stop_test, bg=NeonStyle.ACCENT, fg=NeonStyle.BG,
            font=('Consolas', 10, 'bold'), relief='raised', bd=3,
            activebackground='#FF073A', cursor='hand2', state='disabled')
        self.stop_btn.pack(fill=tk.X, pady=2)
        
        self.status_label = tk.Label(button_frame, text="⚡ Ready", 
            bg=NeonStyle.BG, fg=NeonStyle.FG, font=('Consolas', 9, 'bold'))
        self.status_label.pack(pady=5)
        
        # Experiment indicator
        self.exp_status_label = tk.Label(button_frame, text="", 
            bg=NeonStyle.BG, fg=NeonStyle.ACCENT, font=('Consolas', 7))
        self.exp_status_label.pack(pady=2)
        self.update_experiment_status()

        
    def build_graph_panel(self, parent, panel_id):
        """Build a telemetry visualization panel"""
        # Main container
        main_frame = tk.Frame(parent, bg=NeonStyle.BG,
                             highlightbackground=NeonStyle.BORDER,
                             highlightthickness=2)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Header with collapse button
        header_frame = tk.Frame(main_frame, bg=NeonStyle.PANEL_BG)
        header_frame.pack(fill=tk.X, padx=2, pady=2)
        
        header_label = tk.Label(header_frame, text=f"📊 Telemetry Panel {panel_id}",
                               bg=NeonStyle.PANEL_BG, fg=NeonStyle.ACCENT,
                               font=('Consolas', 9, 'bold'))
        header_label.pack(side=tk.LEFT, padx=5)
        
        # Collapse button for telemetry controls
        if panel_id == 1:
            self.telemetry_visible_1 = True
            toggle_btn = tk.Button(header_frame, text="◀",
                command=lambda: self.toggle_telemetry(1),
                bg=NeonStyle.BORDER, fg=NeonStyle.BG,
                font=('Consolas', 8, 'bold'), width=2, cursor='hand2')
            toggle_btn.pack(side=tk.RIGHT, padx=5)
            self.toggle_tel_btn_1 = toggle_btn
        else:
            self.telemetry_visible_2 = True
            toggle_btn = tk.Button(header_frame, text="◀",
                command=lambda: self.toggle_telemetry(2),
                bg=NeonStyle.BORDER, fg=NeonStyle.BG,
                font=('Consolas', 8, 'bold'), width=2, cursor='hand2')
            toggle_btn.pack(side=tk.RIGHT, padx=5)
            self.toggle_tel_btn_2 = toggle_btn
        
        # Content container
        content_frame = tk.Frame(main_frame, bg=NeonStyle.BG)
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left: Telemetry controls (collapsible)
        control_frame = tk.Frame(content_frame, bg=NeonStyle.PANEL_BG)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        
        if panel_id == 1:
            self.telemetry_controls_1 = control_frame
        else:
            self.telemetry_controls_2 = control_frame
        
        # Metric categories
        metric_categories = {
            "Training": ["gen_loss", "avg_reward", "surprise"],
            "Architecture": ["ticks_per_step", "seq_len"],
            "ES Dynamics": ["avg_noise_scale", "noise_global_multiplier", 
                           "kept_frac", "damp_frac", "reward_std", "grad_norm"],
            "Performance": ["forward_sec", "retrieval_hit_rate"],
            "Task-Specific": ["operation_is_add"]
        }
        
        all_metrics = [m for metrics in metric_categories.values() for m in metrics]
        
        # Create vars for this panel
        metric_vars = {m: tk.BooleanVar() for m in all_metrics}
        metric_colors = {m: tk.StringVar(value=list(NEON_COLORS.keys())[i % len(NEON_COLORS)]) 
                        for i, m in enumerate(all_metrics)}
        
        # Default selections for each panel
        if panel_id == 1:
            metric_vars["gen_loss"].set(True)
            metric_vars["surprise"].set(True)
            metric_vars["reward_std"].set(True)
        else:
            metric_vars["avg_noise_scale"].set(True)
        
        # Store references
        if panel_id == 1:
            self.metric_vars_1 = metric_vars
            self.metric_colors_1 = metric_colors
        else:
            self.metric_vars_2 = metric_vars
            self.metric_colors_2 = metric_colors
        
        # Create checkboxes by category
        row = 0
        for category, metrics in metric_categories.items():
            cat_label = tk.Label(control_frame, text=f"╾ {category} ╼",
                bg=NeonStyle.PANEL_BG, fg=NeonStyle.ACCENT,
                font=('Consolas', 8, 'bold'))
            cat_label.grid(row=row, column=0, columnspan=2, sticky=tk.W, padx=5, pady=2)
            row += 1
            
            for metric in metrics:
                cb = ttk.Checkbutton(control_frame, text=metric, 
                    variable=metric_vars[metric], style='Neon.TCheckbutton',
                    command=lambda p=panel_id: self.on_metric_changed(p))
                cb.grid(row=row, column=0, sticky=tk.W, padx=10, pady=0)
                cb.bind('<Enter>', lambda e, m=metric: self.show_help(e, m))
                cb.bind('<Leave>', self.hide_help)
                
                color_combo = ttk.Combobox(control_frame, 
                    textvariable=metric_colors[metric],
                    values=list(NEON_COLORS.keys()), state='readonly', width=10,
                    font=('Consolas', 7))
                color_combo.grid(row=row, column=1, padx=2, pady=0)
                color_combo.bind('<<ComboboxSelected>>', 
                    lambda e, p=panel_id: self.on_metric_changed(p))
                
                row += 1

        # Plot options
        opt_frame = tk.Frame(control_frame, bg=NeonStyle.PANEL_BG)
        opt_frame.grid(row=row, column=0, columnspan=2, pady=5)
        
        overlay_var = tk.BooleanVar(value=True)
        overlay_cb = ttk.Checkbutton(opt_frame, text="Overlay", 
            variable=overlay_var, style='Neon.TCheckbutton',
            command=lambda p=panel_id: self.on_metric_changed(p))
        overlay_cb.pack(pady=1)
        
        show_grid_var = tk.BooleanVar(value=True)
        grid_cb = ttk.Checkbutton(opt_frame, text="Grid", 
            variable=show_grid_var, style='Neon.TCheckbutton',
            command=lambda p=panel_id: self.on_metric_changed(p))
        grid_cb.pack(pady=1)
        
        if panel_id == 1:
            self.overlay_var_1 = overlay_var
            self.show_grid_var_1 = show_grid_var
        else:
            self.overlay_var_2 = overlay_var
            self.show_grid_var_2 = show_grid_var
        
        # Right: Plot area
        plot_frame = tk.Frame(content_frame, bg=NeonStyle.BG)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        fig = Figure(figsize=(8, 4), facecolor=NeonStyle.BG)
        ax = fig.add_subplot(111, facecolor=NeonStyle.BG)
        ax.tick_params(colors=NeonStyle.TEXT)
        for spine in ax.spines.values():
            spine.set_color(NeonStyle.BORDER)
        
        canvas = FigureCanvasTkAgg(fig, master=plot_frame)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        if panel_id == 1:
            self.fig_1 = fig
            self.ax_1 = ax
            self.canvas_1 = canvas
        else:
            self.fig_2 = fig
            self.ax_2 = ax
            self.canvas_2 = canvas
    
    def toggle_telemetry(self, panel_id):
        """Collapse/expand telemetry controls for a panel"""
        if panel_id == 1:
            if self.telemetry_visible_1:
                self.telemetry_controls_1.pack_forget()
                self.toggle_tel_btn_1.config(text="▶")
                self.telemetry_visible_1 = False
            else:
                self.telemetry_controls_1.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
                self.toggle_tel_btn_1.config(text="◀")
                self.telemetry_visible_1 = True
        else:
            if self.telemetry_visible_2:
                self.telemetry_controls_2.pack_forget()
                self.toggle_tel_btn_2.config(text="▶")
                self.telemetry_visible_2 = False
            else:
                self.telemetry_controls_2.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
                self.toggle_tel_btn_2.config(text="◀")
                self.telemetry_visible_2 = True
    
    def on_metric_changed(self, panel_id):
        """Called when telemetry selection changes - update graph even if not running"""
        if self.current_telemetry_path or (self.testbed and os.path.exists(os.path.join(self.testbed.output_dir, "telemetry.csv"))):
            self.update_single_panel(panel_id)
        else:
            if self.telemetry_visible_2:
                self.telemetry_controls_2.pack_forget()
                self.toggle_tel_btn_2.config(text="▶")
                self.telemetry_visible_2 = False
            else:
                self.telemetry_controls_2.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
                self.toggle_tel_btn_2.config(text="◀")
                self.telemetry_visible_2 = True
    
    def on_metric_changed(self, panel_id):
        """Called when telemetry selection changes - update graph even if not running"""
        if self.current_telemetry_path or (self.testbed and os.path.exists(os.path.join(self.testbed.output_dir, "telemetry.csv"))):
            self.update_single_panel(panel_id)
    
    def update_plot(self):
        """Update both visualization panels"""
        if not self.running or not self.testbed:
            return
            
        try:
            # Update both panels
            self.update_single_panel(1)
            self.update_single_panel(2)
            
        except Exception as e:
            print(f"Plot update error: {e}")
        
        if self.running:
            self.update_job = self.root.after(1000, self.update_plot)
    
    def update_single_panel(self, panel_id):
        """Update a single telemetry panel"""
        # Determine which telemetry file to read
        if self.current_telemetry_path:
            telemetry_path = self.current_telemetry_path
        elif self.testbed:
            telemetry_path = os.path.join(self.testbed.output_dir, "telemetry.csv")
        else:
            return
        
        # Check if file exists
        if not os.path.exists(telemetry_path):
            return
        
        try:
            df = pd.read_csv(telemetry_path)
        except Exception as e:
            print(f"Error reading telemetry: {e}")
            return
        
        # Map GUI metric names to CSV column names
        metric_map = {
            "gen_loss": "gen_loss_mean",
            "avg_reward": "avg_reward",
            "ticks_per_step": "ticks_per_step",
            "seq_len": "seq_len",
            "avg_noise_scale": "avg_noise_scale_mean",
            "noise_global_multiplier": "noise_global_multiplier_mean",
            "kept_frac": "kept_frac",
            "damp_frac": "damp_frac",
            "forward_sec": "forward_sec_mean",
            "retrieval_hit_rate": "retrieval_hit_rate_mean",
            "surprise": "surprise_mean",
            "reward_std": "reward_std_mean",
            "grad_norm": "grad_norm_mean",
            "operation_is_add": "operation_is_add_mean"
        }
        
        # Get panel-specific vars
        if panel_id == 1:
            metric_vars = self.metric_vars_1
            metric_colors = self.metric_colors_1
            overlay_var = self.overlay_var_1
            show_grid_var = self.show_grid_var_1
            ax = self.ax_1
            fig = self.fig_1
            canvas = self.canvas_1
        else:
            metric_vars = self.metric_vars_2
            metric_colors = self.metric_colors_2
            overlay_var = self.overlay_var_2
            show_grid_var = self.show_grid_var_2
            ax = self.ax_2
            fig = self.fig_2
            canvas = self.canvas_2
        
        selected = [m for m in metric_vars if metric_vars[m].get()]
        
        if selected:
            ax.clear()
            ax.set_facecolor(NeonStyle.BG)
            
            if overlay_var.get():
                for metric in selected:
                    col_name = metric_map.get(metric, metric)
                    if col_name in df.columns:
                        color = NEON_COLORS[metric_colors[metric].get()]
                        ax.plot(df["generation"], df[col_name], 
                               label=metric, color=color, linewidth=2, alpha=0.9)
                
                ax.set_xlabel("Generation", color=NeonStyle.TEXT, fontsize=9)
                ax.set_ylabel("Value", color=NeonStyle.TEXT, fontsize=9)
                ax.legend(facecolor=NeonStyle.PANEL_BG, edgecolor=NeonStyle.BORDER,
                         labelcolor=NeonStyle.TEXT, fontsize=8)
            else:
                axes = [ax]
                for i, metric in enumerate(selected):
                    col_name = metric_map.get(metric, metric)
                    if col_name in df.columns:
                        if i > 0:
                            curr_ax = ax.twinx()
                            curr_ax.spines['right'].set_position(('outward', 50 * (i - 1)))
                            curr_ax.set_facecolor(NeonStyle.BG)
                            axes.append(curr_ax)
                        else:
                            curr_ax = ax
                        
                        color = NEON_COLORS[metric_colors[metric].get()]
                        curr_ax.plot(df["generation"], df[col_name], 
                              label=metric, color=color, linewidth=2, alpha=0.9)
                        curr_ax.set_ylabel(metric, color=color, fontsize=8)
                        curr_ax.tick_params(axis='y', labelcolor=color, labelsize=8)
                        for spine in curr_ax.spines.values():
                            spine.set_color(color if i > 0 else NeonStyle.BORDER)
            
            # Determine title from data source
            if self.testbed:
                title = f"Panel {panel_id}: {self.testbed.task.upper()}"
            elif self.current_telemetry_path:
                # Extract task name from path
                task_name = os.path.basename(os.path.dirname(self.current_telemetry_path))
                title = f"Panel {panel_id}: {task_name}"
            else:
                title = f"Panel {panel_id}"
            
            ax.set_title(title, color=NeonStyle.ACCENT, fontsize=10, fontweight='bold')
            
            if show_grid_var.get():
                ax.grid(True, alpha=0.2, color=NeonStyle.BORDER, linestyle=':')
            
            ax.tick_params(colors=NeonStyle.TEXT, labelsize=8)
            fig.tight_layout()
            canvas.draw()
    
    def run_test(self):
        """Start training run"""
        if self.running:
            return
            
        try:
            # Clear any previously loaded telemetry
            self.current_telemetry_path = None
            
            # Build full config including all training parameters
            config = {
                # Model architecture
                "task": self.task_var.get(),
                "n_neurons": int(self.n_neurons_var.get()),
                "input_dim": int(self.input_dim_var.get()),
                "output_dim": int(self.output_dim_var.get()),
                "kv_dim": int(self.kv_dim_var.get()),
                "num_heads": int(self.num_heads_var.get()),
                "history_len": int(self.history_len_var.get()),
                "history_clear_mode": self.history_clear_mode_var.get(),
                "kv_clear_mode": self.kv_clear_mode_var.get(),
                "seed": int(self.seed_var.get()),
                "seq_len": int(self.seq_len_var.get()),
                "ticks_per_step": int(self.ticks_var.get()),
                
                # Training parameters
                "generations": int(self.generations_var.get()),
                "population_size": int(self.population_var.get()),
                "noise_scale": float(self.noise_scale_var.get()),
                "damp_factor": float(self.damp_factor_var.get()),
                "learning_rate": float(self.learning_rate_var.get()),
                "batch_size": int(self.batch_size_var.get()),
                "gradient_recombination": self.gradient_method_var.get(),
                "top_k_frac": float(self.top_k_frac_var.get()),
                "target_loss": float(self.target_loss_var.get()),
                "final_loss": float(self.final_loss_var.get()),
                
                # Adaptive training
                "adaptive_mode": self.adaptive_mode_var.get(),
                "min_ticks": int(self.min_ticks_var.get()),
                "max_seq_len": int(self.max_seq_len_var.get()),
                "seq_len_step": int(self.seq_step_var.get()),
                "checkpoint_freq": int(self.checkpoint_freq_var.get()),
            }
            
            # Build population config from UI
            population_config = {}
            for base_type in self.pop_entries:
                population_config[base_type] = {}
                for magnitude in self.pop_entries[base_type]:
                    population_config[base_type][magnitude] = {}
                    for modifier in self.pop_entries[base_type][magnitude]:
                        try:
                            count = int(self.pop_entries[base_type][magnitude][modifier].get())
                            population_config[base_type][magnitude][modifier] = count
                        except:
                            population_config[base_type][magnitude][modifier] = 0
            
            # Add population_config to config dict for saving
            config["population_config"] = population_config
            
            train_params = {
                "generations": int(self.generations_var.get()),
                "population_size": int(self.population_var.get()),
                "population_config": population_config,  # New parameter
                "noise_scale": float(self.noise_scale_var.get()),
                "damp_factor": float(self.damp_factor_var.get()),
                "learning_rate": float(self.learning_rate_var.get()),
                "batch_size": int(self.batch_size_var.get()),
                "seq_len": int(self.seq_len_var.get()),
                "gradient_recombination": self.gradient_method_var.get(),
                "top_k_frac": float(self.top_k_frac_var.get()),
                "target_loss": float(self.target_loss_var.get()),
                "final_loss": float(self.final_loss_var.get()),
                "ticks_per_step": int(self.ticks_var.get()),
                "min_ticks": int(self.min_ticks_var.get()),
                "max_seq_len": int(self.max_seq_len_var.get()),
                "seq_len_step": int(self.seq_step_var.get()),
                "adaptive_mode": self.adaptive_mode_var.get(),
                "checkpoint_freq": int(self.checkpoint_freq_var.get()),
                "stop_flag": lambda: self.stop_requested,
                "use_fp16": self.use_fp16_var.get(),  # FP16 training mode
            }
            
            self.running = True
            self.stop_requested = False  # Reset stop flag
            self.run_btn.config(state='disabled')
            self.stop_btn.config(state='normal')
            self.status_label.config(text="⚡ Running...", fg=NeonStyle.ACCENT)
            
            # Store current experiment
            self.current_experiment = self.experiment_name_var.get()
            
            # Create testbed with experiment name
            self.testbed = Testbed(config, experiment_name=self.current_experiment)
            
            def train_wrapper():
                try:
                    self.testbed.train_es(**train_params)
                    
                    # Run evaluation if enabled
                    if self.run_eval_var.get():
                        eval_batch = int(self.eval_batch_size_var.get())
                        eval_seq = int(self.eval_seq_len_var.get())
                        eval_ticks_str = self.eval_ticks_var.get().strip()
                        
                        # Parse eval ticks ('auto' or integer)
                        if eval_ticks_str.lower() == 'auto':
                            eval_ticks = None  # Will use final training ticks
                        else:
                            eval_ticks = int(eval_ticks_str)
                        
                        self.root.after(0, lambda: self.status_label.config(
                            text="📊 Evaluating...", fg=NeonStyle.FG))
                        self.testbed.evaluate(eval_batch, eval_seq, ticks_per_step=eval_ticks)
                    
                    self.root.after(0, self.on_training_complete)
                except Exception as e:
                    error_msg = str(e)  # Capture error message before lambda
                    self.root.after(0, lambda msg=error_msg: self.on_training_error(msg))
            
            threading.Thread(target=train_wrapper, daemon=True).start()
            self.update_plot()
            self.update_experiment_status()  # Update test count
            
        except ValueError as e:
            messagebox.showerror("Configuration Error", f"Invalid parameter:\n{e}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start:\n{e}")
    
    def stop_test(self):
        """Stop training run gracefully"""
        self.stop_requested = True  # Signal training to stop after current generation
        self.status_label.config(text="⏸ Stopping...", fg='#FFFF00')
        # Note: don't disable stop button yet - let training thread finish gracefully
    
    def on_training_complete(self):
        """Called when training finishes"""
        self.running = False
        self.stop_requested = False
        if self.update_job:
            self.root.after_cancel(self.update_job)
            self.update_job = None
        self.run_btn.config(state='normal')
        self.stop_btn.config(state='disabled')
        
        # Check if stopped by user or completed naturally
        if hasattr(self, 'testbed') and self.testbed:
            status_msg = "⏹ Stopped" if self.stop_requested else "✓ Complete"
            status_color = '#FF073A' if self.stop_requested else '#39FF14'
            self.status_label.config(text=status_msg, fg=status_color)
            self.update_experiment_status()  # Update test count
            messagebox.showinfo("Complete" if not self.stop_requested else "Stopped", 
                f"Training {'stopped' if self.stop_requested else 'finished'}!\nResults: {self.testbed.output_dir}")
        else:
            self.status_label.config(text="✓ Complete", fg='#39FF14')
        
    def on_training_error(self, error_msg):
        """Called when training encounters an error"""
        self.running = False
        self.stop_requested = False
        if self.update_job:
            self.root.after_cancel(self.update_job)
            self.update_job = None
        self.run_btn.config(state='normal')
        self.stop_btn.config(state='disabled')
        self.status_label.config(text="✗ Error", fg='#FF073A')
        messagebox.showerror("Error", f"Training failed:\n{error_msg}")

if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("1600x1000")
    app = TestbedGUI(root)
    root.mainloop()
