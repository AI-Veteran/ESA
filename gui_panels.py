# gui_panels.py
"""Panel building functions for ESA testbed GUI.

This module contains the panel construction logic extracted from testbed_gui_v3.py
to improve maintainability and reduce file size.
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import os
import json
import glob
from datetime import datetime


# Neon color palette and style class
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


def create_neon_frame(parent, text):
    """Create a styled frame with neon theme.
    
    Args:
        parent: Parent widget
        text: Frame title text
        
    Returns:
        ttk.LabelFrame with neon styling
    """
    frame = ttk.LabelFrame(parent, text=text, style='Neon.TLabelframe')
    frame.pack(padx=5, pady=3, fill=tk.X)
    return frame


def create_entry_row(parent, label_text, default_value, row, help_key, gui_obj, return_widget=False):
    """Create a label-entry row with help binding.
    
    Args:
        parent: Parent frame
        label_text: Label text
        default_value: Default entry value
        row: Grid row number
        help_key: Key for context help
        gui_obj: GUI object (for show_help/hide_help callbacks)
        return_widget: If True, return (var, widget) tuple
        
    Returns:
        tk.StringVar or (tk.StringVar, tk.Entry) if return_widget=True
    """
    lbl = ttk.Label(parent, text=label_text, style='Neon.TLabel')
    lbl.grid(row=row, column=0, sticky=tk.W, padx=5, pady=1)
    lbl.bind('<Enter>', lambda e: gui_obj.show_help(e, help_key))
    lbl.bind('<Leave>', gui_obj.hide_help)
    
    var = tk.StringVar(value=default_value)
    entry = ttk.Entry(parent, textvariable=var, width=12)
    entry.grid(row=row, column=1, padx=5, pady=1)
    entry.bind('<Enter>', lambda e: gui_obj.show_help(e, help_key))
    entry.bind('<Leave>', gui_obj.hide_help)
    
    if return_widget:
        return var, entry
    return var


def build_experiment_management(parent, gui_obj):
    """Build experiment management panel.
    
    Args:
        parent: Parent frame
        gui_obj: Main GUI object with attributes and methods
    """
    frame = create_neon_frame(parent, "🔬 Experiment")
    
    # Experiment name with dropdown for existing experiments
    lbl = ttk.Label(frame, text="Experiment:", style='Neon.TLabel')
    lbl.grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
    
    gui_obj.experiment_name_var = tk.StringVar(value=f"Experiment_{datetime.now().strftime('%Y%m%d')}")
    experiment_combo = ttk.Combobox(frame, textvariable=gui_obj.experiment_name_var, 
        width=23, font=('Consolas', 8))
    experiment_combo.grid(row=0, column=1, padx=5, pady=2, sticky=tk.EW)
    experiment_combo.bind('<<ComboboxSelected>>', lambda e: gui_obj.load_experiment())
    gui_obj.experiment_combo = experiment_combo
    
    # Populate with existing experiments
    gui_obj.refresh_experiments()
    
    # New/Load buttons
    btn_frame1 = tk.Frame(frame, bg=NeonStyle.PANEL_BG)
    btn_frame1.grid(row=0, column=2, pady=2, padx=2)
    
    new_btn = tk.Button(btn_frame1, text="📝", 
        command=gui_obj.new_experiment,
        bg='#39FF14', fg=NeonStyle.BG, font=('Consolas', 8, 'bold'),
        width=2, cursor='hand2')
    new_btn.pack(side=tk.LEFT, padx=1)
    new_btn.bind('<Enter>', lambda e: gui_obj.show_help(e, 'new_experiment'))
    new_btn.bind('<Leave>', gui_obj.hide_help)
    
    load_btn = tk.Button(btn_frame1, text="📂", 
        command=gui_obj.load_experiment,
        bg=NeonStyle.FG, fg=NeonStyle.BG, font=('Consolas', 8, 'bold'),
        width=2, cursor='hand2')
    load_btn.pack(side=tk.LEFT, padx=1)
    load_btn.bind('<Enter>', lambda e: gui_obj.show_help(e, 'load_experiment'))
    load_btn.bind('<Leave>', gui_obj.hide_help)
    
    # Action buttons
    btn_frame2 = tk.Frame(frame, bg=NeonStyle.PANEL_BG)
    btn_frame2.grid(row=1, column=0, columnspan=3, pady=2)
    
    view_btn = tk.Button(btn_frame2, text="📊 View", command=gui_obj.open_experiment_viewer,
        bg=NeonStyle.ACCENT, fg=NeonStyle.BG, font=('Consolas', 8, 'bold'),
        cursor='hand2')
    view_btn.pack(side=tk.LEFT, padx=2)
    
    notes_btn = tk.Button(btn_frame2, text="📝 Notes", command=gui_obj.open_notes_editor,
        bg=NeonStyle.FG, fg=NeonStyle.BG, font=('Consolas', 8, 'bold'),
        cursor='hand2')
    notes_btn.pack(side=tk.LEFT, padx=2)
    
    report_btn = tk.Button(btn_frame2, text="📄 Report", command=gui_obj.generate_report,
        bg='#39FF14', fg=NeonStyle.BG, font=('Consolas', 8, 'bold'),
        cursor='hand2')
    report_btn.pack(side=tk.LEFT, padx=2)
    
    frame.columnconfigure(1, weight=1)


def build_history_management(parent, gui_obj):
    """Build test history management panel.
    
    Args:
        parent: Parent frame
        gui_obj: Main GUI object
    """
    frame = create_neon_frame(parent, "📁 Test History")
    
    # Refresh button
    refresh_btn = tk.Button(frame, text="🔄", command=gui_obj.refresh_history,
        bg=NeonStyle.BORDER, fg=NeonStyle.BG, font=('Consolas', 8, 'bold'),
        width=3, cursor='hand2')
    refresh_btn.grid(row=0, column=0, padx=5, pady=2, sticky=tk.W)
    
    # History dropdown
    gui_obj.history_var = tk.StringVar()
    gui_obj.history_combo = ttk.Combobox(frame, textvariable=gui_obj.history_var,
        values=[], state='readonly', width=30, font=('Consolas', 7))
    gui_obj.history_combo.grid(row=0, column=1, padx=5, pady=2, sticky=tk.EW)
    gui_obj.history_combo.bind('<<ComboboxSelected>>', gui_obj.on_history_selected)
    
    # Load and View buttons
    btn_frame = tk.Frame(frame, bg=NeonStyle.PANEL_BG)
    btn_frame.grid(row=1, column=0, columnspan=2, pady=2)
    
    load_btn = tk.Button(btn_frame, text="Load Config", command=gui_obj.load_config,
        bg=NeonStyle.FG, fg=NeonStyle.BG, font=('Consolas', 8, 'bold'),
        cursor='hand2')
    load_btn.pack(side=tk.LEFT, padx=2)
    
    view_btn = tk.Button(btn_frame, text="View Data", command=gui_obj.view_history,
        bg=NeonStyle.ACCENT, fg=NeonStyle.BG, font=('Consolas', 8, 'bold'),
        cursor='hand2')
    view_btn.pack(side=tk.LEFT, padx=2)
    
    frame.columnconfigure(1, weight=1)
    gui_obj.refresh_history()


def build_model_config(parent, gui_obj):
    """Build model architecture configuration panel.
    
    Args:
        parent: Parent frame
        gui_obj: Main GUI object
    """
    frame = create_neon_frame(parent, "🧠 Model Architecture")
    
    gui_obj.n_neurons_var = create_entry_row(frame, "Neurons:", "64", 0, "n_neurons", gui_obj)
    gui_obj.input_dim_var, gui_obj.input_dim_entry = create_entry_row(frame, "Input Dim:", "1", 1, "input_dim", gui_obj, return_widget=True)
    gui_obj.output_dim_var, gui_obj.output_dim_entry = create_entry_row(frame, "Output Dim:", "1", 2, "output_dim", gui_obj, return_widget=True)
    
    ttk.Label(frame, text="─── Attention ───", style='Neon.TLabel',
             foreground=NeonStyle.ACCENT).grid(row=3, column=0, columnspan=2, pady=3)
    gui_obj.kv_dim_var = create_entry_row(frame, "KV Dim:", "16", 4, "kv_dim", gui_obj)
    gui_obj.num_heads_var = create_entry_row(frame, "Num Heads:", "4", 5, "num_heads", gui_obj)
    
    ttk.Label(frame, text="─── Plasticity ───", style='Neon.TLabel',
             foreground=NeonStyle.ACCENT).grid(row=6, column=0, columnspan=2, pady=3)
    gui_obj.history_len_var = create_entry_row(frame, "History Len:", "5", 7, "history_len", gui_obj)
    
    # History clearing mode
    lbl = ttk.Label(frame, text="History Clear:", style='Neon.TLabel')
    lbl.grid(row=8, column=0, sticky=tk.W, padx=5, pady=1)
    lbl.bind('<Enter>', lambda e: gui_obj.show_help(e, "history_clear_mode"))
    lbl.bind('<Leave>', gui_obj.hide_help)
    
    gui_obj.history_clear_mode_var = tk.StringVar(value="per_sequence")
    hist_combo = ttk.Combobox(frame, textvariable=gui_obj.history_clear_mode_var,
        values=["never", "per_sequence", "per_batch", "per_generation", "every_n"],
        state='readonly', width=12)
    hist_combo.grid(row=8, column=1, padx=5, pady=1)
    hist_combo.bind('<Enter>', lambda e: gui_obj.show_help(e, "history_clear_mode"))
    hist_combo.bind('<Leave>', gui_obj.hide_help)
    
    # KV cache clearing mode
    lbl = ttk.Label(frame, text="KV Clear:", style='Neon.TLabel')
    lbl.grid(row=9, column=0, sticky=tk.W, padx=5, pady=1)
    lbl.bind('<Enter>', lambda e: gui_obj.show_help(e, "kv_clear_mode"))
    lbl.bind('<Leave>', gui_obj.hide_help)
    
    gui_obj.kv_clear_mode_var = tk.StringVar(value="per_sequence")
    kv_combo = ttk.Combobox(frame, textvariable=gui_obj.kv_clear_mode_var,
        values=["never", "per_timestep", "per_sequence", "per_batch", "per_generation", "every_n"],
        state='readonly', width=12)
    kv_combo.grid(row=9, column=1, padx=5, pady=1)
    kv_combo.bind('<Enter>', lambda e: gui_obj.show_help(e, "kv_clear_mode"))
    kv_combo.bind('<Leave>', gui_obj.hide_help)
    
    gui_obj.seed_var = create_entry_row(frame, "Seed:", "42", 10, "seed", gui_obj)


def build_training_config(parent, gui_obj):
    """Build training parameters configuration panel.
    
    Args:
        parent: Parent frame
        gui_obj: Main GUI object
    """
    frame = create_neon_frame(parent, "⚙️ Training Parameters")
    
    # Task selection
    lbl = ttk.Label(frame, text="Task:", style='Neon.TLabel')
    lbl.grid(row=0, column=0, sticky=tk.W, padx=5, pady=1)
    lbl.bind('<Enter>', lambda e: gui_obj.show_help(e, "task"))
    lbl.bind('<Leave>', gui_obj.hide_help)
    
    gui_obj.task_var = tk.StringVar(value="parity")
    task_combo = ttk.Combobox(frame, textvariable=gui_obj.task_var, 
        values=["parity", "binary_decoding", "binary_arithmetic"],
        state='readonly', width=10)
    task_combo.grid(row=0, column=1, padx=5, pady=1)
    task_combo.bind('<Enter>', lambda e: gui_obj.show_help(e, "task"))
    task_combo.bind('<Leave>', gui_obj.hide_help)
    task_combo.bind('<<ComboboxSelected>>', lambda e: gui_obj.on_task_changed())
    
    gui_obj.generations_var = create_entry_row(frame, "Generations:", "5000", 1, "generations", gui_obj)
    gui_obj.population_var = create_entry_row(frame, "Population:", "720", 2, "population", gui_obj)
    gui_obj.batch_size_var = create_entry_row(frame, "Batch Size:", "8", 3, "batch_size", gui_obj)
    gui_obj.seq_len_var, gui_obj.seq_len_entry = create_entry_row(frame, "Seq Length:", "4", 4, "seq_len", gui_obj, return_widget=True)
    # Add trace to seq_len for tasks that depend on it
    gui_obj.seq_len_var.trace_add('write', lambda *args: gui_obj.on_seq_len_changed())
    gui_obj.ticks_var = create_entry_row(frame, "Ticks/Step:", "8", 5, "ticks_per_step", gui_obj)
        
    ttk.Label(frame, text="─── ES Dynamics ───", style='Neon.TLabel',
             foreground=NeonStyle.ACCENT).grid(row=6, column=0, columnspan=2, pady=3)
    gui_obj.noise_scale_var = create_entry_row(frame, "Noise Scale:", "0.05", 7, "noise_scale", gui_obj)
    gui_obj.damp_factor_var = create_entry_row(frame, "Damp Factor:", "0.95", 8, "damp_factor", gui_obj)
    gui_obj.learning_rate_var = create_entry_row(frame, "Learn Rate:", "0.03", 9, "learning_rate", gui_obj)
    
    # Gradient Recombination Method
    lbl = ttk.Label(frame, text="Gradient Method:", style='Neon.TLabel')
    lbl.grid(row=10, column=0, sticky=tk.W, padx=5, pady=1)
    lbl.bind('<Enter>', lambda e: gui_obj.show_help(e, "gradient_method"))
    lbl.bind('<Leave>', gui_obj.hide_help)
    
    gui_obj.gradient_method_var = tk.StringVar(value="standard")
    method_combo = ttk.Combobox(frame, textvariable=gui_obj.gradient_method_var,
        values=["standard", "top_k", "per_param_credit", "noise_pattern"],
        state='readonly', width=10)
    method_combo.grid(row=10, column=1, padx=5, pady=1)
    method_combo.bind('<Enter>', lambda e: gui_obj.show_help(e, "gradient_method"))
    method_combo.bind('<Leave>', gui_obj.hide_help)
    method_combo.bind('<<ComboboxSelected>>', lambda e: gui_obj.on_gradient_method_changed())
    
    # Top-K fraction (only visible for top_k method)
    gui_obj.top_k_frac_var = create_entry_row(frame, "Top-K Frac:", "0.5", 11, "top_k_frac", gui_obj)
    
    ttk.Label(frame, text="─── Loss Thresholds ───", style='Neon.TLabel',
             foreground=NeonStyle.ACCENT).grid(row=12, column=0, columnspan=2, pady=3)
    gui_obj.target_loss_var = create_entry_row(frame, "Adaptive Loss:", "0.01", 13, "target_loss", gui_obj)
    gui_obj.final_loss_var = create_entry_row(frame, "Final Loss:", "0.005", 14, "final_loss", gui_obj)


def build_adaptive_config(parent, gui_obj):
    """Build adaptive training configuration panel.
    
    Args:
        parent: Parent frame
        gui_obj: Main GUI object
    """
    frame = create_neon_frame(parent, "🎯 Adaptive Training")
    
    lbl = ttk.Label(frame, text="On Target:", style='Neon.TLabel')
    lbl.grid(row=0, column=0, sticky=tk.W, padx=5, pady=1)
    lbl.bind('<Enter>', lambda e: gui_obj.show_help(e, "adaptive_mode"))
    lbl.bind('<Leave>', gui_obj.hide_help)
    
    gui_obj.adaptive_mode_var = tk.StringVar(value="reduce_ticks")
    mode_combo = ttk.Combobox(frame, textvariable=gui_obj.adaptive_mode_var,
        values=["reduce_ticks", "increase_seq_len", "stop_training", "none"],
        state='readonly', width=10)
    mode_combo.grid(row=0, column=1, padx=5, pady=1)
    mode_combo.bind('<Enter>', lambda e: gui_obj.show_help(e, "adaptive_mode"))
    mode_combo.bind('<Leave>', gui_obj.hide_help)
    
    gui_obj.min_ticks_var = create_entry_row(frame, "Min Ticks:", "2", 1, "min_ticks", gui_obj)
    gui_obj.max_seq_len_var = create_entry_row(frame, "Max Seq Len:", "16", 2, "max_seq_len", gui_obj)
    gui_obj.seq_step_var = create_entry_row(frame, "Seq Step:", "1", 3, "seq_step", gui_obj)
    gui_obj.checkpoint_freq_var = create_entry_row(frame, "Checkpoint:", "10", 4, "checkpoint_freq", gui_obj)
    
    # FP16 toggle
    lbl = ttk.Label(frame, text="Use FP16:", style='Neon.TLabel')
    lbl.grid(row=5, column=0, sticky=tk.W, padx=5, pady=1)
    lbl.bind('<Enter>', lambda e: gui_obj.show_help(e, "use_fp16"))
    lbl.bind('<Leave>', gui_obj.hide_help)
    
    gui_obj.use_fp16_var = tk.BooleanVar(value=False)
    fp16_check = ttk.Checkbutton(frame, variable=gui_obj.use_fp16_var, style='Neon.TCheckbutton')
    fp16_check.grid(row=5, column=1, padx=5, pady=1, sticky=tk.W)
    fp16_check.bind('<Enter>', lambda e: gui_obj.show_help(e, "use_fp16"))
    fp16_check.bind('<Leave>', gui_obj.hide_help)
