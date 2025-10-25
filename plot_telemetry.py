"""
Telemetry Plotting Utility for ESA
Visualizes training metrics from telemetry.csv generated during ESA training.
Claude Sonnet 4.5 wrote this code.
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def load_telemetry(csv_path="telemetry.csv"):
    """Load telemetry data from CSV file."""
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"Telemetry file not found: {csv_path}")
    return pd.read_csv(csv_path)


def plot_training_loss(df, save_path=None):
    """Plot training loss over generations."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if 'gen_loss_mean' in df.columns and 'generation' in df.columns:
        ax.plot(df['generation'], df['gen_loss_mean'], label='Mean Loss', linewidth=2)
        if 'gen_loss_min' in df.columns and 'gen_loss_max' in df.columns:
            ax.fill_between(df['generation'], df['gen_loss_min'], df['gen_loss_max'], 
                          alpha=0.3, label='Min-Max Range')
    
    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training Loss Over Generations', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_noise_dynamics(df, save_path=None):
    """Plot noise-related metrics over training."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Average noise scale
    if 'avg_noise_scale_mean' in df.columns:
        axes[0, 0].plot(df['generation'], df['avg_noise_scale_mean'], linewidth=2)
        if 'avg_noise_scale_min' in df.columns and 'avg_noise_scale_max' in df.columns:
            axes[0, 0].fill_between(df['generation'], df['avg_noise_scale_min'], 
                                   df['avg_noise_scale_max'], alpha=0.3)
        axes[0, 0].set_title('Average Noise Scale', fontweight='bold')
        axes[0, 0].set_xlabel('Generation')
        axes[0, 0].set_ylabel('Noise Scale')
        axes[0, 0].grid(True, alpha=0.3)
    
    # Noise global multiplier
    if 'noise_global_multiplier_mean' in df.columns:
        axes[0, 1].plot(df['generation'], df['noise_global_multiplier_mean'], 
                       linewidth=2, color='orange')
        axes[0, 1].axhline(y=1.0, color='red', linestyle='--', alpha=0.5, label='Neutral')
        axes[0, 1].set_title('Noise Global Multiplier', fontweight='bold')
        axes[0, 1].set_xlabel('Generation')
        axes[0, 1].set_ylabel('Multiplier')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # Damp fraction
    if 'damp_frac' in df.columns:
        axes[1, 0].plot(df['generation'], df['damp_frac'], linewidth=2, color='green')
        axes[1, 0].set_title('Direction Change Fraction', fontweight='bold')
        axes[1, 0].set_xlabel('Generation')
        axes[1, 0].set_ylabel('Damp Fraction')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Kept fraction
    if 'kept_frac' in df.columns:
        axes[1, 1].plot(df['generation'], df['kept_frac'], linewidth=2, color='purple')
        axes[1, 1].set_title('Parameter Update Retention', fontweight='bold')
        axes[1, 1].set_xlabel('Generation')
        axes[1, 1].set_ylabel('Kept Fraction')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_performance_metrics(df, save_path=None):
    """Plot forward pass timing and other performance metrics."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Forward pass timing
    if 'forward_sec_mean' in df.columns:
        axes[0].plot(df['generation'], df['forward_sec_mean'] * 1000, linewidth=2)
        if 'forward_sec_min' in df.columns and 'forward_sec_max' in df.columns:
            axes[0].fill_between(df['generation'], df['forward_sec_min'] * 1000, 
                                df['forward_sec_max'] * 1000, alpha=0.3)
        axes[0].set_title('Forward Pass Time', fontweight='bold')
        axes[0].set_xlabel('Generation')
        axes[0].set_ylabel('Time (ms)')
        axes[0].grid(True, alpha=0.3)
    
    # Average reward
    if 'avg_reward' in df.columns:
        axes[1].plot(df['generation'], df['avg_reward'], linewidth=2, color='red')
        axes[1].set_title('Average Reward (Negative Loss)', fontweight='bold')
        axes[1].set_xlabel('Generation')
        axes[1].set_ylabel('Reward')
        axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_noise_percentiles(df, save_path=None):
    """Plot noise distribution percentiles."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if all(col in df.columns for col in ['noise_p10', 'noise_p50', 'noise_p90']):
        ax.plot(df['generation'], df['noise_p10'], label='P10', linewidth=2, alpha=0.7)
        ax.plot(df['generation'], df['noise_p50'], label='P50 (Median)', linewidth=2)
        ax.plot(df['generation'], df['noise_p90'], label='P90', linewidth=2, alpha=0.7)
        ax.fill_between(df['generation'], df['noise_p10'], df['noise_p90'], alpha=0.2)
        
        ax.set_xlabel('Generation', fontsize=12)
        ax.set_ylabel('Noise Scale', fontsize=12)
        ax.set_title('Noise Scale Distribution (Percentiles)', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_surprise(df, save_path=None):
    """Plot surprise metric if available."""
    if 'surprise_mean' in df.columns:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(df['generation'], df['surprise_mean'], linewidth=2, color='teal')
        if 'surprise_min' in df.columns and 'surprise_max' in df.columns:
            ax.fill_between(df['generation'], df['surprise_min'], df['surprise_max'], 
                          alpha=0.3)
        
        ax.set_xlabel('Generation', fontsize=12)
        ax.set_ylabel('Surprise', fontsize=12)
        ax.set_title('Surprise Metric Over Training', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


def plot_all(csv_path="telemetry.csv", save_dir=None):
    """Generate all plots from telemetry data."""
    df = load_telemetry(csv_path)
    
    print(f"Loaded telemetry with {len(df)} generations")
    print(f"Columns available: {', '.join(df.columns)}")
    print()
    
    # Generate all plots
    print("Generating training loss plot...")
    plot_training_loss(df, save_path=f"{save_dir}/training_loss.png" if save_dir else None)
    
    print("Generating noise dynamics plots...")
    plot_noise_dynamics(df, save_path=f"{save_dir}/noise_dynamics.png" if save_dir else None)
    
    print("Generating performance metrics plots...")
    plot_performance_metrics(df, save_path=f"{save_dir}/performance.png" if save_dir else None)
    
    print("Generating noise percentiles plot...")
    plot_noise_percentiles(df, save_path=f"{save_dir}/noise_percentiles.png" if save_dir else None)
    
    print("Generating surprise plot...")
    plot_surprise(df, save_path=f"{save_dir}/surprise.png" if save_dir else None)
    
    print("\nAll plots generated successfully!")


def summary_stats(csv_path="telemetry.csv"):
    """Print summary statistics from telemetry."""
    df = load_telemetry(csv_path)
    
    print("=" * 60)
    print("TELEMETRY SUMMARY")
    print("=" * 60)
    print(f"Total generations: {len(df)}")
    print()
    
    if 'gen_loss_mean' in df.columns:
        print("Loss Statistics:")
        print(f"  Initial loss: {df['gen_loss_mean'].iloc[0]:.6f}")
        print(f"  Final loss:   {df['gen_loss_mean'].iloc[-1]:.6f}")
        print(f"  Best loss:    {df['gen_loss_mean'].min():.6f}")
        print(f"  Improvement:  {((df['gen_loss_mean'].iloc[0] - df['gen_loss_mean'].iloc[-1]) / df['gen_loss_mean'].iloc[0] * 100):.2f}%")
        print()
    
    if 'forward_sec_mean' in df.columns:
        print("Forward Pass Time:")
        print(f"  Mean: {df['forward_sec_mean'].mean() * 1000:.2f} ms")
        print(f"  Min:  {df['forward_sec_mean'].min() * 1000:.2f} ms")
        print(f"  Max:  {df['forward_sec_mean'].max() * 1000:.2f} ms")
        print()
    
    if 'avg_noise_scale_mean' in df.columns:
        print("Noise Scale:")
        print(f"  Initial: {df['avg_noise_scale_mean'].iloc[0]:.6f}")
        print(f"  Final:   {df['avg_noise_scale_mean'].iloc[-1]:.6f}")
        print()
    
    if 'kept_frac' in df.columns and 'damp_frac' in df.columns:
        print("ES Dynamics:")
        print(f"  Avg kept fraction: {df['kept_frac'].mean():.4f}")
        print(f"  Avg damp fraction: {df['damp_frac'].mean():.4f}")
        print()
    
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Plot ESA telemetry data")
    parser.add_argument("--csv", default="telemetry.csv", help="Path to telemetry CSV file")
    parser.add_argument("--save-dir", default=None, help="Directory to save plots (optional)")
    parser.add_argument("--summary", action="store_true", help="Print summary statistics only")
    
    args = parser.parse_args()
    
    if args.save_dir:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    
    if args.summary:
        summary_stats(args.csv)
    else:
        summary_stats(args.csv)
        print()
        plot_all(args.csv, args.save_dir)
