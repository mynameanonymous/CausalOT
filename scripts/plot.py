"""
Script to plot KL-divergence and causal distance for WISDM dataset scenarios.
Usage: python scripts/plot_wisdm_metrics.py --data_path ./data/WISDM
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import svm
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
from sklearn.decomposition import PCA

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.data_model_configs import get_dataset_class
from configs.hparams import get_hparams_class
from dataloader.uni_dataloader import data_generator

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 6)
plt.rcParams['font.size'] = 12


def compute_kl_divergence(src_loader, trg_loader, num_classes=6):
    """
    Compute KL divergence between source and target data distributions.
    We'll compute KL divergence on:
    1. Feature distributions (using histogram approximation)
    2. Label distributions
    """
    
    # Collect all data
    src_data_list = []
    src_labels_list = []
    trg_data_list = []
    trg_labels_list = []
    
    for data, labels, _ in src_loader:
        src_data_list.append(data.numpy())
        src_labels_list.append(labels.numpy())
    
    for data, labels, _ in trg_loader:
        trg_data_list.append(data.numpy())
        trg_labels_list.append(labels.numpy())
    
    src_data = np.concatenate(src_data_list, axis=0)  # Shape: (N, C, T)
    src_labels = np.concatenate(src_labels_list, axis=0)
    trg_data = np.concatenate(trg_data_list, axis=0)
    trg_labels = np.concatenate(trg_labels_list, axis=0)
    
    # 1. KL Divergence on label distributions
    src_label_dist = np.bincount(src_labels, minlength=num_classes) / len(src_labels)
    trg_label_dist = np.bincount(trg_labels, minlength=num_classes) / len(trg_labels)
    
    # Add small epsilon to avoid log(0)
    eps = 1e-10
    src_label_dist = src_label_dist + eps
    trg_label_dist = trg_label_dist + eps
    
    # Normalize
    src_label_dist = src_label_dist / src_label_dist.sum()
    trg_label_dist = trg_label_dist / trg_label_dist.sum()
    
    kl_label = np.sum(src_label_dist * np.log(src_label_dist / trg_label_dist))
    
    # 2. KL Divergence on feature distributions (averaged across channels and time)
    # Flatten spatial-temporal features
    src_features = src_data.reshape(src_data.shape[0], -1)  # (N, C*T)
    trg_features = trg_data.reshape(trg_data.shape[0], -1)
    
    # Compute mean feature histograms
    n_bins = 50
    kl_features = []
    
    for dim in range(min(20, src_features.shape[1])):  # Sample 20 dimensions
        src_hist, bin_edges = np.histogram(src_features[:, dim], bins=n_bins, density=True)
        trg_hist, _ = np.histogram(trg_features[:, dim], bins=bin_edges, density=True)
        
        # Convert to probability distributions
        src_hist = src_hist + eps
        trg_hist = trg_hist + eps
        src_hist = src_hist / src_hist.sum()
        trg_hist = trg_hist / trg_hist.sum()
        
        kl_dim = np.sum(src_hist * np.log(src_hist / trg_hist))
        kl_features.append(kl_dim)
    
    kl_feature_avg = np.mean(kl_features)
    
    # Combined KL divergence (weighted average)
    kl_total = 0.3 * kl_label + 0.7 * kl_feature_avg
    
    return kl_total, kl_label, kl_feature_avg


def compute_granger_graph(X, max_lag=4, pval_threshold=0.05, max_diff=2, pca_dim=64):
    """
    Compute Granger causality adjacency matrix.
    
    Args:
        X: torch tensor shaped (B, D, T) - batch, channels, time
        max_lag: maximum lag for Granger causality test
        pval_threshold: p-value threshold for edge retention
        max_diff: maximum differencing for stationarity
        pca_dim: dimension for PCA reduction if needed
    
    Returns:
        Granger causality graph as torch tensor (D, D)
    """
    device = X.device if isinstance(X, torch.Tensor) else torch.device('cpu')
    
    if isinstance(X, torch.Tensor):
        X = X.detach().cpu().numpy()
    
    # X shape: (B, D, T)
    B, D, T = X.shape
    
    # Average over batch dimension and transpose to (T, D)
    X_avg = X.mean(axis=0).T  # Shape: (T, D)
    
    # Apply PCA if dimension is too large
    if D > pca_dim:
        pca = PCA(n_components=pca_dim)
        X_avg = pca.fit_transform(X_avg)
        D = pca_dim
    
    # Check for stationarity and difference if needed
    X_stationary = X_avg.copy()
    for col in range(D):
        series = X_stationary[:, col]
        diff_count = 0
        
        while diff_count < max_diff:
            try:
                adf_result = adfuller(series, autolag='AIC')
                if adf_result[1] < 0.05:  # Stationary
                    break
            except:
                break
            
            # Difference the series
            series = np.diff(series)
            diff_count += 1
        
        X_stationary[:, col] = series if diff_count > 0 else X_stationary[:, col]
    
    # Ensure all series have the same length after differencing
    min_len = min([len(X_stationary[:, i]) for i in range(D)])
    X_stationary = X_stationary[:min_len, :]
    
    n_obs = X_stationary.shape[0]
    
    # Select optimal lag using BIC
    try:
        model = VAR(X_stationary)
        lag_order_results = model.select_order(maxlags=min(max_lag, n_obs // 10))
        best_p = lag_order_results.bic
    except:
        best_p = min(2, max_lag)
    
    # Compute pairwise Granger causality
    G = np.zeros((D, D))
    
    for i in range(D):
        for j in range(D):
            if i == j:
                continue
            
            try:
                series_i = X_stationary[:, i]
                series_j = X_stationary[:, j]
                data_ij = np.column_stack([series_j, series_i])  # target, predictor
                
                res = grangercausalitytests(data_ij, maxlag=best_p, verbose=False)
                lag_res = res.get(best_p)
                
                if lag_res is not None:
                    p_val = lag_res[0]['ssr_ftest'][1]
                    if p_val < pval_threshold:
                        G[i, j] = 1.0
            except:
                continue
    
    return torch.from_numpy(G).float().to(device)


def compute_transferable_distance(src_features, trg_features):
    """
    Compute transferable distance using SVM-based domain discriminability.
    Lower values indicate more similar (transferable) domains.
    
    Args:
        src_features: numpy array (N_src, D)
        trg_features: numpy array (N_trg, D)
    
    Returns:
        Transferable distance (float)
    """
    clf = svm.LinearSVC(max_iter=1000)
    
    X = np.concatenate([src_features, trg_features])
    y = np.concatenate([
        np.zeros(len(src_features)),
        np.ones(len(trg_features))
    ])
    
    try:
        clf.fit(X, y)
        score = clf.score(X, y)
        # Transform to distance: 0 means not discriminable (very similar)
        # 1 means perfectly discriminable (very different)
        d = 2 * (1 - 2 * score) if score < 0.5 else 2 * (score - 0.5)
    except:
        d = 1.0  # fallback
    
    return d


def compute_causal_distance(src_loader, trg_loader):
    """
    Compute causal distance between source and target domains.
    This combines:
    1. Granger causality graph difference
    2. Transferable distance (domain discriminability)
    """
    
    # Collect batches
    src_data_list = []
    trg_data_list = []
    
    for data, _, _ in src_loader:
        src_data_list.append(data)
        if len(src_data_list) >= 5:  # Limit to first 5 batches for efficiency
            break
    
    for data, _, _ in trg_loader:
        trg_data_list.append(data)
        if len(trg_data_list) >= 5:
            break
    
    src_data = torch.cat(src_data_list, dim=0)  # (N, C, T)
    trg_data = torch.cat(trg_data_list, dim=0)
    
    # 1. Compute Granger causality graphs
    print("  Computing Granger graphs...")
    Gs = compute_granger_graph(src_data, max_lag=4, pca_dim=32)
    Gt = compute_granger_graph(trg_data, max_lag=4, pca_dim=32)
    
    # Graph distance (Frobenius norm)
    graph_distance = torch.norm(Gs - Gt, p='fro').item()
    
    # Normalize by graph size
    graph_distance = graph_distance / (Gs.shape[0] * Gs.shape[1])
    
    # 2. Compute transferable distance on raw features
    # print("  Computing transferable distance...")
    # src_features = src_data.reshape(src_data.shape[0], -1).numpy()
    # trg_features = trg_data.reshape(trg_data.shape[0], -1).numpy()
    
    # # Use PCA for dimension reduction
    # from sklearn.decomposition import PCA
    # pca = PCA(n_components=min(50, src_features.shape[1]))
    # src_features_pca = pca.fit_transform(src_features)
    # trg_features_pca = pca.transform(trg_features)
    
    # transferable_dist = compute_transferable_distance(src_features_pca, trg_features_pca)
    
    # Combined causal distance (weighted sum)
    causal_distance =  graph_distance
    
    return causal_distance, graph_distance


def main(args):
    # Load dataset config
    dataset_configs = get_dataset_class('WISDM')()
    hparams_class = get_hparams_class('WISDM')()
    
    scenarios = dataset_configs.scenarios
    hparams = hparams_class.train_params
    
    print(f"Processing {len(scenarios)} WISDM scenarios...")
    print(f"Scenarios: {scenarios}")
    
    # Storage for results
    kl_divergences = []
    causal_distances = []
    scenario_names = []
    
    # Process each scenario
    for idx, (src_id, trg_id) in enumerate(scenarios):
        print(f"\n[{idx+1}/{len(scenarios)}] Processing scenario: {src_id} -> {trg_id}")
        scenario_name = f"{src_id}→{trg_id}"
        scenario_names.append(scenario_name)
        
        # Initialize with nan values (will be overwritten if successful)
        kl_div = np.nan
        causal_dist = np.nan
        
        try:
            # Load data
            print(f"  Loading data...")
            src_train_loader, _ = data_generator(args.data_path, src_id, dataset_configs, hparams)
            trg_train_loader, _ = data_generator(args.data_path, trg_id, dataset_configs, hparams)
            
            # Compute KL divergence
            print(f"  Computing KL divergence...")
            kl_total, kl_label, kl_feature = compute_kl_divergence(
                src_train_loader, trg_train_loader, 
                num_classes=dataset_configs.num_classes
            )
            kl_div = kl_total  # Store temporarily
            print(f"  KL divergence: {kl_total:.4f} (label: {kl_label:.4f}, feature: {kl_feature:.4f})")
            
            # Compute causal distance
            print(f"  Computing causal distance...")
            causal_dist_val, graph_dist = compute_causal_distance(
                src_train_loader, trg_train_loader
            )
            causal_dist = causal_dist_val  # Store temporarily
            print(f"  Causal distance: {causal_dist:.4f} (graph: {graph_dist:.4f}")
            
        except Exception as e:
            print(f"  Error processing scenario {src_id} -> {trg_id}: {e}")
            import traceback
            traceback.print_exc()
        
        # Always append the results (nan if failed)
        kl_divergences.append(kl_div)
        causal_distances.append(causal_dist)
    
    # Verify lengths match
    assert len(scenario_names) == len(kl_divergences) == len(causal_distances), \
        f"Length mismatch: {len(scenario_names)} scenarios, {len(kl_divergences)} KL values, {len(causal_distances)} causal values"
    
    # Create plots
    print("\n" + "="*50)
    print("Creating plots...")
    print("="*50)
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    
    # Plot 1: KL Divergence
    ax1 = axes[0]
    x_pos = np.arange(len(scenario_names)) * 0.2
    colors_kl = plt.cm.Reds(np.linspace(0.4, 0.9, len(scenario_names)))
    
    bars1 = ax1.bar(x_pos, kl_divergences, color=colors_kl, edgecolor='black', linewidth=0.2 , width=0.1)
    ax1.set_xlabel('Domain Pair (Source → Target)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('KL Divergence', fontsize=14, fontweight='bold')
    ax1.set_title('KL Divergence Between Source and Target Domains\n(WISDM Dataset)', 
                  fontsize=16, fontweight='bold', pad=20)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(scenario_names, rotation=60, ha='right' , fontweight='bold')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.tick_params(axis='y', labelsize=12)
    for label in ax1.get_yticklabels():
        label.set_fontweight('bold')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars1, kl_divergences)):
        if not np.isnan(val):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.3f}',
                    ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    # Plot 2: Causal Distance
    ax2 = axes[1]
    colors_causal = plt.cm.Blues(np.linspace(0.4, 0.9, len(scenario_names)))
    
    bars2 = ax2.bar(x_pos, causal_distances, color=colors_causal, edgecolor='black', linewidth=0.2 ,width=0.1)
    ax2.set_xlabel('Domain Pair (Source → Target)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Causal Distance', fontsize=14, fontweight='bold')
    ax2.set_title('Causal Distance Between Source and Target Domains\n(WISDM Dataset)', 
                  fontsize=16, fontweight='bold', pad=20)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(scenario_names, rotation=60, ha='right' , fontweight='bold')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')

    ax2.tick_params(axis='y', labelsize=12)
    for label in ax2.get_yticklabels():
        label.set_fontweight('bold')
        
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars2, causal_distances)):
        if not np.isnan(val):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.3f}',
                    ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    # Save figure
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'wisdm_domain_metrics.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to: {output_path}")
    
    # Save numerical results
    results_path = os.path.join(output_dir, 'wisdm_domain_metrics.txt')
    with open(results_path, 'w') as f:
        f.write("WISDM Domain Adaptation Metrics\n")
        f.write("="*60 + "\n\n")
        f.write(f"{'Scenario':<15} {'KL Divergence':<20} {'Causal Distance':<20}\n")
        f.write("-"*60 + "\n")
        for name, kl, causal in zip(scenario_names, kl_divergences, causal_distances):
            kl_str = f"{kl:.6f}" if not np.isnan(kl) else "FAILED"
            causal_str = f"{causal:.6f}" if not np.isnan(causal) else "FAILED"
            f.write(f"{name:<15} {kl_str:<20} {causal_str:<20}\n")
        f.write("\n" + "="*60 + "\n")
        f.write(f"Average KL Divergence:  {np.nanmean(kl_divergences):.6f}\n")
        f.write(f"Average Causal Distance: {np.nanmean(causal_distances):.6f}\n")
    
    print(f"Results saved to: {results_path}")
    
    # Display summary statistics
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    print(f"Average KL Divergence:    {np.nanmean(kl_divergences):.6f} ± {np.nanstd(kl_divergences):.6f}")
    print(f"Average Causal Distance:  {np.nanmean(causal_distances):.6f} ± {np.nanstd(causal_distances):.6f}")
    
    # Only show min/max if we have valid values
    if not np.all(np.isnan(kl_divergences)):
        print(f"Min KL Divergence:        {np.nanmin(kl_divergences):.6f} ({scenario_names[np.nanargmin(kl_divergences)]})")
        print(f"Max KL Divergence:        {np.nanmax(kl_divergences):.6f} ({scenario_names[np.nanargmax(kl_divergences)]})")
    
    if not np.all(np.isnan(causal_distances)):
        print(f"Min Causal Distance:      {np.nanmin(causal_distances):.6f} ({scenario_names[np.nanargmin(causal_distances)]})")
        print(f"Max Causal Distance:      {np.nanmax(causal_distances):.6f} ({scenario_names[np.nanargmax(causal_distances)]})")
    
    print("="*60)
    
    if not args.no_display:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot KL-divergence and causal distance for WISDM scenarios')
    parser.add_argument('--data_path', type=str, default='./data/WISDM',
                        help='Path to WISDM dataset')
    parser.add_argument('--output_dir', type=str, default='./plots',
                        help='Directory to save output plots')
    parser.add_argument('--no_display', action='store_true',
                        help='Do not display plots (only save)')
    
    args = parser.parse_args()
    main(args)