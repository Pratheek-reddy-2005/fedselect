"""
Utility functions for metrics logging, plotting, and saving results.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm


def save_metrics(metrics: dict, filepath: str):
    """Save metrics dict to JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    serializable = {}
    for k, v in metrics.items():
        if isinstance(v, list):
            serializable[k] = [
                x.tolist() if isinstance(x, np.ndarray) else x for x in v
            ]
        else:
            serializable[k] = v
    with open(filepath, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"Metrics saved to {filepath}")


def load_metrics(filepath: str) -> dict:
    """Load metrics from JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)


def plot_accuracy_vs_rounds(
    metrics_dict: dict,
    title: str = "Global Accuracy vs Communication Rounds",
    save_path: str = None,
):
    """
    Plot accuracy vs rounds for multiple methods.

    Args:
        metrics_dict: {method_name: metrics} where metrics has "rounds" and "global_accuracy"
        title: Plot title
        save_path: Path to save the plot
    """
    plt.figure(figsize=(10, 6), dpi=300)

    colors = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0"]
    for i, (method, metrics) in enumerate(metrics_dict.items()):
        rounds = metrics["rounds"]
        accuracy = [a * 100 for a in metrics["global_accuracy"]]
        color = colors[i % len(colors)]
        plt.plot(rounds, accuracy, label=method, linewidth=2, color=color)

    plt.xlabel("Communication Round", fontsize=13)
    plt.ylabel("Global Test Accuracy (%)", fontsize=13)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    plt.close()


def plot_loss_vs_rounds(
    metrics_dict: dict,
    title: str = "Global Loss vs Communication Rounds",
    save_path: str = None,
):
    """Plot loss vs rounds for multiple methods."""
    plt.figure(figsize=(10, 6), dpi=300)

    colors = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0"]
    for i, (method, metrics) in enumerate(metrics_dict.items()):
        rounds = metrics["rounds"]
        loss = metrics["global_loss"]
        color = colors[i % len(colors)]
        plt.plot(rounds, loss, label=method, linewidth=2, color=color)

    plt.xlabel("Communication Round", fontsize=13)
    plt.ylabel("Global Test Loss", fontsize=13)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    plt.close()


def plot_per_client_accuracy(
    metrics_dict: dict,
    title: str = "Per-Client Personalized Accuracy",
    save_path: str = None,
):
    """Box plot of final per-client accuracies for multiple methods."""
    plt.figure(figsize=(10, 6), dpi=300)

    data = []
    labels = []
    for method, metrics in metrics_dict.items():
        if metrics["per_client_accuracy"]:
            final_per_client = metrics["per_client_accuracy"][-1]
            data.append([a * 100 for a in final_per_client])
            labels.append(method)

    if data:
        bp = plt.boxplot(data, labels=labels, patch_artist=True)
        colors = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0"]
        for i, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(colors[i % len(colors)])
            patch.set_alpha(0.7)

    plt.ylabel("Per-Client Test Accuracy (%)", fontsize=13)
    plt.title(title, fontsize=14)
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    plt.close()


def create_results_table(
    all_metrics: dict,
    dataset: str,
    num_clients: int,
    num_rounds: int,
    alpha: float,
    save_path: str = None,
) -> pd.DataFrame:
    """
    Create a standardized results table.

    Args:
        all_metrics: {method_name: metrics_dict}
        dataset, num_clients, num_rounds, alpha: experiment config
    """
    rows = []
    for method, metrics in all_metrics.items():
        final_acc = metrics["global_accuracy"][-1] * 100 if metrics["global_accuracy"] else 0
        final_loss = metrics["global_loss"][-1] if metrics["global_loss"] else 0

        # Convergence round (first round where accuracy > 80%)
        conv_round = "N/A"
        for r, acc in zip(metrics["rounds"], metrics["global_accuracy"]):
            if acc >= 0.80:
                conv_round = r
                break

        # Per-client accuracy stats (global test)
        if metrics["per_client_accuracy"]:
            final_per_client = metrics["per_client_accuracy"][-1]
            mean_pc = np.mean(final_per_client) * 100
            std_pc = np.std(final_per_client) * 100
            per_client_str = f"{mean_pc:.2f} ± {std_pc:.2f}"
        else:
            per_client_str = "N/A"
        
        # Cat. 5: Per-client LOCAL/personalized accuracy
        local_acc_str = "N/A"
        if "per_client_local_accuracy" in metrics and metrics["per_client_local_accuracy"]:
            final_local = metrics["per_client_local_accuracy"][-1]
            mean_local = np.mean(final_local) * 100
            std_local = np.std(final_local) * 100
            local_acc_str = f"{mean_local:.2f} ± {std_local:.2f}"

        rows.append({
            "Method": method,
            "Dataset": dataset.upper(),
            "#Clients": num_clients,
            "#Rounds": num_rounds,
            "Alpha": alpha,
            "Test Acc (%)": f"{final_acc:.2f}",
            "Local Acc (%)": local_acc_str,  # Cat. 5: Personalized accuracy
            "Conv. Round": conv_round,
            "Per-Client Acc (%)": per_client_str,
            "Final Loss": f"{final_loss:.4f}",
        })

    df = pd.DataFrame(rows)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"Results table saved to {save_path}")

    print("\n" + "=" * 80)
    print("RESULTS TABLE")
    print("=" * 80)
    print(df.to_string(index=False))
    print("=" * 80 + "\n")

    return df


def plot_global_vs_local_accuracy(
    metrics_dict: dict,
    title: str = "Global vs Local Accuracy (Personalization Tradeoff)",
    save_path: str = None,
):
    """
    Cat. 5: Plot global vs local accuracy tradeoff for each method.
    Shows how well the model performs on global test vs client's local data.
    """
    plt.figure(figsize=(10, 6), dpi=300)
    
    for method, metrics in metrics_dict.items():
        rounds = metrics.get("rounds", [])
        global_acc = metrics.get("global_accuracy", [])
        local_acc = metrics.get("avg_local_accuracy", [])
        
        if rounds and global_acc:
            plt.plot(rounds, global_acc, marker='o', label=f"{method} (Global)", linestyle='-')
        if rounds and local_acc:
            plt.plot(rounds, local_acc, marker='s', label=f"{method} (Local)", linestyle='--')
    
    plt.xlabel("Communication Round", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    plt.close()


def generate_all_plots(
    all_metrics: dict,
    dataset: str,
    num_clients: int,
    alpha: float,
    results_dir: str,
):
    """Generate all mandatory plots for the experiment."""
    tag = f"{dataset}_c{num_clients}_a{alpha}"
    
    print("\n📊 Generating plots...")
    plots = [
        ("Accuracy vs Rounds", lambda: plot_accuracy_vs_rounds(
            all_metrics,
            title=f"Global Accuracy vs Rounds ({dataset.upper()}, {num_clients} clients, α={alpha})",
            save_path=os.path.join(results_dir, f"accuracy_vs_rounds_{tag}.png"),
        )),
        ("Loss vs Rounds", lambda: plot_loss_vs_rounds(
            all_metrics,
            title=f"Global Loss vs Rounds ({dataset.upper()}, {num_clients} clients, α={alpha})",
            save_path=os.path.join(results_dir, f"loss_vs_rounds_{tag}.png"),
        )),
        ("Per-Client Accuracy", lambda: plot_per_client_accuracy(
            all_metrics,
            title=f"Per-Client Accuracy ({dataset.upper()}, {num_clients} clients, α={alpha})",
            save_path=os.path.join(results_dir, f"per_client_accuracy_{tag}.png"),
        )),
        ("Global vs Local Accuracy", lambda: plot_global_vs_local_accuracy(
            all_metrics,
            title=f"Global vs Local Accuracy ({dataset.upper()}, {num_clients} clients, α={alpha})",
            save_path=os.path.join(results_dir, f"global_vs_local_{tag}.png"),
        )),
    ]
    
    for plot_name, plot_fn in tqdm(plots, desc="Generating plots"):
        plot_fn()
