"""
Main experiment runner: Runs both FedAvg and FedSelect, then generates comparison plots.

Usage:
    python run_experiment.py --dataset mnist --num_clients 10 --alpha 0.01 --num_rounds 50
"""

import os
import sys
import argparse
import copy
import torch
import numpy as np
from tqdm import tqdm

import flwr as fl
from flwr.common import ndarrays_to_parameters

from model import get_model
from data import set_seed, get_client_dataloaders, get_dataset, print_partition_stats
from client import FedAvgClient
from fedselect_client import FedSelectClient
from server import FedAvgStrategy, FedSelectStrategy
from utils import (
    save_metrics,
    load_metrics,
    generate_all_plots,
    create_results_table,
)


def run_fedavg(args, client_loaders, test_loader):
    """Run FedAvg experiment and return metrics."""
    print(f"\n{'='*60}")
    print(f"  Running FedAvg")
    print(f"{'='*60}\n")

    set_seed(args.seed)

    # Initial model
    initial_model = get_model(args.dataset)
    initial_params = [val.cpu().numpy() for _, val in initial_model.state_dict().items()]
    initial_parameters = ndarrays_to_parameters(initial_params)

    metrics_log = {}

    strategy = FedAvgStrategy(
        metrics_log=metrics_log,
        fraction_fit=args.fraction_fit,
        fraction_evaluate=1.0,
        min_fit_clients=max(1, int(args.num_clients * args.fraction_fit)),
        min_evaluate_clients=args.num_clients,
        min_available_clients=args.num_clients,
        initial_parameters=initial_parameters,
    )

    def client_fn(cid: str):
        client_id = int(cid)
        return FedAvgClient(
            client_id=client_id,
            train_loader=client_loaders[client_id],
            test_loader=test_loader,
            dataset_name=args.dataset,
            local_epochs=args.local_epochs,
            lr=args.lr,
            momentum=args.momentum,
            device=args.device,
            seed=args.seed,
        ).to_client()

    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=args.num_clients,
        config=fl.server.ServerConfig(num_rounds=args.num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 0.5, "num_gpus": 0.0},
        ray_init_args={"num_cpus": 4, "ignore_reinit_error": True},
    )

    return metrics_log


def run_fedselect(args, client_loaders, test_loader):
    """Run FedSelect experiment and return metrics."""
    print(f"\n{'='*60}")
    print(f"  Running FedSelect (p={args.pers_rate}, α={args.pers_limit})")
    print(f"{'='*60}\n")

    set_seed(args.seed)

    # Initial model (params + buffers + zero masks)
    # Use state_dict() to include BatchNorm buffers (running_mean, running_var, etc.)
    initial_model = get_model(args.dataset)
    initial_params = [val.detach().cpu().numpy() for _, val in initial_model.state_dict().items()]
    num_model_params = len(initial_params)
    zero_masks = [np.zeros_like(p) for p in initial_params]
    initial_parameters = ndarrays_to_parameters(initial_params + zero_masks)

    metrics_log = {}

    strategy = FedSelectStrategy(
        num_model_params=num_model_params,
        dataset_name=args.dataset,
        fraction_fit=args.fraction_fit,
        fraction_evaluate=1.0,
        min_fit_clients=max(1, int(args.num_clients * args.fraction_fit)),
        min_evaluate_clients=args.num_clients,
        min_available_clients=args.num_clients,
        metrics_log=metrics_log,
    )
    strategy.current_parameters = initial_parameters

    # Cache clients to maintain state (masks, personalized params) across rounds
    client_cache = {}
    
    def client_fn(cid: str):
        """
        Client factory for Flower simulation.
        Recreate data loaders inside Ray actor to avoid serialization issues.
        """
        client_id = int(cid)
        
        # Recreate data loaders inside the Ray actor (can't serialize DataLoaders)
        from data import get_client_dataloaders
        client_loaders_local, test_loader_local, _ = get_client_dataloaders(
            dataset_name=args.dataset,
            num_clients=args.num_clients,
            alpha=args.alpha,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        
        client = FedSelectClient(
            client_id=client_id,
            train_loader=client_loaders_local[client_id],
            test_loader=test_loader_local,
            dataset_name=args.dataset,
            local_epochs=args.local_epochs,
            lr=args.lr,
            momentum=args.momentum,
            personalization_rate=args.pers_rate,
            personalization_limit=args.pers_limit,
            device=args.device,
            seed=args.seed,
        )
        return client.to_client()

    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=args.num_clients,
        config=fl.server.ServerConfig(num_rounds=args.num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 0.5, "num_gpus": 0.0},
        ray_init_args={"num_cpus": 4, "ignore_reinit_error": True},
    )

    return metrics_log


def main():
    parser = argparse.ArgumentParser(description="FedAvg vs FedSelect Experiment")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "fmnist", "cifar10"])
    parser.add_argument("--num_clients", type=int, default=10)
    parser.add_argument("--num_rounds", type=int, default=20)
    parser.add_argument("--local_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--alpha", type=float, default=0.5, help="Dirichlet alpha (-1 for IID)")
    parser.add_argument("--fraction_fit", type=float, default=0.5)
    parser.add_argument("--pers_rate", type=float, default=0.05, help="FedSelect personalization rate p")
    parser.add_argument("--pers_limit", type=float, default=0.30, help="FedSelect personalization limit")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--results_dir", type=str, default="../results")
    args = parser.parse_args()

    # Auto-detect best device
    if args.device == "auto":
        if torch.backends.mps.is_available():
            args.device = "mps"
            print("✓ Using Mac GPU (MPS) for acceleration")
        else:
            args.device = "cpu"
            print("✓ Using CPU (MPS not available)")
    elif args.device == "mps":
        if torch.backends.mps.is_available():
            print("✓ Using Mac GPU (MPS) for acceleration")
        else:
            print("WARNING: MPS requested but not available, using CPU instead")
            args.device = "cpu"

    print(f"\n{'#'*60}")
    print(f"#  FedAvg vs FedSelect Comparison Experiment")
    print(f"#  Dataset: {args.dataset.upper()}")
    print(f"#  Clients: {args.num_clients}")
    print(f"#  Rounds: {args.num_rounds}")
    print(f"#  Dirichlet α: {args.alpha}")
    print(f"#  FedSelect pers_rate: {args.pers_rate}")
    print(f"#  FedSelect pers_limit: {args.pers_limit}")
    print(f"#  Device: {args.device}")
    print(f"#  Seed: {args.seed}")
    print(f"{'#'*60}\n")

    # Load data (shared across both experiments)
    set_seed(args.seed)
    client_loaders, test_loader, client_indices = get_client_dataloaders(
        dataset_name=args.dataset,
        num_clients=args.num_clients,
        alpha=args.alpha,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    train_dataset, _ = get_dataset(args.dataset)
    print_partition_stats(client_indices, train_dataset)

    # ---- Run FedAvg ----
    fedavg_metrics = run_fedavg(args, client_loaders, test_loader)

    # ---- Run FedSelect ----
    fedselect_metrics = run_fedselect(args, client_loaders, test_loader)

    # ---- Save metrics ----
    alpha_str = "iid" if args.alpha < 0 else f"{args.alpha}"
    tag = f"{args.dataset}_c{args.num_clients}_a{alpha_str}"

    save_metrics(
        fedavg_metrics,
        os.path.join(args.results_dir, f"fedavg_{tag}_metrics.json"),
    )
    save_metrics(
        fedselect_metrics,
        os.path.join(args.results_dir, f"fedselect_{tag}_metrics.json"),
    )

    # ---- Generate comparison plots ----
    all_metrics = {
        "FedAvg": fedavg_metrics,
        f"FedSelect (p={args.pers_rate})": fedselect_metrics,
    }

    generate_all_plots(
        all_metrics=all_metrics,
        dataset=args.dataset,
        num_clients=args.num_clients,
        alpha=args.alpha,
        results_dir=args.results_dir,
    )

    # ---- Create results table ----
    create_results_table(
        all_metrics=all_metrics,
        dataset=args.dataset,
        num_clients=args.num_clients,
        num_rounds=args.num_rounds,
        alpha=args.alpha,
        save_path=os.path.join(args.results_dir, f"results_table_{tag}.csv"),
    )

    print(f"\n{'#'*60}")
    print(f"#  Experiment Complete!")
    print(f"#  FedAvg Final Acc: {fedavg_metrics['global_accuracy'][-1]*100:.2f}%")
    print(f"#  FedSelect Final Acc: {fedselect_metrics['global_accuracy'][-1]*100:.2f}%")
    print(f"#  Results saved to: {args.results_dir}")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()
