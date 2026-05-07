"""
Comparison test: FedAvg vs FedSelect (2 rounds each).
Run both baseline and personalization to compare results.

Usage:
    python3 test_fedselect.py
"""

import os
import sys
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


def run_experiment(strategy_name, strategy, client_fn, num_clients, num_rounds):
    """Run FL simulation and return results."""
    print(f"\n{'='*60}")
    print(f"  Running {strategy_name} ({num_rounds} rounds)")
    print(f"{'='*60}\n")
    
    try:
        fl.simulation.start_simulation(
            client_fn=client_fn,
            num_clients=num_clients,
            config=fl.server.ServerConfig(num_rounds=num_rounds),
            strategy=strategy,
            client_resources={"num_cpus": 0.5, "num_gpus": 0.0},
            ray_init_args={"num_cpus": 4, "ignore_reinit_error": True},
        )
        
        return strategy.metrics_log
    except Exception as e:
        print(f"\n❌ {strategy_name} FAILED: {e}")
        raise


def main():
    print("\n" + "="*70)
    print("  FedAvg vs FedSelect Comparison Test (2 rounds each)")
    print("="*70 + "\n")
    
    # Test parameters (reduced for fast debugging)
    dataset = "cifar10"
    num_clients = 10
    num_rounds = 2
    local_epochs = 5
    batch_size = 32
    lr = 0.01
    momentum = 0.9
    alpha = 0.5  # Dirichlet (moderate non-IID)
    fraction_fit = 1.0
    pers_rate = 0.05
    pers_limit = 0.30
    seed = 42
    device = "cpu"  # Force CPU for Flower Ray simulation
    
    print(f"✓ Using CPU (MPS incompatible with Flower Ray simulation)")
    set_seed(seed)
    
    print(f"\nDataset: {dataset}")
    print(f"Clients: {num_clients}")
    print(f"Rounds per method: {num_rounds}")
    print(f"Dirichlet α: {alpha} (non-IID)")
    print(f"Personalization Rate: {pers_rate}")
    print(f"Personalization Limit: {pers_limit}")
    print("="*70 + "\n")
    
    # Load data
    print("Loading CIFAR-10 data...")
    client_loaders, test_loader, client_indices = get_client_dataloaders(
        dataset_name=dataset,
        num_clients=num_clients,
        alpha=alpha,
        batch_size=batch_size,
        seed=seed,
    )
    
    train_dataset, _ = get_dataset(dataset)
    print_partition_stats(client_indices, train_dataset)
    
    # Initial model parameters
    print("\nInitializing model...")
    initial_model = get_model(dataset)
    initial_params = [val.detach().cpu().numpy() for _, val in initial_model.state_dict().items()]
    num_model_params = len(initial_params)
    print(f"Model state_dict has {num_model_params} items (params + buffers)\n")
    
    # ========== EXPERIMENT 1: FedAvg Baseline (SKIPPED) ==========
    # Commented out to test FedSelect only
    # print("\n" + "#"*70)
    # print("#  EXPERIMENT 1: FedAvg (Baseline)")
    # print("#"*70)
    # 
    # initial_parameters_fedavg = ndarrays_to_parameters(initial_params)
    # 
    # strategy_fedavg = FedAvgStrategy(
    #     metrics_log={},
    #     fraction_fit=fraction_fit,
    #     fraction_evaluate=1.0,
    #     min_fit_clients=max(1, int(num_clients * fraction_fit)),
    #     min_evaluate_clients=num_clients,
    #     min_available_clients=num_clients,
    # )
    # strategy_fedavg.current_parameters = initial_parameters_fedavg
    # 
    # def fedavg_client_fn(cid: str):
    #     client_id = int(cid)
    #     
    #     # Recreate data loaders inside Ray actor (can't serialize DataLoaders)
    #     from data import get_client_dataloaders
    #     client_loaders_local, test_loader_local, _ = get_client_dataloaders(
    #         dataset_name=dataset,
    #         num_clients=num_clients,
    #         alpha=alpha,
    #         batch_size=batch_size,
    #         seed=seed,
    #     )
    #     
    #     client = FedAvgClient(
    #         client_id=client_id,
    #         train_loader=client_loaders_local[client_id],
    #         test_loader=test_loader_local,
    #         dataset_name=dataset,
    #         local_epochs=local_epochs,
    #         lr=lr,
    #         momentum=momentum,
    #         device=device,
    #         seed=seed,
    #     )
    #     return client.to_client()
    # 
    # fedavg_results = run_experiment(
    #     "FedAvg", strategy_fedavg, fedavg_client_fn, num_clients, num_rounds
    # )
    
    print("\n⏭️  Skipping FedAvg - Testing FedSelect only\n")
    
    # ========== EXPERIMENT 2: FedSelect (Personalization) ==========
    print("\n" + "#"*70)
    print("#  EXPERIMENT 2: FedSelect (Personalization)")
    print("#"*70)
    
    # Reset model to same initial state
    initial_model = get_model(dataset)
    initial_params = [val.detach().cpu().numpy() for _, val in initial_model.state_dict().items()]
    zero_masks = [np.zeros_like(p) for p in initial_params]
    initial_parameters_fedselect = ndarrays_to_parameters(initial_params + zero_masks)
    
    strategy_fedselect = FedSelectStrategy(
        num_model_params=num_model_params,
        dataset_name=dataset,
        fraction_fit=fraction_fit,
        fraction_evaluate=1.0,
        min_fit_clients=max(1, int(num_clients * fraction_fit)),
        min_evaluate_clients=num_clients,
        min_available_clients=num_clients,
        metrics_log={},
    )
    strategy_fedselect.current_parameters = initial_parameters_fedselect
    
    def fedselect_client_fn(cid: str):
        try:
            client_id = int(cid)
            
            # Recreate data loaders inside Ray actor (can't serialize DataLoaders)
            from data import get_client_dataloaders
            client_loaders_local, test_loader_local, _ = get_client_dataloaders(
                dataset_name=dataset,
                num_clients=num_clients,
                alpha=alpha,
                batch_size=batch_size,
                seed=seed,
            )
            
            client = FedSelectClient(
                client_id=client_id,
                train_loader=client_loaders_local[client_id],
                test_loader=test_loader_local,
                dataset_name=dataset,
                local_epochs=local_epochs,
                lr=lr,
                momentum=momentum,
                personalization_rate=pers_rate,
                personalization_limit=pers_limit,
                device=device,
                seed=seed,
            )
            return client.to_client()
        except Exception as e:
            import traceback
            print(f"\n!!! FedSelect client {cid} FAILED to init !!!")
            print(traceback.format_exc())
            raise
    
    fedselect_results = run_experiment(
        "FedSelect", strategy_fedselect, fedselect_client_fn, num_clients, num_rounds
    )
    
    # ========== FEDSELECT RESULTS ==========
    print("\n" + "="*70)
    print("  📊 FEDSELECT RESULTS")
    print("="*70 + "\n")
    
    # Extract results
    fedselect_rounds = fedselect_results.get("rounds", [])
    fedselect_acc = fedselect_results.get("global_accuracy", [])
    fedselect_loss = fedselect_results.get("global_loss", [])
    
    # Print results table
    if len(fedselect_acc) >= 2:
        print("Round | Accuracy | Loss     | Improvement")
        print("-"*70)
        for i in range(len(fedselect_acc)):
            acc = fedselect_acc[i] * 100
            loss = fedselect_loss[i] if i < len(fedselect_loss) else 0.0
            if i == 0:
                imp = "-"
            else:
                imp = f"{(fedselect_acc[i] - fedselect_acc[i-1]) * 100:+.2f}%"
            print(f"{i+1:5d} | {acc:7.2f}% | {loss:8.4f} | {imp}")
        
        print("\n" + "="*70)
        print(f"Final Accuracy: {fedselect_acc[-1]*100:.2f}%")
        print(f"Total Improvement: {(fedselect_acc[-1] - fedselect_acc[0])*100:+.2f}%")
    
    print("\n✅ FedSelect test complete!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
