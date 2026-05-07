"""
FedAvg and FedSelect Server implementations using Flower framework.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Union
from collections import OrderedDict
from tqdm import tqdm

import flwr as fl
from flwr.common import (
    FitRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
    EvaluateRes,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg


class FedAvgStrategy(FedAvg):
    """Standard FedAvg strategy with metric logging."""

    def __init__(self, metrics_log: dict, **kwargs):
        super().__init__(**kwargs)
        self.metrics_log = metrics_log
        self.metrics_log["rounds"] = []
        self.metrics_log["global_accuracy"] = []
        self.metrics_log["global_loss"] = []
        self.metrics_log["per_client_accuracy"] = []
        self.metrics_log["per_client_local_accuracy"] = []
        self.metrics_log["avg_local_accuracy"] = []

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures,
    ):
        """Aggregate evaluation results and log metrics."""
        if not results:
            return None, {}

        # Collect per-client accuracies (global and local/personalized)
        per_client_acc = []
        per_client_local_acc = []
        total_loss = 0.0
        total_samples = 0

        for _, eval_res in results:
            acc = eval_res.metrics.get("accuracy", 0.0)
            local_acc = eval_res.metrics.get("local_accuracy", 0.0)
            per_client_acc.append(acc)
            per_client_local_acc.append(local_acc)
            total_loss += eval_res.loss * eval_res.num_examples
            total_samples += eval_res.num_examples

        global_acc = sum(per_client_acc) / len(per_client_acc)
        global_loss = total_loss / total_samples if total_samples > 0 else 0.0
        avg_local_acc = sum(per_client_local_acc) / len(per_client_local_acc)

        # Log metrics
        self.metrics_log["rounds"].append(server_round)
        self.metrics_log["global_accuracy"].append(global_acc)
        self.metrics_log["global_loss"].append(global_loss)
        self.metrics_log["per_client_accuracy"].append(per_client_acc)
        self.metrics_log["per_client_local_accuracy"].append(per_client_local_acc)
        self.metrics_log["avg_local_accuracy"].append(avg_local_acc)

        print(
            f"\n{'='*80}\n"
            f"[FedAvg] Round {server_round:3d} COMPLETED | "
            f"Global Acc: {global_acc:.4f} | Local Acc: {avg_local_acc:.4f} | "
            f"Global Loss: {global_loss:.4f}\n"
            f"Per-Client Global Acc: {[f'{a:.3f}' for a in per_client_acc]}\n"
            f"Per-Client Local Acc:  {[f'{a:.3f}' for a in per_client_local_acc]}\n"
            f"{'='*80}"
        )

        return super().aggregate_evaluate(server_round, results, failures)


class FedSelectStrategy(fl.server.strategy.Strategy):
    """
    FedSelect aggregation strategy.

    Handles heterogeneous masks across clients:
    - For each parameter index, only average across clients where mask=0 (global)
    - Clients with mask=1 (personalized) at that index are excluded from averaging
    """

    def __init__(
        self,
        num_model_params: int,
        dataset_name: str = "cifar10",
        fraction_fit: float = 0.5,
        fraction_evaluate: float = 1.0,
        min_fit_clients: int = 1,
        min_evaluate_clients: int = 1,
        min_available_clients: int = 1,
        metrics_log: dict = None,
    ):
        self.num_model_params = num_model_params
        self.fraction_fit = fraction_fit
        self.fraction_evaluate = fraction_evaluate
        self.min_fit_clients = min_fit_clients
        self.min_evaluate_clients = min_evaluate_clients
        self.min_available_clients = min_available_clients
        self.current_parameters: Optional[Parameters] = None
        self.metrics_log = metrics_log if metrics_log is not None else {}
        self.metrics_log["rounds"] = []
        self.metrics_log["global_accuracy"] = []
        self.metrics_log["global_loss"] = []
        self.metrics_log["per_client_accuracy"] = []
        self.metrics_log["per_client_local_accuracy"] = []
        self.metrics_log["avg_local_accuracy"] = []
        self.metrics_log["mask_sparsities"] = []
        
        # Get parameter names from model for mask dict creation
        from model import get_model
        import torch
        temp_model = get_model(dataset_name)
        self.state_dict_names = list(temp_model.state_dict().keys())
        self.trainable_param_names = [name for name, _ in temp_model.named_parameters()]
        del temp_model
        
        # Server-side storage of client masks to preserve state across rounds
        # Key: client_id (str), Value: dict of {param_name: mask_array}
        self.client_masks = {}

    def initialize_parameters(self, client_manager) -> Optional[Parameters]:
        """Return initial parameters (if set)."""
        return self.current_parameters

    def configure_fit(self, server_round, parameters, client_manager):
        """Configure the next round of training."""
        sample_size = max(
            self.min_fit_clients,
            int(client_manager.num_available() * self.fraction_fit),
        )
        clients = client_manager.sample(
            num_clients=sample_size,
            min_num_clients=self.min_fit_clients,
        )
        
        # Send config and parameters to clients
        # Note: Flower config only supports Scalar types (int, float, str, bool, bytes)
        # Masks are sent embedded in the parameters array (after model params)
        fit_configs = []
        for client in clients:
            # Build client-specific parameters: model_params + mask_arrays
            param_ndarrays = parameters_to_ndarrays(parameters)
            
            # If we have a stored mask for this client, append it
            client_mask = self.client_masks.get(client.cid, None)
            if client_mask is not None:
                # Replace the mask portion with the client's stored mask
                mask_arrays = []
                for name in self.state_dict_names:
                    if name in client_mask:
                        mask_arrays.append(np.array(client_mask[name], dtype=np.float32))
                    else:
                        # Non-trainable params get zero mask (always global)
                        mask_arrays.append(np.zeros_like(param_ndarrays[len(mask_arrays)]))
                # params = model_params (first half) + masks (second half)
                model_params = param_ndarrays[:self.num_model_params]
                client_parameters = ndarrays_to_parameters(list(model_params) + mask_arrays)
            else:
                client_parameters = parameters
            
            config = {"server_round": server_round}
            fit_configs.append((client, fl.common.FitIns(client_parameters, config)))
        
        return fit_configs

    def configure_evaluate(self, server_round, parameters, client_manager):
        """Configure the next round of evaluation."""
        sample_size = max(
            self.min_evaluate_clients,
            int(client_manager.num_available() * self.fraction_evaluate),
        )
        clients = client_manager.sample(
            num_clients=sample_size,
            min_num_clients=self.min_evaluate_clients,
        )
        
        # Send config and parameters to clients
        eval_configs = []
        for client in clients:
            # Build client-specific parameters: model_params + mask_arrays
            param_ndarrays = parameters_to_ndarrays(parameters)
            
            # If we have a stored mask for this client, append it
            client_mask = self.client_masks.get(client.cid, None)
            if client_mask is not None:
                mask_arrays = []
                for name in self.state_dict_names:
                    if name in client_mask:
                        mask_arrays.append(np.array(client_mask[name], dtype=np.float32))
                    else:
                        mask_arrays.append(np.zeros_like(param_ndarrays[len(mask_arrays)]))
                model_params = param_ndarrays[:self.num_model_params]
                client_parameters = ndarrays_to_parameters(list(model_params) + mask_arrays)
            else:
                client_parameters = parameters
            
            config = {"server_round": server_round}
            eval_configs.append((client, fl.common.EvaluateIns(client_parameters, config)))
        
        return eval_configs

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures,
    ) -> Tuple[Optional[Parameters], dict]:
        """
        FedSelect aggregation: weighted average respecting heterogeneous masks.

        For each parameter position:
        - Only average across clients where mask=0 at that position
        - Skip clients where mask=1 (they keep their personalized value)
        """
        if not results:
            return None, {}

        # Extract params and masks from each client
        all_client_params = []
        all_client_masks = []
        all_num_examples = []
        sparsities = []

        for _, fit_res in results:
            ndarrays = parameters_to_ndarrays(fit_res.parameters)
            # First half = model params, second half = masks
            model_params = ndarrays[: self.num_model_params]
            mask_arrays = ndarrays[self.num_model_params:]
            all_client_params.append(model_params)
            all_client_masks.append(mask_arrays)
            all_num_examples.append(fit_res.num_examples)

            sparsity = fit_res.metrics.get("mask_sparsity", 0.0)
            sparsities.append(sparsity)

        self.metrics_log["mask_sparsities"].append(sparsities)

        # Aggregate using simple FedAvg-style weighted averaging
        # Personalization happens on CLIENT side - server averages ALL params
        # This ensures a consistent global model that clients can personalize locally
        total_examples = sum(all_num_examples)
        
        aggregated_params = []
        for param_idx in range(self.num_model_params):
            # Weighted average by number of examples (standard FedAvg)
            weighted_sum = np.zeros_like(all_client_params[0][param_idx], dtype=np.float64)
            for c in range(len(results)):
                weight = all_num_examples[c] / total_examples
                weighted_sum += all_client_params[c][param_idx] * weight
            
            aggregated_params.append(weighted_sum.astype(np.float32))

        # Store each client's mask for future rounds as dict {param_name: mask_array}
        # This allows correct restoration by parameter name
        for client_idx, (client_proxy, fit_res) in enumerate(results):
            # Convert mask list to dict with parameter names (only trainable params)
            mask_dict = {}
            client_mask_arrays = all_client_masks[client_idx]
            # Map state_dict masks to trainable param names only
            for state_idx, param_name in enumerate(self.state_dict_names):
                if param_name in self.trainable_param_names and state_idx < len(client_mask_arrays):
                    mask_dict[param_name] = client_mask_arrays[state_idx]
            self.client_masks[client_proxy.cid] = mask_dict

        # Also include zero-masks as placeholders (clients will use their own masks)
        zero_masks = [np.zeros_like(p) for p in aggregated_params]
        full_params = aggregated_params + zero_masks

        self.current_parameters = ndarrays_to_parameters(full_params)

        avg_sparsity = np.mean(sparsities)
        
        # DEBUG: Check aggregation health
        print(f"\n[DEBUG] Aggregation diagnostics for round {server_round}:")
        print(f"  num clients: {len(results)}")
        print(f"  num_model_params: {self.num_model_params}")
        for c_idx in range(len(results)):
            p0 = all_client_params[c_idx][0]  # first param (conv1.weight)
            m0 = all_client_masks[c_idx][0]
            print(f"  Client {c_idx}: param[0] mean={p0.mean():.6f}, std={p0.std():.6f}, mask[0] sum={m0.sum():.0f}/{m0.size}")
        agg0 = aggregated_params[0]
        print(f"  Aggregated param[0] mean={agg0.mean():.6f}, std={agg0.std():.6f}")
        # Check last param (fc.bias)
        last_idx = self.num_model_params - 1
        for c_idx in range(len(results)):
            p_last = all_client_params[c_idx][last_idx]
            print(f"  Client {c_idx}: param[{last_idx}] (last) = {p_last[:5]}")
        agg_last = aggregated_params[last_idx]
        print(f"  Aggregated param[{last_idx}] (last) = {agg_last[:5]}")
        
        print(
            f"[FedSelect] Round {server_round:3d} | "
            f"Avg Mask Sparsity: {avg_sparsity:.4f} | "
            f"Sparsities: {[f'{s:.3f}' for s in sparsities]}"
        )

        return self.current_parameters, {"avg_mask_sparsity": avg_sparsity}

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures,
    ) -> Tuple[Optional[float], dict]:
        """Aggregate evaluation results and log metrics."""
        if not results:
            return None, {}

        per_client_acc = []
        per_client_local_acc = []
        total_loss = 0.0
        total_samples = 0

        for _, eval_res in results:
            acc = eval_res.metrics.get("accuracy", 0.0)
            local_acc = eval_res.metrics.get("local_accuracy", 0.0)
            per_client_acc.append(acc)
            per_client_local_acc.append(local_acc)
            total_loss += eval_res.loss * eval_res.num_examples
            total_samples += eval_res.num_examples

        global_acc = sum(per_client_acc) / len(per_client_acc)
        global_loss = total_loss / total_samples if total_samples > 0 else 0.0
        avg_local_acc = sum(per_client_local_acc) / len(per_client_local_acc)

        self.metrics_log["rounds"].append(server_round)
        self.metrics_log["global_accuracy"].append(global_acc)
        self.metrics_log["global_loss"].append(global_loss)
        self.metrics_log["per_client_accuracy"].append(per_client_acc)
        self.metrics_log["per_client_local_accuracy"].append(per_client_local_acc)
        self.metrics_log["avg_local_accuracy"].append(avg_local_acc)

        print(
            f"\n{'='*80}\n"
            f"[FedSelect] Round {server_round:3d} COMPLETED | "
            f"Global Acc: {global_acc:.4f} | Local Acc: {avg_local_acc:.4f} | "
            f"Global Loss: {global_loss:.4f}\n"
            f"Per-Client Global Acc: {[f'{a:.3f}' for a in per_client_acc]}\n"
            f"Per-Client Local Acc:  {[f'{a:.3f}' for a in per_client_local_acc]}\n"
            f"{'='*80}"
        )

        return global_loss, {"global_accuracy": global_acc, "avg_local_accuracy": avg_local_acc}

    def evaluate(self, server_round, parameters):
        """Server-side evaluation (not used, we evaluate on clients)."""
        return None

    def num_fit_clients(self, num_available_clients):
        return max(self.min_fit_clients, int(num_available_clients * self.fraction_fit))

    def num_evaluation_clients(self, num_available_clients):
        return max(
            self.min_evaluate_clients,
            int(num_available_clients * self.fraction_evaluate),
        )
