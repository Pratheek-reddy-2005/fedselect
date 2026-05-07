"""
FedSelect Client implementation using Flower framework.

Implements:
- LocalAlt (Algorithm 2): Alternating optimization of global and personalized params
- GradSelect (Algorithm 3): Identifies params to personalize based on gradient magnitude
- FedSelect Client: Flower client with mask-based parameter decoupling
"""

import copy
import torch
import torch.nn as nn
import numpy as np
from collections import OrderedDict
from typing import List, Tuple, Dict
from tqdm import tqdm

import flwr as fl
from flwr.common import NDArrays, Scalar

from model import get_model
from data import set_seed


class FedSelectClient(fl.client.NumPyClient):
    """
    FedSelect client for Flower.

    Each client maintains:
    - A model (θk)
    - A binary mask (mk): 0 = global param, 1 = personalized param
    - Personalization rate (p): % of params to personalize each round
    - Personalization limit (α): max % of params that can be personalized
    """

    def __init__(
        self,
        client_id: int,
        train_loader,
        test_loader,
        dataset_name: str,
        local_epochs: int = 5,
        lr: float = 0.01,
        momentum: float = 0.9,
        personalization_rate: float = 0.05,
        personalization_limit: float = 0.30,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.client_id = client_id
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.local_epochs = local_epochs
        self.lr = lr
        self.momentum = momentum
        self.p = personalization_rate
        self.alpha = personalization_limit
        self.device = torch.device(device)

        set_seed(seed)
        self.model = get_model(dataset_name).to(self.device)
        self.criterion = nn.CrossEntropyLoss()

        # Initialize binary mask: all zeros (all params are global at start)
        self.mask = {}
        for name, param in self.model.named_parameters():
            self.mask[name] = torch.zeros_like(param, dtype=torch.bool, device=self.device)

        self.round_num = 0

    def _get_mask_sparsity(self) -> float:
        """Calculate current fraction of personalized parameters."""
        total = 0
        personalized = 0
        for name in self.mask:
            total += self.mask[name].numel()
            personalized += self.mask[name].sum().item()
        return personalized / total if total > 0 else 0.0

    def _flatten_params(self, state_dict: OrderedDict) -> torch.Tensor:
        """Flatten all parameters into a single 1D tensor."""
        return torch.cat([v.flatten() for v in state_dict.values()])

    def _flatten_mask(self) -> torch.Tensor:
        """Flatten the binary mask into a single 1D tensor."""
        return torch.cat([self.mask[name].flatten() for name in self.mask])

    def get_parameters(self, config) -> NDArrays:
        """
        Return ALL model state (params + buffers) AND masks.
        We send: [state1, state2, ..., stateN, mask1, mask2, ..., maskN]
        Masks are aligned with state_dict: trainable params use their mask,
        buffers (e.g. BatchNorm running stats) get a zero mask (always global).
        """
        params = [val.detach().cpu().numpy() for _, val in self.model.state_dict().items()]
        # Build masks aligned with state_dict order
        masks = []
        for name in self.model.state_dict():
            if name in self.mask:
                masks.append(self.mask[name].cpu().numpy().astype(np.float32))
            else:
                # Buffers (BatchNorm stats) are always global (mask=0)
                masks.append(np.zeros_like(self.model.state_dict()[name].cpu().numpy(), dtype=np.float32))
        return params + masks

    def set_global_parameters(self, parameters: NDArrays) -> None:
        """
        Set global parameters (where mask=0) from server.
        Keep personalized parameters (where mask=1) unchanged.
        Buffers (BatchNorm stats) are always overwritten from server.
        """
        state_dict = self.model.state_dict()
        for i, name in enumerate(state_dict):
            server_param = torch.tensor(parameters[i]).to(self.device)
            mask = self.mask.get(name)

            if mask is not None:
                # Trainable param: merge based on mask
                # Where mask=0 (global): use server param
                # Where mask=1 (personalized): keep local param
                if mask.shape != server_param.shape:
                    print(f"ERROR: Shape mismatch for {name}")
                    print(f"  mask.shape: {mask.shape}")
                    print(f"  server_param.shape: {server_param.shape}")
                    print(f"  state_dict[name].shape: {state_dict[name].shape}")
                    raise RuntimeError(f"Mask shape {mask.shape} doesn't match param shape {server_param.shape} for {name}")
                new_param = torch.where(mask, state_dict[name], server_param)
                state_dict[name] = new_param
            else:
                # Buffer (e.g. BatchNorm): always use server value
                state_dict[name] = server_param
        self.model.load_state_dict(state_dict)

    def _local_alt(self):
        """
        LocalAlt (Algorithm 2): Alternating optimization.

        Phase 1: Train personalized params (v), freeze global params (u)
        Phase 2: Train global params (u), freeze personalized params (v)
        """
        self.model.train()

        for epoch in range(self.local_epochs):
            # ---- Phase 1: Train personalized params (v), freeze global (u) ----
            # Only run Phase 1 if there are personalized params
            if self._get_mask_sparsity() > 0:
                optimizer_v = torch.optim.SGD(
                    self.model.parameters(),
                    lr=self.lr, momentum=self.momentum,
                )

                pbar = tqdm(self.train_loader, desc=f"Client {self.client_id} Epoch {epoch+1}/{self.local_epochs} (Phase 1)")
                for batch_x, batch_y in pbar:
                    batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                    optimizer_v.zero_grad()
                    output = self.model(batch_x)
                    loss = self.criterion(output, batch_y)
                    loss.backward()

                    # Zero out gradients for global params (mask=0)
                    for name, param in self.model.named_parameters():
                        if param.grad is not None and name in self.mask:
                            param.grad[~self.mask[name]] = 0.0

                    optimizer_v.step()
                    pbar.set_postfix({'loss': loss.item()})

            # ---- Phase 2: Train global params (u), freeze personalized (v) ----
            optimizer_u = torch.optim.SGD(
                self.model.parameters(),
                lr=self.lr, momentum=self.momentum,
            )

            pbar = tqdm(self.train_loader, desc=f"Client {self.client_id} Epoch {epoch+1}/{self.local_epochs} (Phase 2)")
            for batch_x, batch_y in pbar:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                optimizer_u.zero_grad()
                output = self.model(batch_x)
                loss = self.criterion(output, batch_y)
                loss.backward()

                # Zero out gradients for personalized params (mask=1)
                for name, param in self.model.named_parameters():
                    if param.grad is not None and name in self.mask:
                        param.grad[self.mask[name]] = 0.0

                optimizer_u.step()
                pbar.set_postfix({'loss': loss.item()})

    def _grad_select(self, params_before: OrderedDict):
        """
        GradSelect (Algorithm 3): Select which global params to personalize.

        After training, identify the global params that changed the most.
        These are likely important for this client's local distribution.
        
        IMPORTANT: We select p% PER LAYER (not globally) to ensure even
        distribution of personalization across the network. This prevents
        early layers from being over-personalized and ensures consistent
        aggregation across clients.
        """
        current_sparsity = self._get_mask_sparsity()

        if current_sparsity >= self.alpha:
            # Already at personalization limit, don't add more
            return

        params_after = copy.deepcopy(self.model.state_dict())
        
        # Calculate total params for limit checking
        total_params = sum(self.mask[n].numel() for n in self.mask)
        current_personalized = sum(self.mask[n].sum().item() for n in self.mask)
        max_personalized = int(self.alpha * total_params)
        remaining_budget = max(0, max_personalized - int(current_personalized))
        
        if remaining_budget <= 0:
            return

        # Select p% of params PER LAYER (not globally)
        # This ensures even distribution across layers
        total_selected = 0
        for name in params_before:
            if name not in self.mask:
                continue

            before = params_before[name].to(self.device)
            after = params_after[name].to(self.device)
            mask = self.mask[name]

            # Only look at global params (mask=0) in this layer
            delta = torch.abs(after - before)
            global_mask = ~mask  # True where global (mask=0)
            
            # Count global params in this layer
            num_global_in_layer = global_mask.sum().item()
            if num_global_in_layer == 0:
                continue
            
            # Select p% of global params in THIS layer
            num_to_select_layer = max(1, int(self.p * num_global_in_layer))
            
            # Don't exceed remaining budget
            num_to_select_layer = min(num_to_select_layer, remaining_budget - total_selected)
            if num_to_select_layer <= 0:
                continue
            
            # Get deltas only for global params
            flat_delta = delta.flatten()
            flat_global = global_mask.flatten()
            
            # Set personalized params' delta to -inf so they won't be selected
            valid_deltas = flat_delta.clone()
            valid_deltas[~flat_global] = -float('inf')
            
            # Select top-k in this layer
            _, top_indices = torch.topk(valid_deltas, min(num_to_select_layer, int(num_global_in_layer)))
            
            # Update mask for this layer
            flat_mask = self.mask[name].flatten()
            flat_mask[top_indices] = True
            self.mask[name] = flat_mask.reshape(self.mask[name].shape)
            
            total_selected += len(top_indices)

    def fit(self, parameters: NDArrays, config) -> Tuple[NDArrays, int, dict]:
        """
        FedSelect training round:
        1. Receive global params from server (set only where mask=0)
        2. Save params before training
        3. Run LocalAlt (alternating optimization)
        4. Run GradSelect (select new params to personalize)
        5. Return updated params + masks to server
        """
        self.round_num += 1

        # Step 0: Extract model params and masks from parameters array
        # Server sends: [param1, param2, ..., paramN, mask1, mask2, ..., maskN]
        num_state_items = len(self.model.state_dict())
        model_params = parameters[:num_state_items]
        
        # Restore masks from the parameters array (second half)
        if len(parameters) > num_state_items:
            mask_arrays = parameters[num_state_items:]
            # Iterate over ALL state_dict items to match server's send order
            for i, name in enumerate(self.model.state_dict()):
                if i < len(mask_arrays) and name in self.mask:
                    mask_tensor = torch.tensor(mask_arrays[i], dtype=torch.float32, device=self.device)
                    self.mask[name] = mask_tensor > 0.5

        # Step 1: Set global parameters from server
        self.set_global_parameters(model_params)

        # Step 2: Save params before training
        params_before = copy.deepcopy(self.model.state_dict())

        # Step 3: LocalAlt training
        self._local_alt()

        # Step 4: GradSelect - identify new params to personalize
        self._grad_select(params_before)

        sparsity = self._get_mask_sparsity()
        train_loss = self._compute_train_loss()

        return (
            self.get_parameters(config={}),
            len(self.train_loader.dataset),
            {
                "train_loss": train_loss,
                "client_id": self.client_id,
                "mask_sparsity": sparsity,
                "round": self.round_num,
            },
        )

    def _compute_train_loss(self) -> float:
        """Compute training loss for metrics."""
        self.model.eval()
        total_loss = 0.0
        total = 0
        with torch.no_grad():
            for batch_x, batch_y in self.train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                output = self.model(batch_x)
                loss = self.criterion(output, batch_y)
                total_loss += loss.item() * batch_x.size(0)
                total += batch_x.size(0)
        return total_loss / total if total > 0 else 0.0

    def evaluate(self, parameters: NDArrays, config) -> Tuple[float, int, dict]:
        """Evaluate using personalized model (preserve personalized params, update global ones)."""
        # Extract model params and masks from parameters array
        num_state_items = len(self.model.state_dict())
        model_params = parameters[:num_state_items]
        
        # DEBUG: Check what we received
        print(f"[DEBUG-EVAL] Client {self.client_id}: received {len(parameters)} arrays, num_state_items={num_state_items}")
        print(f"[DEBUG-EVAL] Client {self.client_id}: param[0] mean={parameters[0].mean():.6f}, std={parameters[0].std():.6f}")
        
        # Restore masks from the parameters array (second half)
        if len(parameters) > num_state_items:
            mask_arrays = parameters[num_state_items:]
            # Iterate over ALL state_dict items to match server's send order
            for i, name in enumerate(self.model.state_dict()):
                if i < len(mask_arrays) and name in self.mask:
                    mask_tensor = torch.tensor(mask_arrays[i], dtype=torch.float32, device=self.device)
                    self.mask[name] = mask_tensor > 0.5
        self.set_global_parameters(model_params)
        
        # DEBUG: Check model state after loading
        sd = self.model.state_dict()
        first_key = list(sd.keys())[0]
        print(f"[DEBUG-EVAL] Client {self.client_id}: model param[0] ({first_key}) mean={sd[first_key].mean():.6f}, std={sd[first_key].std():.6f}")

        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch_x, batch_y in self.test_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                output = self.model(batch_x)
                loss = self.criterion(output, batch_y)
                total_loss += loss.item() * batch_x.size(0)
                _, predicted = torch.max(output, 1)
                correct += (predicted == batch_y).sum().item()
                total += batch_y.size(0)

        accuracy = correct / total if total > 0 else 0.0
        avg_loss = total_loss / total if total > 0 else 0.0
        
        # Also compute LOCAL accuracy (on client's own training data)
        # This is the "personalized accuracy" for Cat. 5
        local_correct = 0
        local_total = 0
        with torch.no_grad():
            for batch_x, batch_y in self.train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                output = self.model(batch_x)
                _, predicted = torch.max(output, 1)
                local_correct += (predicted == batch_y).sum().item()
                local_total += batch_y.size(0)
        local_accuracy = local_correct / local_total if local_total > 0 else 0.0

        return (
            avg_loss,
            total,
            {
                "accuracy": accuracy,  # Global test accuracy
                "local_accuracy": local_accuracy,  # Personalized accuracy (on local data)
                "client_id": self.client_id,
                "mask_sparsity": self._get_mask_sparsity(),
            },
        )
