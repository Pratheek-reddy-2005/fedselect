"""
FedAvg Client implementation using Flower framework.
"""

import torch
import torch.nn as nn
from collections import OrderedDict
from typing import List, Tuple
from tqdm import tqdm

import flwr as fl
from flwr.common import NDArrays, Scalar

from model import get_model
from data import set_seed


class FedAvgClient(fl.client.NumPyClient):
    """Standard FedAvg client for Flower."""

    def __init__(
        self,
        client_id: int,
        train_loader,
        test_loader,
        dataset_name: str,
        local_epochs: int = 5,
        lr: float = 0.01,
        momentum: float = 0.9,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.client_id = client_id
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.local_epochs = local_epochs
        self.lr = lr
        self.momentum = momentum
        self.device = torch.device(device)
        self.seed = seed

        set_seed(seed)
        self.model = get_model(dataset_name).to(self.device)
        self.criterion = nn.CrossEntropyLoss()

    def get_parameters(self, config) -> NDArrays:
        """Return model parameters as numpy arrays."""
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters: NDArrays) -> None:
        """Set model parameters from numpy arrays."""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters: NDArrays, config) -> Tuple[NDArrays, int, dict]:
        """Train model on local data."""
        self.set_parameters(parameters)
        self.model.train()

        optimizer = torch.optim.SGD(
            self.model.parameters(), lr=self.lr, momentum=self.momentum
        )

        total_loss = 0.0
        total_samples = 0

        for epoch in range(self.local_epochs):
            pbar = tqdm(self.train_loader, desc=f"Client {self.client_id} Epoch {epoch+1}/{self.local_epochs}", leave=False)
            for batch_x, batch_y in pbar:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                output = self.model(batch_x)
                loss = self.criterion(output, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * batch_x.size(0)
                total_samples += batch_x.size(0)
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0

        return (
            self.get_parameters(config={}),
            len(self.train_loader.dataset),
            {"train_loss": avg_loss, "client_id": self.client_id},
        )

    def evaluate(self, parameters: NDArrays, config) -> Tuple[float, int, dict]:
        """Evaluate model on test data."""
        self.set_parameters(parameters)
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
        # This is for Cat. 5 personalization comparison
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
            },
        )
