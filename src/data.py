"""
Data loading and Dirichlet-based Non-IID partitioning for Federated Learning.
"""

import random
import numpy as np
import torch
import ssl
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

# Fix SSL certificate verification issue on macOS
ssl._create_default_https_context = ssl._create_unverified_context


def set_seed(seed: int = 42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_dataset(dataset_name: str):
    """Load train and test datasets."""
    if dataset_name == "mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        train_dataset = datasets.MNIST(
            root="./data", train=True, download=True, transform=transform
        )
        test_dataset = datasets.MNIST(
            root="./data", train=False, download=True, transform=transform
        )
    elif dataset_name == "fmnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ])
        train_dataset = datasets.FashionMNIST(
            root="./data", train=True, download=True, transform=transform
        )
        test_dataset = datasets.FashionMNIST(
            root="./data", train=False, download=True, transform=transform
        )
    elif dataset_name == "cifar10":
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        train_dataset = datasets.CIFAR10(
            root="./data", train=True, download=True, transform=transform_train
        )
        test_dataset = datasets.CIFAR10(
            root="./data", train=False, download=True, transform=transform_test
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return train_dataset, test_dataset


def dirichlet_partition(dataset, num_clients: int, alpha: float, seed: int = 42):
    """
    Partition dataset among clients using Dirichlet distribution.

    Args:
        dataset: PyTorch dataset
        num_clients: Number of FL clients
        alpha: Dirichlet concentration parameter
               - Small alpha (0.01) = extremely non-IID
               - Large alpha (1.0) = slightly non-IID
               - alpha -> inf = IID
        seed: Random seed

    Returns:
        client_indices: dict mapping client_id -> list of sample indices
    """
    np.random.seed(seed)

    targets = np.array(dataset.targets)
    num_classes = len(np.unique(targets))
    num_samples = len(targets)

    # Group indices by class
    class_indices = {c: np.where(targets == c)[0] for c in range(num_classes)}

    # Allocate indices to clients via Dirichlet
    client_indices = {i: [] for i in range(num_clients)}

    for c in tqdm(range(num_classes), desc="Partitioning classes", leave=False):
        indices_c = class_indices[c]
        np.random.shuffle(indices_c)

        # Sample Dirichlet proportions for this class
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))

        # Convert proportions to actual counts
        proportions = (proportions * len(indices_c)).astype(int)

        # Fix rounding: assign leftover samples to random clients
        diff = len(indices_c) - proportions.sum()
        for _ in range(diff):
            proportions[np.random.randint(num_clients)] += 1

        # Split and assign
        start = 0
        for client_id in range(num_clients):
            count = proportions[client_id]
            client_indices[client_id].extend(indices_c[start:start + count].tolist())
            start += count

    # Shuffle each client's indices
    for client_id in range(num_clients):
        np.random.shuffle(client_indices[client_id])

    return client_indices


def iid_partition(dataset, num_clients: int, seed: int = 42):
    """Partition dataset into IID splits for each client."""
    np.random.seed(seed)
    indices = np.arange(len(dataset))
    np.random.shuffle(indices)
    splits = np.array_split(indices, num_clients)
    return {i: splits[i].tolist() for i in range(num_clients)}


def get_client_dataloaders(
    dataset_name: str,
    num_clients: int,
    alpha: float,
    batch_size: int = 32,
    seed: int = 42,
):
    """
    Get train DataLoaders for each client and a global test DataLoader.

    Args:
        dataset_name: "mnist", "fmnist", or "cifar10"
        num_clients: Number of clients
        alpha: Dirichlet alpha (use -1 for IID)
        batch_size: Batch size
        seed: Random seed

    Returns:
        client_loaders: dict of {client_id: DataLoader}
        test_loader: Global test DataLoader
        client_indices: dict of {client_id: list of indices}
    """
    set_seed(seed)
    train_dataset, test_dataset = get_dataset(dataset_name)

    # Partition training data
    if alpha < 0:  # IID
        client_indices = iid_partition(train_dataset, num_clients, seed)
    else:
        client_indices = dirichlet_partition(train_dataset, num_clients, alpha, seed)

    # Create DataLoaders for each client
    client_loaders = {}
    for client_id in range(num_clients):
        subset = Subset(train_dataset, client_indices[client_id])
        client_loaders[client_id] = DataLoader(
            subset, batch_size=batch_size, shuffle=True
        )

    # Global test loader
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    return client_loaders, test_loader, client_indices


def print_partition_stats(client_indices, dataset):
    """Print statistics about data distribution across clients."""
    targets = np.array(dataset.targets)
    num_classes = len(np.unique(targets))

    print(f"\n{'='*60}")
    print(f"Data Partition Statistics ({len(client_indices)} clients, {num_classes} classes)")
    print(f"{'='*60}")

    for client_id, indices in client_indices.items():
        client_targets = targets[indices]
        class_counts = np.bincount(client_targets, minlength=num_classes)
        total = len(indices)
        dominant_class = np.argmax(class_counts)
        dominant_pct = class_counts[dominant_class] / total * 100

        print(
            f"Client {client_id:3d}: {total:5d} samples | "
            f"Dominant class: {dominant_class} ({dominant_pct:.1f}%) | "
            f"Distribution: {class_counts.tolist()}"
        )

    print(f"{'='*60}\n")
