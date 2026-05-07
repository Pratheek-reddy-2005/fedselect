"""
ResNet18 Model for CIFAR-10 (matching FedSelect paper).
"""

import torch
import torch.nn as nn
from torchvision import models


def get_model(dataset_name: str, num_classes: int = 10) -> nn.Module:
    """
    Return ResNet18 model for CIFAR-10.
    Matches the FedSelect paper architecture.
    
    Args:
        dataset_name: "cifar10"
        num_classes: Number of output classes (default: 10)
    
    Returns:
        ResNet18 model adapted for CIFAR-10
    """
    if dataset_name == "cifar10":
        # Use ResNet18 from torchvision
        model = models.resnet18(weights=None)  # Random initialization as per paper
        
        # Modify first conv layer for CIFAR-10 (32x32 images instead of 224x224)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()  # Remove maxpool for small images
        
        # Modify final FC layer for num_classes
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        
        return model
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Use 'cifar10'.")
