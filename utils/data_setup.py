"""
Ensemble CNN for Colon Cancer Detection using Histopathological Images

Module Description:
-------------------
Sets up dataloaders using train directory and test directory
"""

__author__ = "Akshay Kulkarni"
__version__ = "1.0"
__maintainer__ = "Akshay Kulkarni"
__email__ = "akshaykulkarni3467@gmail.com"

import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch

NUM_WORKERS = os.cpu_count()

def create_dataloaders(
    train_dir: str, 
    test_dir: str, 
    transform: transforms.Compose, 
    batch_size: int, 
    seed: int,
    num_workers: int= NUM_WORKERS
):
  
  torch.manual_seed(seed)
  torch.cuda.manual_seed(seed)
  
  train_data = datasets.ImageFolder(train_dir, transform=transform)
  test_data = datasets.ImageFolder(test_dir, transform=transform)

  class_names = train_data.classes

  train_dataloader = DataLoader(
      train_data,
      batch_size=batch_size,
      shuffle=True,
      num_workers=num_workers,
      pin_memory=True,
  )
  
  test_dataloader = DataLoader(
      test_data,
      batch_size=batch_size,
      shuffle=False,
      num_workers=num_workers,
      pin_memory=True,
  )

  return train_dataloader, test_dataloader, class_names