#!/usr/bin/env python3
"""
Train Helformer model using prepared data.
"""

import torch
from torch.utils.data import TensorDataset, DataLoader, random_split
import numpy as np
from helformer_model import HelformerModel, train_helformer

def main():
    # Load data
    X = np.load("models/helformer_X.npy")
    y_dir = np.load("models/helformer_y_dir.npy")
    y_conf = np.load("models/helformer_y_conf.npy")

    # Convert to tensors
    X_t = torch.FloatTensor(X)          # shape: (n_samples, 100, 5)
    y_dir_t = torch.LongTensor(y_dir)
    y_conf_t = torch.FloatTensor(y_conf)

    # Create dataset
    dataset = TensorDataset(X_t, y_dir_t, y_conf_t)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)

    # Train (this function saves the best model to models/helformer_best.pth)
    model = train_helformer(train_loader, val_loader, epochs=50, device='cpu')
    print("Training complete. Model saved to models/helformer_best.pth")

if __name__ == "__main__":
    main()