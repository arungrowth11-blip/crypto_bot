"""
Helformer: Holt-Winters + Transformer Hybrid for Time Series Forecasting
Based on research from Springer Journal of Big Data
"""

import torch
import torch.nn as nn
import numpy as np

class HoltWintersComponent(nn.Module):
    """Holt-Winters exponential smoothing component"""
    def __init__(self, seq_len, pred_len=1):
        super().__init__()
        # Learnable smoothing parameters
        self.alpha = nn.Parameter(torch.tensor(0.5))  # level
        self.beta = nn.Parameter(torch.tensor(0.3))   # trend
        self.gamma = nn.Parameter(torch.tensor(0.2))  # seasonality
        self.seasonal_period = 24  # 24-hour cycle for 1h data
        
    def forward(self, x):
        # x shape: (batch, seq_len, features)
        batch, seq_len, feat = x.shape
        
        # Simple decomposition (actual HW would iterate; this is a batched approximation)
        # Level: moving average
        level = torch.mean(x, dim=1, keepdim=True)
        
        # Trend: difference
        trend = x[:, 1:] - x[:, :-1]
        trend = torch.cat([trend, trend[:, -1:]], dim=1)
        
        # Seasonal: deviation from level
        seasonal = x - level
        
        # Weighted combination
        output = (self.alpha * level + 
                  self.beta * trend + 
                  self.gamma * seasonal)
        return output


class HelformerModel(nn.Module):
    """
    Helformer: Transformer with Holt-Werts preprocessing
    Input shape: (batch, seq_len, features) where features = [open, high, low, close, volume, ...]
    Output: direction (LONG/SHORT) and confidence
    """
    def __init__(self, input_dim=6, d_model=256, n_heads=8, n_layers=4, dropout=0.1):
        super().__init__()
        self.hw = HoltWintersComponent(seq_len=100)
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # Positional encoding (learnable)
        self.pos_encoder = nn.Embedding(100, d_model)  # max sequence length 100
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=512,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Output heads
        self.direction_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2)  # LONG/SHOT
        )
        self.confidence_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # x shape: (batch, seq_len, input_dim)
        batch, seq_len, _ = x.shape
        
        # Apply Holt-Winters decomposition
        x_hw = self.hw(x)
        
        # Project to model dimension
        x_proj = self.input_proj(x_hw)
        
        # Add positional encoding
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        pos_enc = self.pos_encoder(positions)
        x_proj = x_proj + pos_enc
        
        # Transformer
        x_trans = self.transformer(x_proj)
        
        # Take last timestep
        x_last = x_trans[:, -1, :]
        
        # Predictions
        direction_logits = self.direction_head(x_last)  # (batch, 2)
        confidence = self.confidence_head(x_last)       # (batch, 1)
        
        return direction_logits, confidence


def train_helformer(train_loader, val_loader, epochs=50, lr=0.001, device='cpu'):
    """Training function for Helformer"""
    model = HelformerModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    criterion_dir = nn.CrossEntropyLoss()
    criterion_conf = nn.MSELoss()
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for batch_x, batch_y_dir, batch_y_conf in train_loader:
            batch_x = batch_x.to(device)
            batch_y_dir = batch_y_dir.to(device)
            batch_y_conf = batch_y_conf.to(device).float()
            
            optimizer.zero_grad()
            dir_logits, conf_pred = model(batch_x)
            
            loss_dir = criterion_dir(dir_logits, batch_y_dir)
            loss_conf = criterion_conf(conf_pred.squeeze(), batch_y_conf)
            loss = loss_dir + 0.5 * loss_conf
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y_dir, batch_y_conf in val_loader:
                batch_x = batch_x.to(device)
                batch_y_dir = batch_y_dir.to(device)
                batch_y_conf = batch_y_conf.to(device).float()
                
                dir_logits, conf_pred = model(batch_x)
                loss_dir = criterion_dir(dir_logits, batch_y_dir)
                loss_conf = criterion_conf(conf_pred.squeeze(), batch_y_conf)
                loss = loss_dir + 0.5 * loss_conf
                val_loss += loss.item()
        
        scheduler.step(val_loss)
        
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss/len(train_loader):.4f}, Val Loss: {val_loss/len(val_loader):.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "models/helformer_best.pth")
    
    return model