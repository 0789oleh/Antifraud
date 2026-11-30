import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.neuro_symbolic import NeuroSymbolicFraudModel


class Trainer:
    def __init__(
        self,
        model: NeuroSymbolicFraudModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        lr: float = 1e-3,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.criterion = torch.nn.BCELoss()
        # Optimizer updates dicretizators limits and rules parameters
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        
        # BCEWithLogitsLoss more stable, but we have Sigmoid on output,
        # so we use BCELoss
        self.criterion = nn.BCELoss()

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        
        for X_batch, y_batch in self.train_loader:
            X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
            
            self.optimizer.zero_grad()
            probs, _ = self.model(X_batch)
            loss = self.criterion(probs, y_batch)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item() * X_batch.size(0)
            
        return total_loss / len(self.train_loader.dataset)

    def validate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
    
        with torch.no_grad():
            for X_batch, y_batch in self.val_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                probs, _ = self.model(X_batch)
            
                # Убедимся, что формы совпадают (batch, 1) и (batch, 1)
                loss = self.criterion(probs, y_batch)
            
                # Умножаем на размер батча, чтобы потом усреднить
                total_loss += loss.item() * X_batch.size(0)
                total_samples += X_batch.size(0)
            
        # Защита от деления на ноль
        if total_samples == 0:
            return 0.0
        
        return total_loss / total_samples

    def fit(self, epochs: int = 5):
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch()
            val_loss = self.validate()
            print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")