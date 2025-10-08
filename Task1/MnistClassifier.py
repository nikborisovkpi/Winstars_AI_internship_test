from abc import ABC, abstractmethod
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import torch
import torch.nn as nn
import torch.optim as optim


# Define an interface for the classifiers
class MnistClassifierInterface(ABC):
    @abstractmethod
    def train(self, X, y):
        pass

    @abstractmethod
    def predict(self, X):
        pass


# Implement Random Forest Classifier
class RandomForestMnist(MnistClassifierInterface):
    def __init__(self):
        self.model = RandomForestClassifier(n_jobs=1)

    def train(self, X, y):
        # Flatten the images for Random Forest
        X_flat = X.reshape(X.shape[0], -1)
        self.model.fit(X_flat, y)

    def predict(self, X):
        X_flat = X.reshape(X.shape[0], -1)
        return self.model.predict(X_flat)


# Implement Feedforward Neural Network using PyTorch
class FeedForwardNN(MnistClassifierInterface):
    def __init__(self):
        self.model = nn.Sequential(
            nn.Linear(28*28, 250),
            nn.LeakyReLU(), 
            nn.Linear(250, 100),
            nn.LeakyReLU(),
            nn.Linear(100, 10),
            nn.LogSoftmax(dim=1)
        )
        self.optimizer = optim.Adam(self.model.parameters())
        self.criterion = nn.CrossEntropyLoss()

    def train(self, X, y):
        # Flatten the images and convert to tensors
        X_flat = torch.tensor(X.reshape(X.shape[0], -1).astype(np.float32))
        y_tensor = torch.tensor(y.astype(np.int64))
        
        # Simple training loop with full batch (for simplicity)
        for epoch in range(30):
            self.optimizer.zero_grad()
            output = self.model(X_flat)
            loss = self.criterion(output, y_tensor)
            loss.backward()
            self.optimizer.step()

            print(f"Epoch:{epoch+1}  loss - {loss.item():.6f}")

    def predict(self, X):
        X_flat = torch.tensor(X.reshape(X.shape[0], -1).astype(np.float32))
        with torch.no_grad():
            output = self.model(X_flat)
            return torch.argmax(output, dim=1).numpy()



# Implement Convolutional Neural Network using PyTorch
class ConvolutionalNN(MnistClassifierInterface):
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2),

            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),

            nn.Linear(128, 10),
            nn.LogSoftmax(dim=1)
        ).to(self.device)

        self.optimizer = optim.Adam(self.model.parameters())
        self.loss_fn = nn.CrossEntropyLoss()


    def train(self, X, y):
        # Add channel dimension and convert to tensors
        X_tensor = torch.tensor(X.astype(np.float32)).unsqueeze(1).to(self.device)
        y_tensor = torch.tensor(y.astype(np.int64)).to(self.device)
        batch_size = 128
        
        # Simple training loop with full batch (for simplicity)
        for epoch in range(30):
            order = np.random.permutation(len(X_tensor))
            for start_index in range(0, len(X_tensor), batch_size):
                self.optimizer.zero_grad()

                batch_indices = order[start_index:start_index + batch_size]
                X_batch = X_tensor[batch_indices].to(self.device)
                y_batch = y_tensor[batch_indices].to(self.device)
                
                output = self.model(X_batch)
                loss = self.loss_fn(output, y_batch)
                loss.backward()
                self.optimizer.step()
            
            print(f"Epoch:{epoch+1}  loss - {loss.item():.6f}")


    def predict(self, X):
        X_tensor = torch.tensor(X.astype(np.float32)).unsqueeze(1).to(self.device)
        with torch.no_grad():
            output = self.model(X_tensor)
            return torch.argmax(output, dim=1).cpu().numpy()



class MnistClassifier:
    def __init__(self, algorithm):
        if algorithm == 'rf':
            self.classifier = RandomForestMnist()
        elif algorithm == 'nn':
            self.classifier = FeedForwardNN()
        elif algorithm == 'cnn':
            self.classifier = ConvolutionalNN()
        else:
            raise ValueError("Invalid algorithm. Choose from 'rf', 'nn', or 'cnn'.")

    def train(self, X, y):
        self.classifier.train(X, y)

    def predict(self, X):
        return self.classifier.predict(X)