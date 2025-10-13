import numpy as np     
import pandas as pd    
import matplotlib.pyplot as plt  

import torch          
import torchvision    
import torch.nn as nn  
import torch.optim as optim 
import torch.nn.functional as f 

from PIL import Image  
from torchvision import datasets, transforms  
from torch.utils.data import DataLoader, random_split  
from tqdm import tqdm  
import argparse       
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay  


# Define a custom transform for opening and converting to RGB
class ConvertRGB:
    def __call__(self, img_path):
        return img_path.convert("RGB") if img_path.mode != "RGB" else img_path

# transform and normalize the data.
transform_norm = transforms.Compose(
    [
        ConvertRGB(),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.RandomRotation(45),
        # mean and std for normalization were calculated in EDA notebook 
        transforms.Normalize([0.5178, 0.5005, 0.4127], [0.2659, 0.2610, 0.2785])
    ]
)



def main(args):
    # Load the dataset
    home_dir = "animals10/raw-img"
    norm_dataset = datasets.ImageFolder(home_dir, transform_norm)
    # split the dataset
    train_dataset, val_dataset = random_split(norm_dataset, [0.8, 0.2])
    # Create a dataloader.
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load a pre-trained model
    model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.DEFAULT)
    in_features = model.fc.in_features
    for params in model.parameters():
        params.requires_grad = False

    # Replace the final layer
    classifier = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(), 
        nn.Dropout(),
        nn.Linear(256, 10),
    )
    model.fc = classifier
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters())
    best_val_loss = float("inf")
    early_stop = 7 # stop training if val_loss does not improve for 7 epochs 
    early_stop_counter = 0
    train_losses, val_losses, val_accuracies = [], [], []


    for epoch in range(1, args.epochs):
        # ========== Model training ========== 
        model.train()
        running_train_loss = 0.0

         # === Training phase ===
        train_progress = tqdm(train_loader, desc=f"Epoch [{epoch}/{args.epochs}] Training", leave=False)
        for data, label in train_progress:
            optimizer.zero_grad()
            data, label = data.to(device), label.to(device)
            output = model(data)
            loss = criterion(output, label)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * data.size(0)
        train_loss = running_train_loss / len(train_loader.dataset)


       # === Validation phase ===
        model.eval()
        total_loss, total_correct = 0.0, 0
        all_preds, all_labels = [], []
        val_progress = tqdm(val_loader, desc=f"Epoch [{epoch}/{args.epochs}] Validation", leave=False)

        with torch.no_grad():
            for imgs, labels in val_progress:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)

                loss = criterion(outputs, labels)
                total_loss += loss.item() * imgs.size(0)
                preds = torch.argmax(outputs, dim=1)
                total_correct += torch.sum(preds == labels).item()

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_loss = total_loss / len(val_loader.dataset)
        val_acc = total_correct / len(val_loader.dataset)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        # === Epoch summary ===
        tqdm.write(f"Epoch {epoch:03d}/{args.epochs:03d} "
                   f"Train Loss: {train_loss:.4f} "
                   f"Val Loss: {val_loss:.4f} "
                   f"Val Acc: {val_acc*100:.2f}% \n")


        # Implementing the early stopping and checkpointing
        if early_stop_counter != early_stop:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                # Create the checkpoint
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "loss": best_val_loss
                    }, args.output_path
                )

                tqdm.write(f"Checkpoint saved (val_loss={val_loss:.4f})")
                early_stop_counter = 0
            else:
                early_stop_counter += 1
        else:
            tqdm.write(f"Early stopping triggered after {epoch} epochs")
            break
    

    # List of class names for plot
    classes = ['dog', 'horse', 'elephant', 'butterfly', 'chicken', 
               'cat', 'cow', 'sheep', 'spider', 'squirrel']

    # Loss function plot
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss", linewidth=2)
    plt.plot(val_losses, label="Validation Loss", linewidth=2)
    plt.title("Training and Validation Losses")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("loss_plot.png")

    # Confusion matrix plot
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(classes))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    plt.figure(figsize=(8, 8))
    disp.plot(cmap="Blues", xticks_rotation=45, colorbar=False)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")



if __name__ == "__main__":
    # Argument parsing
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--output_path', type=str, default='./CNN_model.pth')
    args = parser.parse_args()
    main(args)