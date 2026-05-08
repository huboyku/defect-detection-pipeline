import torch 
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
import numpy as np
import os
from model import SimpleCNN, ImprovedCNN
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import numpy as np


# dataset = datasets.ImageFolder("src/data/raw",transform=transform)
'''
train_size = int(0.7 * len(dataset))
val_size = int(0.15 * len(dataset))
test_size = len(dataset) - train_size - val_size

generator =  torch.Generator().manual_seed(42)


train_dataset, val_dataset, test_dataset = random_split(
    dataset,
    [train_size, val_size, test_size],
    generator=generator,
)
'''
class CLAHETransform:
    def __init__(self, clip_limit: float = 0.3, tile_grid_size: tuple[int, int] = (8, 8)):
        self.clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=tile_grid_size,
        )

    def __call__(self, image: Image.Image) -> Image.Image:
        image = image.convert("L")
        image_array = np.array(image)

        clahe_array = self.clahe.apply(image_array)

        return Image.fromarray(clahe_array)

train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    #transforms.ColorJitter(brightness=0.3, contrast=0.3),
    CLAHETransform(),
    transforms.ToTensor(),
    #transforms.Normalize(mean=[0.5], std=[0.5]),
])


val_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    CLAHETransform(),
    transforms.ToTensor(),
    #transforms.Normalize(mean=[0.5], std=[0.5]),
])


train_dataset = datasets.ImageFolder(
    "src/data/real/raw/NEU-DET/train/images",
    transform=train_transform,
)

val_dataset = datasets.ImageFolder(
    "src/data/real/raw/NEU-DET/validation/images",
    transform=val_transform,
)

train_dataloader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=16, shuffle=False)
#test_dataloader = DataLoader(test_dataset, batch_size=16, shuffle=False)



def evaluate(model, dataloader, dataset, criterion, experiment_name, save_misclassified=False):
    model.eval()

    correct = 0
    total = 0
    total_loss = 0.0

    all_preds = []
    all_labels = []

    if save_misclassified:
        os.makedirs("misclassified", exist_ok=True)
        save_dir = os.path.join("misclassified", experiment_name)
        os.makedirs(save_dir, exist_ok=True)
        
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(dataloader):
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predicted = outputs.argmax(dim=1)

            if save_misclassified:
                for i in range(len(images)):
                    if predicted[i] != labels[i]:
                        img = images[i].squeeze().cpu().numpy()

                        true_label = dataset.classes[labels[i].item()]
                        pred_label = dataset.classes[predicted[i].item()]

                        filename = (
                            f"batch{batch_idx}_img{i}_"
                            f"true_{true_label}_pred_{pred_label}.png"
                        )
                        path = os.path.join(save_dir, filename)

                        plt.imsave(path, img, cmap="gray")

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    cm = confusion_matrix(all_labels, all_preds)

    return avg_loss, accuracy, cm


model = ImprovedCNN()
  
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr =0.001)

num_epochs = 5

for epoch in range(num_epochs):
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_dataloader:
        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        predicted = outputs.argmax(dim=1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    average_loss = total_loss / len(train_dataloader)
    accuracy = correct / total

    print(
        f"Epoch {epoch + 1}/{num_epochs}, "
        f"Train Loss: {average_loss:.4f}, "
        f"Train Accuracy: {accuracy:.4f}"
    )
    
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/improved_cnn_neu.pth")
print("Model saved to models/improved_cnn.pth")
      
# === Validation ===

experiment_name = "improved_CLAHE"

val_loss, val_accuracy, val_cm = evaluate(
    model,
    val_dataloader,
    val_dataset,
    criterion,
    experiment_name,
    save_misclassified=True,
)
print("\nValidation Confusion Matrix:")
print(val_cm)

print(
    f"Train Loss: {average_loss:.4f}, "
    f"Train Acc: {accuracy:.4f}, "
    f"Val Loss: {val_loss:.4f}, "
    f"Val Acc: {val_accuracy:.4f}"
)


print("Class order:", train_dataset.classes)
print("Class to index:", train_dataset.class_to_idx) 

print("Train size:", len(train_dataset))
print("Val size:", len(val_dataset))

