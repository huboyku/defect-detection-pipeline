import torch 
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
import numpy as np
import os

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
])

dataset = datasets.ImageFolder("src/data/raw",transform=transform)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size 
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

'''
for i in range(5):
    img, label = dataset[i]
    print(i, img.shape, label, dataset.classes[label])
    if i==1:
        print(img)
print(dataset.samples[:5])
print(len(dataset))
print(dataset.classes)
'''

train_dataloader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=16, shuffle=False)

'''
for images, labels in dataloader:
    print("Batch shape:", images.shape)
    print("Labels:", labels)
    break
'''

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1) #8 feature map
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(16 * 32 * 32, 64)
        self.fc2 = nn.Linear(64, 3)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # (16, 1, 128,128) → (16,8,64,64)
        x = self.pool(F.relu(self.conv2(x)))   # → (16,16,32,32)

        x = torch.flatten(x, 1)                # → (16, 16*32*32)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x
    
model = SimpleCNN()
  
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
        f"Loss: {average_loss:.4f}, "
        f"Accuracy: {accuracy:.4f}"
    )
    
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/simple_cnn.pth")
print("Model saved to models/simple_cnn.pth")
      
# === Validation ===
model.eval()

val_correct = 0
val_total = 0
val_loss = 0.0

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in val_dataloader:
        outputs = model(images)
        loss = criterion(outputs, labels)

        val_loss += loss.item()
        predicted = outputs.argmax(dim=1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy()) 
        
        val_correct += (predicted == labels).sum().item()
        val_total += labels.size(0)

val_accuracy = val_correct / val_total
val_loss = val_loss / len(val_dataloader)

cm = confusion_matrix(all_labels, all_preds)

print("\nConfusion Matrix:")
print(cm) 

print(
    f"Epoch {epoch + 1}/{num_epochs}, "
    f"Train Loss: {average_loss:.4f}, "
    f"Train Acc: {accuracy:.4f}, "
    f"Val Loss: {val_loss:.4f}, "
    f"Val Acc: {val_accuracy:.4f}"
)

