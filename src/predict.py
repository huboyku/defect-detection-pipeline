import torch

from model import SimpleCNN
from torchvision import transforms
from torchvision import transforms
from PIL import Image


classes = ["normal", "scratch", "spot"]

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

model = SimpleCNN()
model.load_state_dict(torch.load("models/simple_cnn.pth"))
model.eval()

image_path = "src/data/raw/spot/spot_0.png"

image = Image.open(image_path)
image = transform(image)
image = image.unsqueeze(0)


with torch.no_grad():
    outputs = model(image)
    
    probs = torch.softmax(outputs, dim=1)

    predicted_idx = outputs.argmax(dim=1).item()
    confidence = probs[0][predicted_idx].item()

print(f"Image: {image_path}")
print(f"Prediction: {classes[predicted_idx]}")
print(f"Confidence: {confidence:.4f}")


