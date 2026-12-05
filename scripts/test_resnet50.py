
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path

# 1. Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 2. Load pretrained ResNet50
weights = models.ResNet50_Weights.DEFAULT
model = models.resnet50(weights=weights)

# Remove the final classification layer
model.fc = nn.Identity()

model = model.to(device)
model.eval()

# 3. Image preprocessing
preprocess = weights.transforms()

# 4. Load one ePillID image
image_path = Path(
    "/home/deep/MedicineAI/datasets/ePillID/ePillID_data/"
    "classification_data/fcn_mix_weight/dc_224/0.jpg"
)

image = Image.open(image_path).convert("RGB")
image_tensor = preprocess(image).unsqueeze(0).to(device)

# 5. Extract features
with torch.inference_mode():
    features = model(image_tensor)

# 6. Display results
print("\n========== RESNET50 TEST ==========")
print("Image:", image_path.name)
print("Input shape:", tuple(image_tensor.shape))
print("Feature shape:", tuple(features.shape))
print("Feature dimension:", features.shape[1])
print("Device:", features.device)
print("Feature vector sample:", features[0, :10].cpu().numpy())

print("\nResNet50 feature extraction successful!")
