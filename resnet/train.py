import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

# ========================
# Dataset Definition
# ========================
class ApePoseDataset(Dataset):
    def __init__(self, root_dir, annotation_file, transform=None):
        """
        Args:
            root_dir (str): Root directory containing images
            annotation_file (str): Path to JSON annotation file
            transform (callable, optional): Optional image transformation
        """
        self.root_dir = root_dir
        self.transform = transform
        with open(annotation_file, 'r') as f:
            self.annotations = json.load(f)["data"]

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        """
        Returns:
            image (Tensor): Transformed image
            landmarks (Tensor): Normalized keypoints (K, 2)
        """
        entry = self.annotations[idx]
        img_path = os.path.join(self.root_dir, entry["file"])
        image = Image.open(img_path).convert("RGB")

        landmarks = torch.tensor(entry["landmarks"], dtype=torch.float32).view(-1, 2)
        width, height = image.size
        landmarks[:, 0] /= width  # Normalize x
        landmarks[:, 1] /= height  # Normalize y

        if self.transform:
            image = self.transform(image)

        return image, landmarks

# ========================
# Transform and DataLoaders
# ========================
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

train_dataset = ApePoseDataset(
    root_dir="/kaggle/input/openapepose-medium/data_refined_medium/train",
    annotation_file="/kaggle/input/openapepose-medium/data_refined_medium/annotations/oap_train.json",
    transform=transform
)

val_dataset = ApePoseDataset(
    root_dir="/kaggle/input/openapepose-medium/data_refined_medium/val",
    annotation_file="/kaggle/input/openapepose-medium/data_refined_medium/annotations/oap_val.json",
    transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# ========================
# ResNet-based Keypoint Model
# ========================
class KeypointResNet(nn.Module):
    def __init__(self, num_keypoints=16):
        """
        ResNet-based keypoint regression model.
        """
        super(KeypointResNet, self).__init__()
        resnet = models.resnet50(pretrained=True)
        self.resnet = nn.Sequential(*list(resnet.children())[:-1])  # Remove avgpool + fc
        self.fc = nn.Linear(resnet.fc.in_features, num_keypoints * 2)  # Predict x,y for each keypoint

    def forward(self, x):
        x = self.resnet(x)          # (B, 2048, 1, 1)
        x = x.view(x.size(0), -1)   # Flatten to (B, 2048)
        x = self.fc(x)              # (B, K*2)
        return x.view(-1, 16, 2)    # (B, K, 2)

# ========================
# Training Setup
# ========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = KeypointResNet(num_keypoints=16).to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# ========================
# Training and Validation Loop
# ========================
num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0

    for images, landmarks in train_loader:
        images = images.to(device)
        landmarks = landmarks.to(device)

        optimizer.zero_grad()
        outputs = model(images)

        loss = criterion(outputs.view(-1, 32), landmarks.view(-1, 32))
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, landmarks in val_loader:
            images = images.to(device)
            landmarks = landmarks.to(device)

            outputs = model(images)
            loss = criterion(outputs.view(-1, 32), landmarks.view(-1, 32))
            val_loss += loss.item()

    avg_val_loss = val_loss / len(val_loader)

    print(f"Epoch [{epoch+1}/{num_epochs}], "
          f"Train Loss: {avg_train_loss:.4f}, "
          f"Validation Loss: {avg_val_loss:.4f}")
