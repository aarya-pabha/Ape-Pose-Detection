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
        self.root_dir = root_dir
        self.transform = transform
        with open(annotation_file, 'r') as f:
            self.annotations = json.load(f)["data"]

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        entry = self.annotations[idx]
        img_path = os.path.join(self.root_dir, entry["file"])
        image = Image.open(img_path).convert("RGB")

        landmarks = torch.tensor(entry["landmarks"], dtype=torch.float32).view(-1, 2)
        width, height = image.size
        landmarks[:, 0] /= width
        landmarks[:, 1] /= height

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
# ResNeXt Model Definition
# ========================
class KeypointResNeXt(nn.Module):
    def __init__(self, num_keypoints=16):
        super(KeypointResNeXt, self).__init__()
        resnext = models.resnext50_32x4d(pretrained=True)
        self.backbone = nn.Sequential(*list(resnext.children())[:-1])
        self.fc = nn.Linear(resnext.fc.in_features, num_keypoints * 2)

    def forward(self, x):
        x = self.backbone(x)           
        x = x.view(x.size(0), -1)      
        x = self.fc(x)                 
        return x.view(-1, 16, 2)       

# ========================
# Training Setup
# ========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = KeypointResNeXt(num_keypoints=16).to(device)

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

    print(f"Epoch [{epoch + 1}/{num_epochs}], "
          f"Train Loss: {avg_train_loss:.4f}, "
          f"Validation Loss: {avg_val_loss:.4f}")
