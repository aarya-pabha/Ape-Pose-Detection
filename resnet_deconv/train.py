import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import torch.nn.functional as F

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
# Heatmap Generator
# ========================
def generate_heatmaps(keypoints, heatmap_size=64, sigma=2):
    B, K, _ = keypoints.shape
    H, W = heatmap_size, heatmap_size
    heatmaps = torch.zeros((B, K, H, W), device=keypoints.device)
    tmp_size = sigma * 3

    for b in range(B):
        for k in range(K):
            x, y = keypoints[b, k]
            if x < 0 or y < 0 or x > 1 or y > 1:
                continue
            mu_x = int(x * W)
            mu_y = int(y * H)

            ul = [max(0, mu_x - tmp_size), max(0, mu_y - tmp_size)]
            br = [min(W, mu_x + tmp_size + 1), min(H, mu_y + tmp_size + 1)]

            size = 2 * tmp_size + 1
            x_range = torch.arange(ul[0], br[0], device=keypoints.device)
            y_range = torch.arange(ul[1], br[1], device=keypoints.device)
            y_grid, x_grid = torch.meshgrid(y_range, x_range, indexing='ij')

            g = torch.exp(-((x_grid - mu_x)**2 + (y_grid - mu_y)**2) / (2 * sigma**2))
            heatmaps[b, k, ul[1]:br[1], ul[0]:br[0]] = g

    return heatmaps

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
# ResNet-Deconv Model
# ========================
class HeatmapKeypointResNet50(nn.Module):
    def __init__(self, num_keypoints=16, heatmap_size=64):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.heatmap_size = heatmap_size

        resnet = models.resnet50(pretrained=True)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])  

        self.head = nn.Sequential(
            nn.ConvTranspose2d(2048, 256, kernel_size=4, stride=2, padding=1),  
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1),  
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(256, num_keypoints, kernel_size=4, stride=2, padding=1)  
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.head(x)
        return x 

# ========================
# Training Setup
# ========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HeatmapKeypointResNet50(num_keypoints=16, heatmap_size=64).to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# ========================
# Training and Validation Loop
# ========================
num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0

    for images, keypoints in train_loader:
        images = images.to(device)
        keypoints = keypoints.to(device)

        keypoints_norm = keypoints.clone()
        keypoints_norm[..., 0] /= images.shape[3]
        keypoints_norm[..., 1] /= images.shape[2]

        target_heatmaps = generate_heatmaps(keypoints_norm, heatmap_size=64, sigma=2)

        outputs = model(images) 
        loss = criterion(outputs, target_heatmaps)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, keypoints in val_loader:
            images = images.to(device)
            keypoints = keypoints.to(device)

            keypoints_norm = keypoints.clone()
            keypoints_norm[..., 0] /= images.shape[3]
            keypoints_norm[..., 1] /= images.shape[2]

            target_heatmaps = generate_heatmaps(keypoints_norm, heatmap_size=64, sigma=2)

            outputs = model(images)
            loss = criterion(outputs, target_heatmaps)
            val_loss += loss.item()

    avg_val_loss = val_loss / len(val_loader)

    print(f"Epoch [{epoch + 1}/{num_epochs}], "
          f"Train Loss: {avg_train_loss:.4f}, "
          f"Validation Loss: {avg_val_loss:.4f}")
