import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import torch.nn as nn
import torchvision.models as models

# ========================
# Dataset Definition
# ========================
class ApePoseDataset(Dataset):
    def __init__(self, root_dir, annotation_file, transform=None):
        """
        Args:
            root_dir (str): Root directory of images
            annotation_file (str): Path to JSON file with annotations
            transform (callable, optional): Transform to be applied on a sample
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

        # Normalize keypoints to [0, 1]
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
# CNN-based Keypoint Model
# ========================
class SimpleBaseline(nn.Module):
    def __init__(self, num_keypoints, pretrained=True):
        """
        Args:
            num_keypoints (int): Number of keypoints to predict
            pretrained (bool): Use pretrained ResNet50 as backbone
        """
        super(SimpleBaseline, self).__init__()
        resnet = models.resnet50(pretrained=pretrained)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])  
        self.deconv_layers = self._make_deconv_layer()
        self.final_layer = nn.Conv2d(256, num_keypoints * 2, kernel_size=1)  

    def _make_deconv_layer(self, num_layers=3, num_filters=256):
        layers = []
        for i in range(num_layers):
            layers.append(
                nn.ConvTranspose2d(
                    in_channels=2048 if i == 0 else num_filters,
                    out_channels=num_filters,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    output_padding=0,
                    bias=False
                )
            )
            layers.append(nn.BatchNorm2d(num_filters))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        """
        Returns:
            Tensor of shape (B, K, 2) with predicted normalized keypoints
        """
        x = self.backbone(x)
        x = self.deconv_layers(x)
        x = self.final_layer(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1, 2)
        x = torch.sigmoid(x) 
        return x

# ========================
# Training Setup
# ========================
num_keypoints = 16
model = SimpleBaseline(num_keypoints=num_keypoints, pretrained=True)

for param in model.backbone.parameters():
    param.requires_grad = False

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
model.to(device)

# ========================
# Training and Validation Loop
# ========================
num_epochs = 5
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for batch_idx, (images, keypoints) in enumerate(train_loader):
        images = images.to(device)
        keypoints = keypoints.to(device)

        outputs = model(images)  
        loss = criterion(outputs, keypoints)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        if (batch_idx + 1) % 100 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Step [{batch_idx+1}], Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}], Average Loss: {avg_loss:.4f}")
