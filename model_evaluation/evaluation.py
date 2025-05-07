import os
import json
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from bcnn.train import SimpleBaseline

# ========================
# Device and Model Setup
# ========================
# Ensure model is moved to the appropriate device and set to evaluation mode
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleBaseline(num_keypoints=16, pretrained=False)
model.load_state_dict(torch.load("/kaggle/working/simplebaseline_model_v2.pth", map_location=device))
model.to(device)
model.eval()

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
# Image Transform
# ========================
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# ========================
# Dataset Setup
# ========================
base_path = "/kaggle/input/openapepose-medium/data_refined_medium"
datasets = {
    "train": ApePoseDataset(
        os.path.join(base_path, "train"),
        os.path.join(base_path, "annotations/oap_train.json"),
        transform
    ),
    "val": ApePoseDataset(
        os.path.join(base_path, "val"),
        os.path.join(base_path, "annotations/oap_val.json"),
        transform
    ),
    "test": ApePoseDataset(
        os.path.join(base_path, "test"),
        os.path.join(base_path, "annotations/oap_test.json"),
        transform
    ),
}

# ========================
# PCK@0.2 Metric Function
# ========================
def compute_imagewise_pck(preds, gts, threshold=0.2, image_size=256):
    """
    Computes the Percentage of Correct Keypoints (PCK) metric at a given threshold.

    Arguments:
        preds: predicted keypoints, shape (K, 2)
        gts: ground truth keypoints, shape (K, 2)
        threshold: distance threshold as a fraction of image size
        image_size: assumed square image dimension

    Returns:
        image-wise PCK score
    """
    preds_px = preds * image_size
    gts_px = gts * image_size
    dists = torch.norm(preds_px - gts_px, dim=1)  
    ref_len = threshold * image_size
    correct = (dists <= ref_len).float()          
    return correct.mean().item()                  

# ========================
# Evaluation Loop
# ========================
for split, dataset in datasets.items():
    imagewise_scores = []

    for i in tqdm(range(len(dataset)), desc=f"Evaluating {split}"):
        image, gt_keypoints = dataset[i]
        image = image.unsqueeze(0).to(device)      
        gt_keypoints = gt_keypoints.to(device)     

        with torch.no_grad():
            pred_keypoints = model(image)[0].cpu() 

        pck = compute_imagewise_pck(pred_keypoints, gt_keypoints.cpu())
        imagewise_scores.append(pck)

    mean_pck = sum(imagewise_scores) / len(imagewise_scores)
    print(f"{split.upper()} PCK@0.2 (image-wise): {mean_pck:.4f}")
