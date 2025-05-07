import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import json
import os
import torch
import torchvision.transforms as transforms
from bcnn.train import SimpleBaseline

# ========================
# Device and Model Setup
# ========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleBaseline(num_keypoints=16, pretrained=False)
model.load_state_dict(torch.load("/kaggle/working/simplebaseline_model_v2.pth", map_location=device))
model.to(device)
model.eval()

# ========================
# Image Transform
# ========================
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# ========================
# Paths to Test Data
# ========================
test_images_dir = "/kaggle/input/openapepose-medium/data_refined_medium/train"
test_json_path = "/kaggle/input/openapepose-medium/data_refined_medium/annotations/oap_train.json"

# ========================
# Load Annotations
# ========================
with open(test_json_path, 'r') as f:
    test_data = json.load(f)["data"]

# ========================
# Pick and Load a Sample Image
# ========================
entry = test_data[34]
img_path = os.path.join(test_images_dir, entry["file"])

original_img = Image.open(img_path).convert("RGB")
original_width, original_height = original_img.size
resized_img = original_img.resize((256, 256))
img_tensor = transform(resized_img).unsqueeze(0).to(device)

# ========================
# Process Ground Truth Keypoints
# ========================
gt_keypoints = np.array(entry["landmarks"], dtype=np.float32).reshape(-1, 2)
gt_keypoints[:, 0] /= original_width
gt_keypoints[:, 1] /= original_height
gt_keypoints_scaled = gt_keypoints * 256

# ========================
# Model Prediction
# ========================
with torch.no_grad():
    pred = model(img_tensor)                       
    pred_keypoints = pred[0].cpu().numpy()         
    pred_keypoints_scaled = pred_keypoints * 256   

# ========================
# Plot Keypoints
# ========================
img_np = np.array(resized_img)  
plt.figure(figsize=(6, 6))
plt.imshow(img_np)

for (x_gt, y_gt), (x_pred, y_pred) in zip(gt_keypoints_scaled, pred_keypoints_scaled):
    plt.scatter(x_gt, y_gt, c='blue', s=30,
                label='Ground Truth' if 'Ground Truth' not in plt.gca().get_legend_handles_labels()[1] else "")
    plt.scatter(x_pred, y_pred, c='red', s=30, marker='x',
                label='Predictions' if 'Predictions' not in plt.gca().get_legend_handles_labels()[1] else "")

plt.legend()
plt.title("Keypoint Prediction")
plt.axis('off')
plt.tight_layout()

# ========================
# Save Output as SVG
# ========================
output_path = f"/kaggle/working/resnet_keypoints_{os.path.splitext(os.path.basename(entry['file']))[0]}.svg"
plt.savefig(output_path, format='svg')
print(f"SVG saved to: {output_path}")
