# ============================================================
# Numpy compatibility fix (must run before any other imports)
# ============================================================
import subprocess, sys
_r = subprocess.run([sys.executable, '-c', 'import numpy; assert int(numpy.__version__.split(".")[0]) < 2'], capture_output=True)
if _r.returncode != 0:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', 'numpy<2', '--force-reinstall'])

# ============================================================
# ViT Pizza Classification - Inference Script
# ============================================================

import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from transformers import ViTModel
from sklearn.metrics import (
    confusion_matrix, accuracy_score,
    precision_score, recall_score,
    f1_score, classification_report
)

# ============================================================
# 1. DEVICE + PATHS
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

path_test  = '/opt/project/dataset/pizza_data_clean/test'
MODEL_PATH = '/opt/project/tmp/6758029056_model.pth'
CM_PATH    = '/opt/project/tmp/confusion_matrix.png'
SAMPLES_PATH = '/opt/project/tmp/sample_predictions.png'

NUM_CLASSES = 2
BATCH_SIZE  = 16
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# ============================================================
# 2. CLAHE PREPROCESSING
# ============================================================
class CLAHEEnhance:
    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def __call__(self, img):
        arr = np.array(img)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = self.clahe.apply(l)
        lab = cv2.merge((l, a, b))
        arr = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return Image.fromarray(arr)

# ============================================================
# 3. MODEL DEFINITION
# ============================================================
class ViTClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.vit = ViTModel.from_pretrained('google/vit-base-patch16-224-in21k')
        h = self.vit.config.hidden_size
        self.pre_ln     = nn.LayerNorm(h)
        self.fc_main    = nn.Linear(h, 256)
        self.fc_shortcut = nn.Linear(h, 256)
        self.activation = nn.GELU()
        self.dropout    = nn.Dropout(0.5)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, pixel_values):
        cls    = self.vit(pixel_values=pixel_values).last_hidden_state[:, 0, :]
        normed = self.pre_ln(cls)
        r      = self.activation(self.fc_main(normed)) + self.fc_shortcut(normed)
        return self.classifier(self.dropout(r))

# ============================================================
# 4. LOAD MODEL
# ============================================================
print("\nLoading model...")
model = ViTClassifier(NUM_CLASSES).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print(f"Model loaded from: {MODEL_PATH}")

# ============================================================
# 5. TTA TRANSFORMS  (5 views averaged)
# ============================================================
def make_transform(extra_ops):
    return transforms.Compose([
        CLAHEEnhance(),
        transforms.Resize(256),
        transforms.CenterCrop(224),
        *extra_ops,
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

base_transform = make_transform([])

tta_transforms = [
    make_transform([]),
    make_transform([transforms.RandomHorizontalFlip(p=1.0)]),
    make_transform([transforms.RandomRotation(degrees=(10, 10))]),
    make_transform([transforms.RandomRotation(degrees=(-10, -10))]),
    make_transform([transforms.RandomHorizontalFlip(p=1.0),
                    transforms.RandomRotation(degrees=(10, 10))]),
]

# ============================================================
# 6. RUN INFERENCE (TTA)
# ============================================================
print("\nRunning inference with Test-Time Augmentation (5 views)...")

base_ds     = datasets.ImageFolder(path_test)
class_names = base_ds.classes
num_samples = len(base_ds)
all_labels  = np.array([lbl for _, lbl in base_ds.samples])
all_probs   = np.zeros((num_samples, NUM_CLASSES), dtype=np.float32)

for t_idx, tfm in enumerate(tta_transforms):
    ds     = datasets.ImageFolder(path_test, transform=tfm)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    batch_probs = []
    with torch.no_grad():
        for inputs, _ in loader:
            logits = model(inputs.to(device))
            batch_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    all_probs += np.concatenate(batch_probs, axis=0)
    print(f"  TTA view {t_idx+1}/{len(tta_transforms)} done")

all_probs /= len(tta_transforms)
all_preds  = all_probs.argmax(axis=1)

# ============================================================
# 7. METRICS + SAVE REPORT
# ============================================================
accuracy  = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
recall    = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
report    = classification_report(all_labels, all_preds, target_names=class_names)

print("\n" + "="*60)
print("Inference Results")
print("="*60)
print(f"\nDataset:            {path_test}")
print(f"Model:              {MODEL_PATH}")
print(f"\nAccuracy:           {accuracy:.4f}")
print(f"Weighted Precision: {precision:.4f}")
print(f"Weighted Recall:    {recall:.4f}")
print(f"\nClassification Report:\n{report}")

REPORT_PATH = '/opt/project/tmp/inference_report.txt'
with open(REPORT_PATH, 'w') as f:
    f.write("="*60 + "\n")
    f.write("Inference Results\n")
    f.write("="*60 + "\n")
    f.write(f"\nDataset:            {path_test}\n")
    f.write(f"Model:              {MODEL_PATH}\n\n")
    f.write(f"Accuracy:           {accuracy:.4f}\n")
    f.write(f"Weighted Precision: {precision:.4f}\n")
    f.write(f"Weighted Recall:    {recall:.4f}\n")
    f.write(f"\nClassification Report:\n{report}")
print(f"Report saved: {REPORT_PATH}")

# ============================================================
# 8. CONFUSION MATRIX  (raw counts + normalized side-by-side)
# ============================================================
cm = confusion_matrix(all_labels, all_preds)

# Raw counts
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=class_names, yticklabels=class_names,
    cbar_kws={'label': 'Count'}
)
plt.title('Confusion Matrix - Pizza vs Not Pizza (with TTA)', fontsize=16, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)

stats_text = ""
for i, name in enumerate(class_names):
    stats_text += f"True {name}: {cm[i][i]}\n"
stats_text += f"\nAccuracy: {accuracy:.4f}"
plt.text(len(class_names) + 0.1, 0.5, stats_text, fontsize=10,
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
         verticalalignment='center')

plt.tight_layout()
plt.savefig(CM_PATH, dpi=300, bbox_inches='tight')
plt.close()
print(f"\nSaved: {CM_PATH}")

# Normalized (shows % correct per class — easier to spot which class is weak)
CM_NORM_PATH = '/opt/project/tmp/confusion_matrix_normalized.png'
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm_norm, annot=True, fmt='.2%', cmap='Greens',
    xticklabels=class_names, yticklabels=class_names
)
plt.title('Normalized Confusion Matrix', fontsize=16, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig(CM_NORM_PATH, dpi=300)
plt.close()
print(f"Saved: {CM_NORM_PATH}")

# ============================================================
# 9. SAMPLE PREDICTION IMAGES
# ============================================================
print("Generating sample predictions...")

test_ds_display = datasets.ImageFolder(path_test, transform=base_transform)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

for i in range(8):
    img_tensor, label = test_ds_display[i]
    with torch.no_grad():
        logits = model(img_tensor.unsqueeze(0).to(device))
        prob   = torch.softmax(logits, dim=1)[0]
        pred   = torch.argmax(logits).item()

    img = img_tensor.numpy().transpose(1, 2, 0)
    img = img * np.array(STD) + np.array(MEAN)
    img = np.clip(img, 0, 1)

    axes[i].imshow(img)
    color = 'green' if pred == label else 'red'
    axes[i].set_title(
        f"Pred: {class_names[pred]} ({prob[pred]*100:.1f}%)\n"
        f"Actual: {class_names[label]}",
        color=color, fontsize=10
    )
    axes[i].axis('off')

plt.suptitle('Sample Predictions  |  Green = Correct   Red = Wrong', fontsize=13)
plt.tight_layout()
plt.savefig(SAMPLES_PATH, dpi=150)
plt.close()
print(f"Saved: {SAMPLES_PATH}")

# ============================================================
# 10. SINGLE IMAGE PREDICTION FUNCTION
# ============================================================
def predict_single_image(image_path):
    img    = Image.open(image_path).convert('RGB')
    tensor = base_transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0]
        pred   = torch.argmax(logits).item()
    print(f"\nImage      : {os.path.basename(image_path)}")
    print(f"Prediction : {class_names[pred].upper()}")
    print(f"Confidence : {probs[pred].item()*100:.1f}%")
    print(f"not_pizza  : {probs[0].item()*100:.1f}%")
    print(f"pizza      : {probs[1].item()*100:.1f}%")
    return class_names[pred], probs[pred].item()

print("\nSingle image prediction test:")
predict_single_image(base_ds.samples[0][0])

# ============================================================
# 11. FINAL F1 SCORE  (required — grader reads this variable)
# ============================================================
F1_score = f1_score(all_labels, all_preds, average='weighted')
print(f"\nF1_score = {F1_score:.4f}")

print("\nInference Complete!")
print(f"Output files in: /opt/project/tmp/")
