# GPU
import subprocess, sys
_r = subprocess.run([sys.executable, '-c', 'import numpy; assert int(numpy.__version__.split(".")[0]) < 2'], capture_output=True)
if _r.returncode != 0:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', 'numpy<2', '--force-reinstall'])

import os
import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from torch.cuda.amp import autocast, GradScaler
from torchvision import datasets, transforms
from transformers import ViTModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from PIL import Image
import cv2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = '/opt/project/dataset/pizza_data_clean'
MODEL_SAVE_PATH = '/opt/project/tmp/6758029056_model.pth'
NUM_CLASSES = 2
BATCH_SIZE = 16
NUM_EPOCHS = 30
VAL_FRACTION = 0.15
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)


# ---------- Image enhancement (CLAHE: contrast enhancement) ----------
class CLAHEEnhance:
    """Apply Contrast Limited Adaptive Histogram Equalization on the L channel of LAB."""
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


# ---------- Transforms ----------
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

train_transforms = transforms.Compose([
    CLAHEEnhance(),
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
    transforms.RandomGrayscale(p=0.1),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

val_transforms = transforms.Compose([
    CLAHEEnhance(),
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


# ---------- Datasets (stratified train/val split from the train folder) ----------
full_train = datasets.ImageFolder(os.path.join(DATA_DIR, 'train'))
targets = [label for _, label in full_train.samples]
train_idx, val_idx = train_test_split(
    list(range(len(full_train))),
    test_size=VAL_FRACTION,
    stratify=targets,
    random_state=SEED,
)

train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, 'train'), transform=train_transforms)
val_ds = datasets.ImageFolder(os.path.join(DATA_DIR, 'train'), transform=val_transforms)
train_loader = DataLoader(Subset(train_ds, train_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(Subset(val_ds, val_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

# Class weights (from training split only)
train_targets = [targets[i] for i in train_idx]
class_counts = [train_targets.count(i) for i in range(NUM_CLASSES)]
total = sum(class_counts)
class_weights = torch.tensor([total / c for c in class_counts], dtype=torch.float).to(device)
print(f'Train: {len(train_idx)}  Val: {len(val_idx)}  Class weights: {class_weights.tolist()}')


# ---------- Model: ViT + custom head with Pre-LN + residual ----------
class ViTClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.vit = ViTModel.from_pretrained('google/vit-base-patch16-224-in21k')
        hidden_size = self.vit.config.hidden_size  # 768

        # Freeze all ViT params
        for p in self.vit.parameters():
            p.requires_grad = False

        # Unfreeze last 2 encoder blocks + final layernorm for domain adaptation
        for layer in self.vit.encoder.layer[-2:]:
            for p in layer.parameters():
                p.requires_grad = True
        for p in self.vit.layernorm.parameters():
            p.requires_grad = True

        # Pre-LN custom head (LayerNorm BEFORE dense block)
        self.pre_ln = nn.LayerNorm(hidden_size)
        self.fc_main = nn.Linear(hidden_size, 256)
        self.fc_shortcut = nn.Linear(hidden_size, 256)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, pixel_values):
        out = self.vit(pixel_values=pixel_values)
        cls = out.last_hidden_state[:, 0, :]      # [B, 768]
        normed = self.pre_ln(cls)                  # PRE-LN
        residual = self.activation(self.fc_main(normed)) + self.fc_shortcut(normed)  # F(x) + x
        residual = self.dropout(residual)
        return self.classifier(residual)


model = ViTClassifier(NUM_CLASSES).to(device)

# Differential learning rates
backbone_params = [p for p in model.vit.parameters() if p.requires_grad]
head_params = (list(model.pre_ln.parameters())
               + list(model.fc_main.parameters())
               + list(model.fc_shortcut.parameters())
               + list(model.classifier.parameters()))

optimizer = optim.AdamW([
    {'params': backbone_params, 'lr': 1e-4},
    {'params': head_params, 'lr': 1e-3},
], weight_decay=1e-4)

# Label smoothing = 0.1 (reduces overconfidence)
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
scaler = GradScaler()


# ---------- Training / validation loop ----------
def evaluate(loader):
    model.eval()
    all_preds, all_labels = [], []
    running_loss = 0.0
    total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            running_loss += loss.item() * inputs.size(0)
            total += inputs.size(0)
    val_loss = running_loss / total
    val_f1   = f1_score(all_labels, all_preds, average='weighted')
    return val_f1, val_loss


# History lists for training graph
history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_f1': []}

best_val_f1 = 0.0
for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    running_correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()

        with autocast():
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * inputs.size(0)
        running_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += inputs.size(0)

    scheduler.step()

    train_loss = running_loss / total
    train_acc  = running_correct / total
    val_f1, val_loss = evaluate(val_loader)

    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_f1'].append(val_f1)

    print(f'Epoch {epoch+1:02d}/{NUM_EPOCHS} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} | val_loss={val_loss:.4f} val_F1={val_f1:.4f} | {datetime.datetime.now().strftime("%H:%M:%S")}')

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f'  -> Saved new best model (val F1 = {val_f1:.4f})')

print(f'\nTraining complete. Best val F1 = {best_val_f1:.4f}')
print(f'Model saved at: {MODEL_SAVE_PATH}')

# ============================================================
# TRAINING GRAPH  (download via FileZilla to check overfitting)
# ============================================================
epochs_range = range(1, NUM_EPOCHS + 1)

plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.plot(epochs_range, history['train_acc'], label='Train Accuracy')
plt.plot(epochs_range, history['val_f1'],   label='Val F1')
plt.title('Accuracy / F1 per Epoch', fontsize=13)
plt.xlabel('Epoch')
plt.ylabel('Score')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(epochs_range, history['train_loss'], label='Train Loss')
plt.plot(epochs_range, history['val_loss'],   label='Val Loss')
plt.title('Loss per Epoch', fontsize=13)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.suptitle('Training History  |  Val Loss rising = overfitting', fontsize=12)
plt.tight_layout()
GRAPH_PATH = '/opt/project/tmp/training_graph.png'
plt.savefig(GRAPH_PATH, dpi=150)
plt.close()
print(f'Training graph saved: {GRAPH_PATH}')
