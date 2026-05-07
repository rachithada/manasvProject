# %%
import os
import kagglehub
import numpy as np
import torch
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib
from tqdm import tqdm

# %%
# =========================
# 1. Download Dataset
# =========================
path = kagglehub.dataset_download("ananysrivastava/birde-drone")
print("Dataset Path:", path)

# %%
# =========================
# 2. Load Image Paths
# =========================
base_path = r"C:\Users\ASUS.✨MANASV✨\.cache\kagglehub\datasets\ananysrivastava\birde-drone\versions\1"

image_paths = []
labels = []

classes = ["bird_results", "bird+drone_results", "drone2 results"]

for label, cls in enumerate(classes):
    class_path = os.path.join(base_path, cls)
    
    if not os.path.exists(class_path):
        print(f"⚠️ Folder not found: {class_path}")
        continue
    
    for root, dirs, files in os.walk(class_path):
        for file in files:
            if file.lower().endswith((".png", ".jpg", ".jpeg")):
                full_path = os.path.join(root, file)
                image_paths.append(full_path)
                labels.append(label)

print("✅ Total images loaded:", len(image_paths))

# %%
# =========================
# 3. Train-Test Split
# =========================
train_paths, val_paths, train_labels, val_labels = train_test_split(
    image_paths, labels, test_size=0.2, stratify=labels
)

# %%
# =========================
# 4. Dataset Class
# =========================
class CustomDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img = self.transform(img)
        return img, self.labels[idx]

# %%
# =========================
# 5. Transform
# =========================
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

train_loader = DataLoader(CustomDataset(train_paths, train_labels, transform), batch_size=32)
val_loader = DataLoader(CustomDataset(val_paths, val_labels, transform), batch_size=32)

# %%

# =========================
# 6. Feature Extractor (ResNet)
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet50(pretrained=True)
model.fc = torch.nn.Identity()
model = model.to(device)
model.eval()

def extract_features(loader):
    features, labels = [], []
    
    with torch.no_grad():
        for imgs, lbls in tqdm(loader):
            imgs = imgs.to(device)
            out = model(imgs)
            features.append(out.cpu().numpy())
            labels.extend(lbls)
    
    return np.vstack(features), np.array(labels)

train_features, train_labels = extract_features(train_loader)
val_features, val_labels = extract_features(val_loader)

# %%
# =========================
# 7. PCA
# =========================
from sklearn.decomposition import PCA
import joblib

pca = PCA(n_components=50)

train_pca = pca.fit_transform(train_features)
val_pca = pca.transform(val_features)

joblib.dump(pca, 'pca_model.pkl')

# %%
# =========================
# 8. Train Model
# =========================

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Models
svm = SVC(kernel='linear', probability=True)
knn = KNeighborsClassifier(n_neighbors=5)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
lr = LogisticRegression(max_iter=1000)

# Train
svm.fit(train_pca, train_labels)
knn.fit(train_pca, train_labels)
rf.fit(train_pca, train_labels)
lr.fit(train_pca, train_labels)

# Predict
svm_preds = svm.predict(val_pca)
knn_preds = knn.predict(val_pca)
rf_preds = rf.predict(val_pca)
lr_preds = lr.predict(val_pca)

# Accuracy
svm_acc = accuracy_score(val_labels, svm_preds)
knn_acc = accuracy_score(val_labels, knn_preds)
rf_acc = accuracy_score(val_labels, rf_preds)
lr_acc = accuracy_score(val_labels, lr_preds)

print(f"SVM Accuracy: {svm_acc*100:.2f}%")
print(f"KNN Accuracy: {knn_acc*100:.2f}%")
print(f"RF Accuracy: {rf_acc*100:.2f}%")
print(f"LR Accuracy: {lr_acc*100:.2f}%")

# %%

# =========================
# 9. Save Models
# =========================
joblib.dump(svm, 'svm_model.pkl')
joblib.dump(knn, 'knn_model.pkl')
joblib.dump(rf, 'rf_model.pkl')
joblib.dump(lr, 'lr_model.pkl')


# %%
# =========================
# 10. Accuracy Graph
# =========================

import matplotlib.pyplot as plt

models = ['SVM', 'KNN', 'RF', 'LR']
accuracies = [svm_acc*100, knn_acc*100, rf_acc*100, lr_acc*100]

plt.figure()
plt.bar(models, accuracies)

plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.title("Model Comparison")

for i, v in enumerate(accuracies):
    plt.text(i, v + 1, f"{v:.2f}%", ha='center')

plt.show()

# %%
# =========================
# Precision / Recall / F1 Score (with Confusion Matrix)
# =========================

from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Use best model (recommended: SVM)
y_true = val_labels
y_pred = svm_preds

# 📊 Classification Report
print("\nClassification Report:\n")
print(classification_report(
    y_true,
    y_pred,
    target_names=["Bird", "Bird+Drone", "Drone"]
))

# 🔲 Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=["Bird", "Bird+Drone", "Drone"],
            yticklabels=["Bird", "Bird+Drone", "Drone"])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# Precision measures correctness of positive predictions, recall measures coverage, and F1-score balances both.
# Confusion matrix shows class-wise performance.

