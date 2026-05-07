from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import torch
from torchvision import models, transforms
import numpy as np
import joblib
import io
import os

app = FastAPI()

# Allow frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Load models
svm_model = joblib.load(os.path.join(BASE_DIR, "svm_model.pkl"))
pca_model = joblib.load(os.path.join(BASE_DIR, "pca_model.pkl"))

# ResNet feature extractor
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet50(pretrained=True)
model.fc = torch.nn.Identity()
model.eval()
model.to(device)

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

classes = ["Bird", "Bird+Drone", "Drone"]

@app.get("/")
def home():
    return {"message": "Bird Drone Detection API Running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    img = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        features = model(img)

    features = features.cpu().numpy()

    pca_features = pca_model.transform(features)

    prediction = svm_model.predict(pca_features)[0]

    result = classes[prediction]

    return {"prediction": result}