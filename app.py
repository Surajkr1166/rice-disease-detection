
from fastapi import FastAPI, File, UploadFile
import torch
import torchvision.models as models
from torchvision.models import MobileNet_V2_Weights
import torch.nn as nn
import numpy as np
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import io

app = FastAPI(title="Rice Disease Detection API")

# Class names
class_names = ['Healthy', 'LeafBlast', 'BrownSpot', 'Hispa']

# Load model
class PlantDiseaseModel(nn.Module):
    def __init__(self, num_classes=4):
        super(PlantDiseaseModel, self).__init__()
        self.model = models.mobilenet_v2(
            weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        in_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )
    def forward(self, x):
        return self.model(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PlantDiseaseModel(num_classes=4)
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()
model.to(device)

# Transform
transform = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

@app.get("/")
def home():
    return {"message": "Rice Disease Detection API", 
            "accuracy": "88.44%",
            "classes": class_names}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Transform
    transformed = transform(image=img)["image"]
    tensor = transformed.unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = probs.max(1)
    
    return {
        "disease": class_names[pred.item()],
        "confidence": f"{conf.item()*100:.2f}%",
        "all_probabilities": {
            class_names[i]: f"{probs[0][i].item()*100:.2f}%"
            for i in range(4)
        }
    }
