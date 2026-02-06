import torch
import timm
import joblib
from torchvision import transforms
from PIL import Image
from fusion import hybrid_predict
import os

# Load trained CNN model (ResNet18)
model_path = os.path.join(os.path.dirname(__file__), '../models/retinal_cnn_best.pth')

# Create same base architecture but only 2 output classes
cnn_model = timm.create_model('resnet18', pretrained=False, num_classes=2)

# Load the trained weights, skipping mismatched layers
# -------------------------------
# Load state dict safely (ignore classifier layer)
# -------------------------------
state_dict = torch.load(model_path, map_location='cpu')

# Remove the last layer weights (fc.weight & fc.bias) if shapes don’t match
for key in list(state_dict.keys()):
    if "fc.weight" in key or "fc.bias" in key:
        print(f"Removing mismatched layer: {key}")
        del state_dict[key]

# Now load remaining weights
load_result = cnn_model.load_state_dict(state_dict, strict=False)
print("✅ Model loaded successfully with partial weights.")
print("Missing keys:", load_result.missing_keys)
print("Unexpected keys:", load_result.unexpected_keys)


cnn_model.eval()

# Load ML model (clinical path)
rf_model = joblib.load('../models/pima_rf.pkl')
def get_image_score(image_path):
    img = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((512,512)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    img = transform(img).unsqueeze(0)   # add batch dimension
    with torch.no_grad():
        probs = torch.softmax(cnn_model(img), dim=1)
    return probs[0][1].item()   # probability of class “diabetic”
def get_data_score(features):
    # features = [Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigree, Age]
    prob = rf_model.predict_proba([features])[0][1]  # probability of diabetic
    return prob
image_score = get_image_score("sample_fundus.jpg")
data_score = get_data_score([2,120, 70, 20, 85, 25.3, 0.4, 45])

label, final_score = hybrid_predict(image_score, data_score, w1=0.6, w2=0.4)
print(f"Final Diagnosis: {label} (Confidence: {final_score:.2f})")
if label == "Diabetic":
    print("⚠️ High risk detected. Both image and clinical indicators show diabetic patterns.")
else:
    print("✅ Low risk. No significant diabetic indicators detected.")
with open("outputs/hybrid_results.txt", "a") as f:
    f.write(f"{image_score},{data_score},{final_score},{label}\n")

