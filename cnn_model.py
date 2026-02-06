import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import os, cv2
import numpy as np
class RetinalDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.classes = os.listdir(root_dir)
        self.image_paths = []
        self.labels = []
        for idx, cls in enumerate(self.classes):
            for file in os.listdir(os.path.join(root_dir, cls)):
                self.image_paths.append(os.path.join(root_dir, cls, file))
                self.labels.append(idx)
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            img = self.transform(img)
        label = self.labels[idx]
        return img, label
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])
model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, len(os.listdir("data/processed/retinal/")))
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)
torch.save(model.state_dict(), "models/retinal_cnn_best.pth")
