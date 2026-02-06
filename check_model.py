import torch
torch.load("../models/retinal_cnn_best.pth", map_location="cpu")
print("✅ File is readable and ready!")
