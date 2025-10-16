import torch
from torchvision import models, transforms
from PIL import Image
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--image_path', type=str, required=True)
args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load('models/xray_resnet18.pth', map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

img = Image.open(args.image_path).convert('RGB')
img_t = transform(img).unsqueeze(0).to(device)
outputs = model(img_t)
_, preds = torch.max(outputs, 1)
print("Prediction:", "PNEUMONIA" if preds.item() == 1 else "NORMAL")
