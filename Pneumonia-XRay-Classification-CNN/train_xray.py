import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import os
from tqdm import tqdm

data_dir = 'data'
batch_size = 16
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
train_data = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=train_transforms)
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

val_data = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform=train_transforms)
val_loader = DataLoader(val_data, batch_size=batch_size)

model = models.resnet18(pretrained=True)
for param in model.parameters():
    param.requires_grad = False
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)

for epoch in range(3):
    model.train()
    running_loss, running_corrects = 0.0, 0
    for inputs, labels in tqdm(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(outputs.argmax(1) == labels)
    print(f'Epoch {epoch+1}: Train Acc: {running_corrects.double()/len(train_data):.4f}')

torch.save(model.state_dict(), 'models/xray_resnet18.pth')
print("Model saved to models/xray_resnet18.pth")
