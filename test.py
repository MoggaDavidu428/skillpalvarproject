import torch
import cv2
import numpy as np
from torchvision import transforms
from models import Generator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

G = Generator().to(device)
G.load_state_dict(torch.load("generator.pth"))
G.eval()

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

img = cv2.imread("test_fog.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

tensor = transform(img).unsqueeze(0).to(device)

with torch.no_grad():
    output = G(tensor)

output = output.squeeze().cpu().numpy().transpose(1,2,0)
output = (output * 0.5 + 0.5) * 255
output = output.astype(np.uint8)

cv2.imwrite("enhanced.jpg", cv2.cvtColor(output, cv2.COLOR_RGB2BGR))
print("Enhanced Image Saved")