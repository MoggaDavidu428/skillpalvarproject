import os
import cv2
import random

archive_path = "archive"
clear_path = "dataset/clear"
lowlight_path = "dataset/lowlight"

os.makedirs(clear_path, exist_ok=True)
os.makedirs(lowlight_path, exist_ok=True)

image_list = []

for root, dirs, files in os.walk(archive_path):
    for file in files:
        if file.endswith((".jpg", ".png")):
            image_list.append(os.path.join(root, file))

# Shuffle and limit images
random.shuffle(image_list)
image_list = image_list[:400]   # ONLY 400 IMAGES TOTAL

count_clear = 0
count_low = 0

for img_path in image_list:
    img = cv2.imread(img_path)
    if img is None:
        continue

    img = cv2.resize(img, (64, 64))

    if "day" in img_path.lower() and count_clear < 200:
        cv2.imwrite(os.path.join(clear_path, f"clear_{count_clear}.jpg"), img)
        count_clear += 1

    elif ("night" in img_path.lower() or "twilight" in img_path.lower()) and count_low < 200:
        cv2.imwrite(os.path.join(lowlight_path, f"low_{count_low}.jpg"), img)
        count_low += 1

print("Clear:", count_clear)
print("Lowlight:", count_low)
print("Dataset prepared FAST!")