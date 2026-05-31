!git clone https://github.com/ultralytics/yolov5
%cd yolov5
!pip install -r requirements.txt


from google.colab import files
files.upload()


!mkdir -p ~/.kaggle
!cp "kaggle (1).json" ~/.kaggle/kaggle.json
!chmod 600 ~/.kaggle/kaggle.json

#load the dataset from kaggle
!pip install -q kaggle
!kaggle datasets download -d sebastianpalaciob/plantvillage-for-object-detection-yolo
!unzip -q plantvillage-for-object-detection-yolo.zip -d /content/PlantVillage

!ls kaggle*.json

!ls /content/PlantVillage

!ls /content/PlantVillage/PlantVillage_for_object_detection/Dataset

!cat /content/PlantVillage/PlantVillage_for_object_detection/Dataset/classes.yaml

import os
import random
import shutil

base_path = "/content/PlantVillage/PlantVillage_for_object_detection/Dataset"
images_path = os.path.join(base_path, "images")
labels_path = os.path.join(base_path, "labels")

splits = ["train", "valid", "test"]
for split in splits:
    os.makedirs(os.path.join(images_path, split), exist_ok=True)
    os.makedirs(os.path.join(labels_path, split), exist_ok=True)

all_images = [f for f in os.listdir(images_path) if f.endswith(".jpg")]
random.shuffle(all_images)

total = len(all_images)
train_end = int(0.8 * total)
val_end = int(0.9 * total)

split_map = {
    "train": all_images[:train_end],
    "valid": all_images[train_end:val_end],
    "test": all_images[val_end:]
}

for split, files in split_map.items():
    for img_file in files:
        src_img = os.path.join(images_path, img_file)
        dst_img = os.path.join(images_path, split, img_file)
        shutil.move(src_img, dst_img)

        label_file = img_file.replace(".jpg", ".txt")
        src_lbl = os.path.join(labels_path, label_file)
        dst_lbl = os.path.join(labels_path, split, label_file)

        if os.path.exists(src_lbl):
            shutil.move(src_lbl, dst_lbl)
        else:
            print(f" Label file not found: {label_file}")



for split in splits:
    img_dir = os.path.join(images_path, split)
    lbl_dir = os.path.join(labels_path, split)
    print(f"{split.capitalize()} - Images: {len(os.listdir(img_dir))}, Labels: {len(os.listdir(lbl_dir))}")

#Save the data.yaml file with modified class names.
%%writefile /content/yolov5/data.yaml
names:
- Apple___Apple_scab
- Apple___Black_rot
- Apple___Cedar_apple_rust
- Apple___healthy
- Blueberry___healthy
- Cherry___Powdery_mildew
- Cherry___healthy
- Corn___Cercospora_leaf_spot_Gray_leaf_spot
- Corn___Common_rust
- Corn___Northern_Leaf_Blight
- Corn___healthy
- Grape___Black_rot
- Grape___Esca_(Black_Measles)
- Grape___Leaf_blight_(Isariopsis_Leaf_Spot)
- Grape___healthy
- Orange___Haunglongbing_(Citrus_greening)
- Peach___Bacterial_spot
- Peach___healthy
- Pepper_bell___Bacterial_spot
- Pepper_bell___healthy
- Potato___Early_blight
- Potato___Late_blight
- Potato___healthy
- Raspberry___healthy
- Soybean___healthy
- Squash___Powdery_mildew
- Strawberry___Leaf_scorch
- Strawberry___healthy
- Tomato___Bacterial_spot
- Tomato___Early_blight
- Tomato___Late_blight
- Tomato___Leaf_Mold
- Tomato___Septoria_leaf_spot
- Tomato___Spider_mites_Two-spotted_spider_mite
- Tomato___Target_Spot
- Tomato___Tomato_Yellow_Leaf_Curl_Virus
- Tomato___Tomato_mosaic_virus
- Tomato___healthy
nc: 38
train: /content/PlantVillage/PlantVillage_for_object_detection/Dataset/images/train
val: /content/PlantVillage/PlantVillage_for_object_detection/Dataset/images/valid
test: /content/PlantVillage/PlantVillage_for_object_detection/Dataset/images/test


import os
import shutil
from collections import Counter
import cv2
import albumentations as A
import random

# Paths
base_path = "/content/PlantVillage/PlantVillage_for_object_detection/Dataset"
images_path = os.path.join(base_path, "images/train")
labels_path = os.path.join(base_path, "labels/train")

# Count images per class
class_counts = Counter()
for file in os.listdir(labels_path):
    if file.endswith('.txt'):
        with open(os.path.join(labels_path, file), 'r') as f:
            for line in f:
                if line.strip():  # skip empty lines
                    class_id = line.strip().split()[0]
                    class_counts[class_id] += 1

# Set threshold for "minority" classes (e.g. less than 1000 images)
minority_threshold = 1000
minority_classes = [cls for cls, count in class_counts.items() if count < minority_threshold]

print("Minority classes:", minority_classes)

# Define augmentation
augment = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.Rotate(limit=20, p=0.3),
])

# Apply augmentation only to minority classes
n_aug = 2  # Number of augmentations per image

for file in os.listdir(labels_path):
    if file.endswith('.txt'):
        with open(os.path.join(labels_path, file), 'r') as f:
            lines = f.readlines()

        if not lines or lines[0].strip().split()[0] not in minority_classes:
            continue

        img_file = file.replace(".txt", ".jpg")
        img_path = os.path.join(images_path, img_file)
        if not os.path.exists(img_path):
            continue

        image = cv2.imread(img_path)
        if image is None:
            continue

        for i in range(n_aug):
            augmented = augment(image=image)
            aug_img = augmented["image"]

            new_img_name = img_file.replace(".jpg", f"_aug{i}.jpg")
            new_lbl_name = file.replace(".txt", f"_aug{i}.txt")

            cv2.imwrite(os.path.join(images_path, new_img_name), aug_img)
            shutil.copy(os.path.join(labels_path, file), os.path.join(labels_path, new_lbl_name))

print("\nAugmentation applied only to minority classes.")

import os
from collections import Counter

def count_classes(label_dir):
    class_counts = Counter()
    for file in os.listdir(label_dir):
        if file.endswith('.txt'):
            with open(os.path.join(label_dir, file), 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:  # skip empty lines
                        class_id = line.split()[0]
                        class_counts[class_id] += 1
    return class_counts

# Paths to label files (before and after balancing)
labels_train_path = "/content/PlantVillage/PlantVillage_for_object_detection/Dataset/labels/train"

# Count classes BEFORE balancing (you can duplicate this function before balancing if needed)
print("Class counts AFTER balancing:\n")
class_counts = count_classes(labels_train_path)

# Sort and display nicely
for class_id in sorted(class_counts, key=lambda x: int(x)):
    print(f"Class {class_id}: {class_counts[class_id]} samples")

import os
print("Number of training images after balancing:", len(os.listdir("/content/PlantVillage/PlantVillage_for_object_detection/Dataset/images/train")))

import os

print("Train Samples:", len(os.listdir("/content/PlantVillage/PlantVillage_for_object_detection/Dataset/images/train")))
print("Valid Samples:", len(os.listdir("/content/PlantVillage/PlantVillage_for_object_detection/Dataset/images/valid")))

!python train.py \
  --img 640 \
  --batch 16 \
  --epochs 20 \
  --data data.yaml \
  --cfg yolov5m.yaml \
  --weights yolov5m.pt \
  --name plantvillage-final-v1 \
  --hyp data/hyps/hyp.scratch-low.yaml \
  --optimizer AdamW \
  --cos-lr \
  --label-smoothing 0.1 \
  --patience 10

import os
import random
from PIL import Image
import torch
from IPython.display import display
import matplotlib.pyplot as plt

# Load model
model = torch.hub.load('ultralytics/yolov5', 'custom', path='runs/train/plantvillage-final-v1/weights/best.pt', force_reload=True)

# Sample image from valid set
valid_dir = "/content/PlantVillage/PlantVillage_for_object_detection/Dataset/images/valid"
image_list = [img for img in os.listdir(valid_dir) if img.endswith('.jpg')]
sample_image = random.choice(image_list)
image_path = os.path.join(valid_dir, sample_image)

# Inference
results = model(image_path)

# Render the image with bounding boxes
results.render()

# Convert numpy image to PIL and display
img = Image.fromarray(results.ims[0])
display(img)

results = model("test.jpg")
results.print()
results.show()
