# Smart Agriculture — YOLOv5 Plant Disease Detection

Real-time plant disease detection using a custom YOLOv5 model enhanced with Squeeze-and-Excitation (SE) attention blocks. Trained on the PlantVillage dataset to classify 38 crop disease categories.

---

## Results

Trained for 20 epochs on the PlantVillage dataset (5,429 validation images, 38 classes):

| Metric | Value |
|---|---|
| Precision | **96.46%** |
| Recall | **96.76%** |
| mAP@0.5 | **98.74%** |
| mAP@0.5:0.95 | **96.33%** |
| Best Epoch | 19 |

### Training Losses (Final)

| Loss | Train | Validation |
|---|---|---|
| Box Loss | 0.00821 | 0.00214 |
| Class Loss | 0.1072 | 0.04929 |
| Objectness Loss | 0.01057 | 0.00147 |

> Accuracy improved from an initial **59% → 98%** after adding SEBlocks and custom augmentation.

---

## Model Architecture

Base: **YOLOv5** with custom enhancements:

- **CSPDarknet** — backbone for feature extraction
- **PANet** — path aggregation and feature fusion
- **SEBlocks** — channel-wise attention (squeeze-and-excitation), added between major convolutional layers to focus on the most discriminative features
- **YOLO Head** — bounding box prediction and classification

### Why SE Blocks?
Standard YOLOv5 treats all channels equally. SEBlocks dynamically recalibrate channel weights, letting the model emphasize features relevant to disease patterns — improving both precision and robustness in field conditions.

---

## Dataset

**PlantVillage** (via Kaggle) — 38 classes covering healthy crops and diseases including blight, rust, mildew, and more.

| Split | Proportion |
|---|---|
| Train | 80% |
| Validation | 10% |
| Test | 10% |

Images resized to **640×640** pixels. Class balancing applied via augmentation — samples per class ranged from 375 to 4,392 after balancing.

**Augmentation techniques:**
- Random horizontal/vertical flipping
- Rotation up to 25°
- Brightness and contrast variation
- Synthetic generation (SMOTE + random overlay)

---

## Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 100 (best at 19) |
| Batch size | 16 |
| Image size | 640×640 |
| Optimizer | SGD (momentum=0.937) |
| Learning rate | 0.01 (cosine annealing) |
| Box loss | CIoU |
| Classification loss | Binary Cross Entropy |
| Hardware | CUDA-enabled GPU (PyTorch) |

---

## Supported Disease Classes

38 classes across 14 crops including Apple, Corn, Grape, Tomato, Potato, Peach, and more — covering diseases like bacterial spot, early/late blight, powdery mildew, leaf mold, and mosaic virus.

---

## Limitations

- **English dataset only** — model trained on PlantVillage; may not generalize to crop varieties not represented in the dataset
- **Controlled image conditions** — real-field images with poor lighting or occlusion may reduce accuracy
- **Class imbalance** — despite balancing, some classes had significantly fewer samples (as low as 375), which may affect per-class performance
- **Static model** — no online learning; model does not improve from new field data without retraining
- **Inference hardware** — optimal performance requires a CUDA-enabled GPU; edge deployment on low-power devices needs further optimization

---

## Future Work

- Integrate thermal cameras to detect temperature-based disease indicators
- Deploy via drone/satellite for large-scale field monitoring
- Add biosensors for soil-level fungal and bacterial detection
- Explore YOLOv8 for improved detection performance
- Build a feedback loop to retrain on new field images

---

## Setup

```bash
git clone https://github.com/ultralytics/yolov5
cd yolov5
pip install -r requirements.txt
```

Then run `smart_agriculture.ipynb` or `smart_agriculture.py`.

---

## References

- Wang et al., [Plant Disease Detection Based on Optimized Lightweight YOLOv5](https://doi.org/10.3390/agriculture12070931), Agriculture 2022
- Chen et al., [Plant Disease Recognition Based on Improved YOLOv5](https://doi.org/10.3390/agronomy12020365), Agronomy 2022
- Haque et al., [Rice Leaf Disease Classification Using YOLOv5](https://arxiv.org/abs/2209.01579), arXiv 2022
- Hawaldar et al., [Comparative Study of YOLOv5 and YOLOv8 for Plant Disease Detection](https://doi.org/10.21203/rs.3.rs-3980932/v1), Research Square 2024
