# CNN Image Classifier: Cats vs Dogs

Classify photos as cat or dog with two approaches:

- a **convolutional neural network built from scratch** in PyTorch
- **transfer learning** from ResNet18 pretrained on ImageNet

Grad-CAM then shows which part of each photo drove the decision.

**Data:** [Microsoft Cats and Dogs](https://www.kaggle.com/datasets/shaunthesheep/microsoft-catsvsdogs-dataset)
(the `PetImages` folder: 12,500 cats and 12,500 dogs). The script skips the few corrupt files.

## Results

Trained on a laptop-class CPU with a balanced subset of 4,000 images (2,800 train, 600 validation,
600 test) at 96×96 pixels.

| Model | Parameters | Epochs | Test accuracy |
| --- | --- | --- | --- |
| SimpleCNN (from scratch) | 1.2 M | 10 | 75.2% |
| **ResNet18 (transfer learning)** | 11.2 M | 3 | **94.3%** |

- **Transfer learning wins by 19 points with less training.** ResNet18 already learned edges,
  textures and shapes from 1.2 million ImageNet photos; only its last layer is new.
- **The from-scratch CNN is still improving at epoch 10:** validation accuracy keeps rising, and
  train and validation accuracy are close, so it is not overfitting. With all 25,000 images,
  128 px (the default) and 20+ epochs on a GPU, a CNN this size usually reaches about 90%.

| | |
| --- | --- |
| ![Training curves](outputs/training_curves.png) | ![Confusion matrices](outputs/confusion_matrices.png) |

### Grad-CAM: where the model looks

The red areas drove the prediction. When the model is right, it looks at the face. When it is
wrong (first column, a dog predicted as a cat with 56% confidence), it is looking at the wall
instead of the animal.

![Grad-CAM](outputs/grad_cam.png)

![Mistakes](outputs/mistakes.png)

## What the project does

1. **Loading:**
   - Reads `PetImages/Cat` and `PetImages/Dog`, skips corrupt files, and converts every image to RGB.
   - Keeps the decoded images in memory, so each file is decoded only once.
2. **Split:** 70 / 15 / 15 into train, validation and test.
3. **Augmentation:** random resized crop, horizontal flip, rotation and colour jitter.
4. **SimpleCNN:**
   - 4 blocks of (Conv → BatchNorm → ReLU) ×2 → MaxPool, then global average pooling,
     dropout and a linear layer.
   - Trained with AdamW and a cosine learning-rate schedule.
5. **ResNet18:**
   - The ImageNet weights get a new 2-class head.
   - Fine-tuned with a small learning rate for the pretrained layers and a larger one for the head.
6. **Model selection:** each model keeps the weights from its best validation epoch.
7. **Evaluation:** test accuracy, classification report, confusion matrices, the most confident
   mistakes, and Grad-CAM heatmaps.

## Run it

```bash
pip install -r requirements.txt
python cnn_cats_dogs.py --data data/PetImages                      # all 25,000 images (GPU recommended)
python cnn_cats_dogs.py --data data/PetImages --max-per-class 2000 \
       --img-size 96 --epochs-cnn 10 --epochs-resnet 3              # the CPU run above (~10 min)
```

Figures, `metrics.json` and the best weights are written to `outputs/`.

## Licence

The code is under the [0BSD licence](LICENSE). The dataset is not included: download it from
Kaggle, where its own terms apply. The sample photos in the figures come from that dataset.
