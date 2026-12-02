# Handwriting Identification AI
A CNN that identifies the owner of a handwriting sample among 4 people based on the writing characteristics it analyzed from the respective sentence datasets. Handwriting is widely recognized as a method of identity verification, but it remains vulnerable to forgery and human error, so this project explores using a neural network to automate writer identification.

## Model and Experiment

### Data
- 4 writers, 25 handwriting images each
- Preprocessing: grayscale, resized to 128x128, pixel values normalized to [0, 1]
- Split: 80% train/ 10% validation / 10% test
- Augmentation (rotation, shift, shear, zoom, brightness) is implemented to balance classes but was not needed

### Architecture
Built with TensorFlow/Keras:
- Conv2D (16 filters, 3×3) → MaxPooling
- Conv2D (32 filters, 3×3) → MaxPooling
- Flatten → Dense (64, ReLU) → Dense (4, softmax)

### Training
- Adam optimizer (learning rate 0.001), categorical cross-entropy, batch size 8
- Early stopping, learning-rate reduction on plateau, and best-model checkpointing
- Training stopped early at epoch 25; the final model is the checkpoint with the best validation accuracy

<img width="1589" height="592" alt="accuracy loss" src="https://github.com/user-attachments/assets/eb226f46-81b2-4b38-b307-529cc4857131" />

## Results
- Test accuracy: 90% on 10 held-out images

<img width="447" height="268" alt="Screenshot 2026-12-01 203334" src="https://github.com/user-attachments/assets/58be8bdc-35df-48e0-9e98-a07512442cf2" />

- The only misclassification was one Meliza sample predicted as Leila

<img width="737" height="590" alt="confusion_matrix" src="https://github.com/user-attachments/assets/8557bbac-4055-4215-add2-1461e535a842" />

- On an uploaded sample, the model predicted the correct writer with 79.8% confidence

<img width="1122" height="490" alt="prediction" src="https://github.com/user-attachments/assets/56234b75-12b8-4fa4-916e-34a19aee7400" />

## Limitations
- Very small dataset
- Only 4 writers, so the model was not tested on unknown writers
- The only error was the one Meliza sample predicted to be Leila. Since there were only 10 test images, it is not known whether the two writers have similar handwriting or if it was a one-off mistake

## Tech
Python, TensorFlow/Keras, scikit-learn, NumPy, Matplotlib, Seaborn, and Google Colab
