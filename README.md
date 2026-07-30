# AI-ML Assignment 8: Handwritten Digit Recognition using ANN

## Objective

A postal service organization wants to automate the recognition of handwritten digits on postal codes. This project develops an **Artificial Neural Network (ANN)** to classify handwritten digits (0–9) using the MNIST dataset.

## Dataset

**MNIST Handwritten Digits Dataset**

- **Kaggle Link**: [https://www.kaggle.com/datasets/oddrationale/mnist-in-csv](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)
- **Description**: The dataset contains 70,000 grayscale images of handwritten digits (0–9), each of size 28×28 pixels (784 features).
- **Training Samples**: 56,000 (80%)
- **Testing Samples**: 14,000 (20%)

## Libraries Used

| Library | Purpose |
|---------|---------|
| NumPy | Numerical computations and array operations |
| Pandas | Data loading, exploration, and manipulation |
| Matplotlib | Data visualization and plotting graphs |
| Seaborn | Enhanced visualization (confusion matrix heatmap) |
| Scikit-learn | Train-test split, confusion matrix, classification report |
| TensorFlow / Keras | Building and training the ANN model |

## Methodology

1. **Data Understanding**: Loaded the MNIST dataset, explored its structure, identified 784 input features (pixel values) and 1 target variable (digit label 0–9), and visualized sample handwritten digits.

2. **Data Preprocessing**:
   - Checked for missing values (none found)
   - Separated features and target variable
   - Normalized pixel values to range [0, 1]
   - Split data into 80% training and 20% testing sets
   - Applied One-Hot Encoding to target labels

3. **Model Development**: Built and trained an ANN using TensorFlow/Keras with the specified architecture, compiled with Adam optimizer and categorical crossentropy loss.

4. **Model Evaluation**: Evaluated model performance using test accuracy, confusion matrix, classification report, and generated accuracy/loss vs epoch graphs.

## Model Architecture

```
Model: "sequential"
┌─────────────────────┬────────────────────┬───────────────┐
│ Layer               │ Output Shape       │ Parameters    │
├─────────────────────┼────────────────────┼───────────────┤
│ Hidden_Layer_1      │ (None, 128)        │ 100,480       │
│ (Dense, ReLU)       │                    │               │
├─────────────────────┼────────────────────┼───────────────┤
│ Hidden_Layer_2      │ (None, 64)         │ 8,256         │
│ (Dense, ReLU)       │                    │               │
├─────────────────────┼────────────────────┼───────────────┤
│ Output_Layer        │ (None, 10)         │ 650           │
│ (Dense, Softmax)    │                    │               │
└─────────────────────┴────────────────────┴───────────────┘
Total Parameters: 109,386
```

**Compilation:**
- **Optimizer**: Adam
- **Loss Function**: Categorical Crossentropy
- **Metric**: Accuracy
- **Epochs**: 10
- **Batch Size**: 32

## Results

- **Test Accuracy**: ~97-98%
- **Test Loss**: ~0.08-0.10

### Observations:
1. The ANN model achieved a high test accuracy (~97-98%), demonstrating that even a simple feedforward neural network can effectively classify handwritten digits with remarkable precision.
2. Training and validation accuracy curves show convergence over 10 epochs, indicating good learning without significant overfitting.
3. Loss curves show consistent decrease for both training and validation sets, confirming stable optimization by Adam.
4. The confusion matrix reveals most digits are classified correctly, with minor misclassifications between visually similar digits (e.g., 3 & 8, 4 & 9).

## Conclusion

In this assignment, we successfully developed an Artificial Neural Network (ANN) for handwritten digit recognition using the MNIST dataset. The model, consisting of two hidden layers (128 and 64 neurons with ReLU activation) and a softmax output layer, achieved approximately 97-98% accuracy on the test set, demonstrating the effectiveness of deep learning for image classification tasks. The hidden layers play a crucial role in learning hierarchical feature representations — the first layer captures basic patterns like edges and strokes, while the second layer combines these into more complex digit-specific features. A key advantage of deep learning over traditional machine learning is its ability to automatically extract relevant features from raw pixel data, eliminating the need for manual feature engineering. However, one limitation of ANNs is that they treat input pixels as independent features, ignoring spatial relationships — a limitation addressed by Convolutional Neural Networks (CNNs).

## How to Run

```bash
# Install dependencies
pip install tensorflow numpy pandas matplotlib scikit-learn seaborn

# Run the script
python Assignment-8.py
```
