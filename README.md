# CNN From Scratch using NumPy

A complete implementation of a Convolutional Neural Network (CNN) built from scratch using only NumPy. This project demonstrates the fundamental concepts of deep learning by implementing all layers and operations manually.

## 📋 Overview

This project implements a CNN to recognize handwritten digits from the MNIST dataset. All neural network components are built from the ground up without using any deep learning frameworks like TensorFlow or PyTorch.

## 🏗️ Architecture

The CNN architecture consists of:

```
Input (28x28x1)
    ↓
Conv2D (8 filters, 3x3, padding=1) → ReLU → MaxPool (2x2)
    ↓
Conv2D (16 filters, 3x3, padding=1) → ReLU → MaxPool (2x2)
    ↓
Flatten (16 * 7 * 7 = 784)
    ↓
Dense (784 → 64) → ReLU
    ↓
Dense (64 → 10) → Softmax
    ↓
Output (10 classes: digits 0-9)
```

## 🧱 Components Implemented

### Layers
- **Conv2D**: 2D Convolutional layer with configurable filters, kernel size, stride, and padding
- **MaxPool2D**: Max pooling layer for spatial downsampling
- **Dense**: Fully connected layer
- **Flatten**: Converts 4D tensor to 2D for fully connected layers

### Activations
- **ReLU**: Rectified Linear Unit activation
- **Softmax**: Softmax activation for multi-class classification

### Loss Function
- **Cross-Entropy Loss**: For multi-class classification

### Optimizer
- **Stochastic Gradient Descent (SGD)**: Basic gradient descent optimization

## 📁 File Structure

```
CNN From Scratch/
├── cnn_from_scratch.py    # Main implementation file
├── README.md              # This file
└── mnist_data/            # Downloaded MNIST dataset (created automatically)
    ├── train-images-idx3-ubyte.gz
    ├── train-labels-idx1-ubyte.gz
    ├── t10k-images-idx3-ubyte.gz
    └── t10k-labels-idx1-ubyte.gz
```

## 🚀 Getting Started

### Prerequisites

- Python 3.7+
- NumPy

### Installation

1. Clone or download this repository

2. Install NumPy (if not already installed):
   ```bash
   pip install numpy
   ```

### Running the Code

```bash
python cnn_from_scratch.py
```

The script will:
1. Download the MNIST dataset automatically (if not present)
2. Create and train the CNN model
3. Display training progress and metrics
4. Show final test accuracy and sample predictions

## 📊 Expected Output

```
============================================================
   CNN FROM SCRATCH - MNIST HANDWRITING RECOGNITION
============================================================

[1/3] Loading MNIST dataset...
   - Training set: (60000, 1, 28, 28)
   - Test set: (10000, 1, 28, 28)
   - Using 5000 training samples
   - Using 1000 test samples

[2/3] Creating CNN model...
   - Model architecture created

[3/3] Training model...
   ...

============================================================
   FINAL EVALUATION
============================================================

   Final Test Accuracy: ~85-90%
```

## ⚙️ Configuration

You can modify these parameters in the `main()` function:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `train_samples` | 5000 | Number of training samples to use |
| `test_samples` | 1000 | Number of test samples to use |
| `epochs` | 3 | Number of training epochs |
| `batch_size` | 32 | Batch size for training |
| `learning_rate` | 0.01 | Learning rate for SGD |

**Note**: Using more training samples and epochs will improve accuracy but increase training time.

## 📚 Understanding the Implementation

### Forward Pass
1. Input image passes through convolutional layers
2. Convolution extracts features using learnable filters
3. ReLU adds non-linearity
4. Max pooling reduces spatial dimensions
5. Flatten converts feature maps to 1D vector
6. Dense layers perform classification
7. Softmax outputs class probabilities

### Backward Pass
1. Compute loss gradient
2. Backpropagate through each layer in reverse order
3. Calculate gradients for weights and biases
4. Update parameters using gradient descent

### Key Formulas

**Convolution Output Size:**
$$O = \frac{W - K + 2P}{S} + 1$$

Where:
- $W$ = Input size
- $K$ = Kernel size
- $P$ = Padding
- $S$ = Stride

**Cross-Entropy Loss:**
$$L = -\sum_{i} y_i \log(\hat{y}_i)$$

**Gradient Descent Update:**
$$\theta = \theta - \alpha \nabla_\theta L$$

## 🎓 Learning Outcomes

By studying this implementation, you'll understand:

- How convolution operations work in neural networks
- The mechanics of backpropagation
- Implementation of various activation functions
- How pooling layers reduce spatial dimensions
- The role of fully connected layers in classification
- How gradients flow through a CNN

## 📝 Limitations

This is an educational implementation with some limitations:

- **Speed**: Pure NumPy is slower than optimized frameworks
- **Features**: Missing advanced features like batch normalization, dropout, momentum
- **Memory**: Not optimized for memory efficiency

## 🔧 Possible Improvements

- Add batch normalization
- Implement dropout for regularization
- Add momentum to SGD optimizer
- Implement Adam optimizer
- Add data augmentation
- Save/load model weights

## 📖 References

- [MNIST Dataset](http://yann.lecun.com/exdb/mnist/)
- [Backpropagation in CNNs](https://www.jefkine.com/general/2016/09/05/backpropagation-in-convolutional-neural-networks/)
- [CS231n: Convolutional Neural Networks](https://cs231n.github.io/convolutional-networks/)

## 📄 License

This project is open source and available for educational purposes.

---

**Happy Learning! 🚀**
