"""
Convolutional Neural Network (CNN) from Scratch using NumPy
============================================================
This implementation includes:
- Convolutional Layer
- Max Pooling Layer
- Fully Connected Layer
- ReLU and Softmax Activations
- Cross-Entropy Loss
- Training on MNIST Handwriting Dataset
"""

import numpy as np
import gzip
import os
import urllib.request
from pathlib import Path


# ==================== DATA LOADING ====================

def download_mnist():
    """Download MNIST dataset if not already present."""
    base_url = "http://yann.lecun.com/exdb/mnist/"
    files = {
        "train_images": "train-images-idx3-ubyte.gz",
        "train_labels": "train-labels-idx1-ubyte.gz",
        "test_images": "t10k-images-idx3-ubyte.gz",
        "test_labels": "t10k-labels-idx1-ubyte.gz"
    }
    
    data_dir = Path("mnist_data")
    data_dir.mkdir(exist_ok=True)
    
    for name, filename in files.items():
        filepath = data_dir / filename
        if not filepath.exists():
            print(f"Downloading {filename}...")
            urllib.request.urlretrieve(base_url + filename, filepath)
            print(f"Downloaded {filename}")
    
    return data_dir


def load_mnist_images(filepath):
    """Load MNIST images from gzip file."""
    with gzip.open(filepath, 'rb') as f:
        # Skip magic number and dimensions
        magic = int.from_bytes(f.read(4), 'big')
        num_images = int.from_bytes(f.read(4), 'big')
        rows = int.from_bytes(f.read(4), 'big')
        cols = int.from_bytes(f.read(4), 'big')
        
        # Read image data
        data = np.frombuffer(f.read(), dtype=np.uint8)
        data = data.reshape(num_images, 1, rows, cols)  # (N, C, H, W) format
        return data.astype(np.float32) / 255.0  # Normalize to [0, 1]


def load_mnist_labels(filepath):
    """Load MNIST labels from gzip file."""
    with gzip.open(filepath, 'rb') as f:
        # Skip magic number and count
        magic = int.from_bytes(f.read(4), 'big')
        num_labels = int.from_bytes(f.read(4), 'big')
        
        # Read label data
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data


def load_mnist():
    """Load complete MNIST dataset."""
    data_dir = download_mnist()
    
    X_train = load_mnist_images(data_dir / "train-images-idx3-ubyte.gz")
    y_train = load_mnist_labels(data_dir / "train-labels-idx1-ubyte.gz")
    X_test = load_mnist_images(data_dir / "t10k-images-idx3-ubyte.gz")
    y_test = load_mnist_labels(data_dir / "t10k-labels-idx1-ubyte.gz")
    
    return X_train, y_train, X_test, y_test


def one_hot_encode(labels, num_classes=10):
    """Convert labels to one-hot encoding."""
    one_hot = np.zeros((labels.shape[0], num_classes))
    one_hot[np.arange(labels.shape[0]), labels] = 1
    return one_hot


# ==================== ACTIVATION FUNCTIONS ====================

class ReLU:
    """ReLU activation function."""
    
    def forward(self, x):
        self.input = x
        return np.maximum(0, x)
    
    def backward(self, grad_output):
        return grad_output * (self.input > 0)


class Softmax:
    """Softmax activation function."""
    
    def forward(self, x):
        # Subtract max for numerical stability
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        self.output = exp_x / np.sum(exp_x, axis=1, keepdims=True)
        return self.output
    
    def backward(self, grad_output):
        # Simplified for cross-entropy loss
        return grad_output


# ==================== LOSS FUNCTION ====================

class CrossEntropyLoss:
    """Cross-entropy loss function."""
    
    def forward(self, predictions, targets):
        self.predictions = predictions
        self.targets = targets
        # Clip predictions to avoid log(0)
        clipped = np.clip(predictions, 1e-15, 1 - 1e-15)
        loss = -np.sum(targets * np.log(clipped)) / predictions.shape[0]
        return loss
    
    def backward(self):
        # Gradient of cross-entropy with softmax
        return (self.predictions - self.targets) / self.predictions.shape[0]


# ==================== CONVOLUTIONAL LAYER ====================

class Conv2D:
    """2D Convolutional Layer."""
    
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        # Xavier initialization for weights
        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.weights = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * scale
        self.biases = np.zeros(out_channels)
        
        # Gradients
        self.grad_weights = None
        self.grad_biases = None
    
    def forward(self, x):
        """
        Forward pass of convolution.
        x: input of shape (batch_size, in_channels, height, width)
        """
        self.input = x
        batch_size, in_channels, in_height, in_width = x.shape
        
        # Apply padding
        if self.padding > 0:
            x_padded = np.pad(x, ((0, 0), (0, 0), (self.padding, self.padding), 
                                  (self.padding, self.padding)), mode='constant')
        else:
            x_padded = x
        
        self.x_padded = x_padded
        
        # Calculate output dimensions
        out_height = (in_height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (in_width + 2 * self.padding - self.kernel_size) // self.stride + 1
        
        # Initialize output
        output = np.zeros((batch_size, self.out_channels, out_height, out_width))
        
        # Perform convolution
        for i in range(out_height):
            for j in range(out_width):
                h_start = i * self.stride
                h_end = h_start + self.kernel_size
                w_start = j * self.stride
                w_end = w_start + self.kernel_size
                
                # Extract patch and compute convolution
                patch = x_padded[:, :, h_start:h_end, w_start:w_end]
                # (batch, in_c, kh, kw) * (out_c, in_c, kh, kw) -> (batch, out_c)
                output[:, :, i, j] = np.tensordot(patch, self.weights, axes=([1, 2, 3], [1, 2, 3])) + self.biases
        
        return output
    
    def backward(self, grad_output):
        """
        Backward pass of convolution.
        grad_output: gradient from next layer of shape (batch_size, out_channels, out_height, out_width)
        """
        batch_size, out_channels, out_height, out_width = grad_output.shape
        
        # Initialize gradients
        self.grad_weights = np.zeros_like(self.weights)
        self.grad_biases = np.sum(grad_output, axis=(0, 2, 3))
        
        # Gradient with respect to input
        grad_input_padded = np.zeros_like(self.x_padded)
        
        for i in range(out_height):
            for j in range(out_width):
                h_start = i * self.stride
                h_end = h_start + self.kernel_size
                w_start = j * self.stride
                w_end = w_start + self.kernel_size
                
                # Gradient for weights
                patch = self.x_padded[:, :, h_start:h_end, w_start:w_end]
                for k in range(self.out_channels):
                    self.grad_weights[k] += np.sum(
                        patch * grad_output[:, k, i, j][:, np.newaxis, np.newaxis, np.newaxis],
                        axis=0
                    )
                
                # Gradient for input
                for k in range(self.out_channels):
                    grad_input_padded[:, :, h_start:h_end, w_start:w_end] += (
                        self.weights[k] * grad_output[:, k, i, j][:, np.newaxis, np.newaxis, np.newaxis]
                    )
        
        # Remove padding from gradient
        if self.padding > 0:
            grad_input = grad_input_padded[:, :, self.padding:-self.padding, self.padding:-self.padding]
        else:
            grad_input = grad_input_padded
        
        return grad_input
    
    def update_params(self, learning_rate):
        """Update weights using gradient descent."""
        self.weights -= learning_rate * self.grad_weights
        self.biases -= learning_rate * self.grad_biases


# ==================== POOLING LAYER ====================

class MaxPool2D:
    """Max Pooling Layer."""
    
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride
    
    def forward(self, x):
        """
        Forward pass of max pooling.
        x: input of shape (batch_size, channels, height, width)
        """
        self.input = x
        batch_size, channels, in_height, in_width = x.shape
        
        out_height = (in_height - self.pool_size) // self.stride + 1
        out_width = (in_width - self.pool_size) // self.stride + 1
        
        output = np.zeros((batch_size, channels, out_height, out_width))
        self.max_indices = np.zeros((batch_size, channels, out_height, out_width, 2), dtype=int)
        
        for i in range(out_height):
            for j in range(out_width):
                h_start = i * self.stride
                h_end = h_start + self.pool_size
                w_start = j * self.stride
                w_end = w_start + self.pool_size
                
                patch = x[:, :, h_start:h_end, w_start:w_end]
                
                # Reshape for finding max
                patch_reshaped = patch.reshape(batch_size, channels, -1)
                max_idx = np.argmax(patch_reshaped, axis=2)
                
                # Convert flat index to 2D indices within patch
                max_h = max_idx // self.pool_size
                max_w = max_idx % self.pool_size
                
                self.max_indices[:, :, i, j, 0] = h_start + max_h
                self.max_indices[:, :, i, j, 1] = w_start + max_w
                
                output[:, :, i, j] = np.max(patch_reshaped, axis=2)
        
        return output
    
    def backward(self, grad_output):
        """
        Backward pass of max pooling.
        grad_output: gradient from next layer
        """
        batch_size, channels, out_height, out_width = grad_output.shape
        grad_input = np.zeros_like(self.input)
        
        for i in range(out_height):
            for j in range(out_width):
                for b in range(batch_size):
                    for c in range(channels):
                        h_idx = self.max_indices[b, c, i, j, 0]
                        w_idx = self.max_indices[b, c, i, j, 1]
                        grad_input[b, c, h_idx, w_idx] += grad_output[b, c, i, j]
        
        return grad_input


# ==================== FLATTEN LAYER ====================

class Flatten:
    """Flatten layer to convert 4D tensor to 2D."""
    
    def forward(self, x):
        self.input_shape = x.shape
        return x.reshape(x.shape[0], -1)
    
    def backward(self, grad_output):
        return grad_output.reshape(self.input_shape)


# ==================== FULLY CONNECTED LAYER ====================

class Dense:
    """Fully Connected (Dense) Layer."""
    
    def __init__(self, in_features, out_features):
        self.in_features = in_features
        self.out_features = out_features
        
        # Xavier initialization
        scale = np.sqrt(2.0 / in_features)
        self.weights = np.random.randn(in_features, out_features) * scale
        self.biases = np.zeros(out_features)
        
        self.grad_weights = None
        self.grad_biases = None
    
    def forward(self, x):
        """
        Forward pass.
        x: input of shape (batch_size, in_features)
        """
        self.input = x
        return np.dot(x, self.weights) + self.biases
    
    def backward(self, grad_output):
        """
        Backward pass.
        grad_output: gradient from next layer of shape (batch_size, out_features)
        """
        self.grad_weights = np.dot(self.input.T, grad_output)
        self.grad_biases = np.sum(grad_output, axis=0)
        grad_input = np.dot(grad_output, self.weights.T)
        return grad_input
    
    def update_params(self, learning_rate):
        """Update weights using gradient descent."""
        self.weights -= learning_rate * self.grad_weights
        self.biases -= learning_rate * self.grad_biases


# ==================== CNN MODEL ====================

class CNN:
    """
    Convolutional Neural Network.
    
    Architecture:
    - Conv2D (1 -> 8 filters, 3x3) -> ReLU -> MaxPool (2x2)
    - Conv2D (8 -> 16 filters, 3x3) -> ReLU -> MaxPool (2x2)
    - Flatten
    - Dense (400 -> 64) -> ReLU
    - Dense (64 -> 10) -> Softmax
    """
    
    def __init__(self):
        # Layer 1: Conv -> ReLU -> MaxPool
        self.conv1 = Conv2D(in_channels=1, out_channels=8, kernel_size=3, padding=1)
        self.relu1 = ReLU()
        self.pool1 = MaxPool2D(pool_size=2, stride=2)
        
        # Layer 2: Conv -> ReLU -> MaxPool
        self.conv2 = Conv2D(in_channels=8, out_channels=16, kernel_size=3, padding=1)
        self.relu2 = ReLU()
        self.pool2 = MaxPool2D(pool_size=2, stride=2)
        
        # Flatten
        self.flatten = Flatten()
        
        # Fully connected layers
        # After 2 pooling layers: 28x28 -> 14x14 -> 7x7, with 16 channels = 16*7*7 = 784
        self.fc1 = Dense(16 * 7 * 7, 64)
        self.relu3 = ReLU()
        self.fc2 = Dense(64, 10)
        self.softmax = Softmax()
        
        # Loss function
        self.loss_fn = CrossEntropyLoss()
    
    def forward(self, x):
        """Forward pass through the network."""
        # Conv block 1
        x = self.conv1.forward(x)
        x = self.relu1.forward(x)
        x = self.pool1.forward(x)
        
        # Conv block 2
        x = self.conv2.forward(x)
        x = self.relu2.forward(x)
        x = self.pool2.forward(x)
        
        # Flatten and FC layers
        x = self.flatten.forward(x)
        x = self.fc1.forward(x)
        x = self.relu3.forward(x)
        x = self.fc2.forward(x)
        x = self.softmax.forward(x)
        
        return x
    
    def backward(self, grad):
        """Backward pass through the network."""
        # FC layers backward
        grad = self.softmax.backward(grad)
        grad = self.fc2.backward(grad)
        grad = self.relu3.backward(grad)
        grad = self.fc1.backward(grad)
        
        # Unflatten
        grad = self.flatten.backward(grad)
        
        # Conv block 2 backward
        grad = self.pool2.backward(grad)
        grad = self.relu2.backward(grad)
        grad = self.conv2.backward(grad)
        
        # Conv block 1 backward
        grad = self.pool1.backward(grad)
        grad = self.relu1.backward(grad)
        grad = self.conv1.backward(grad)
        
        return grad
    
    def update_params(self, learning_rate):
        """Update all trainable parameters."""
        self.conv1.update_params(learning_rate)
        self.conv2.update_params(learning_rate)
        self.fc1.update_params(learning_rate)
        self.fc2.update_params(learning_rate)
    
    def train_step(self, x_batch, y_batch, learning_rate):
        """Perform one training step."""
        # Forward pass
        predictions = self.forward(x_batch)
        
        # Compute loss
        loss = self.loss_fn.forward(predictions, y_batch)
        
        # Backward pass
        grad = self.loss_fn.backward()
        self.backward(grad)
        
        # Update parameters
        self.update_params(learning_rate)
        
        return loss
    
    def predict(self, x):
        """Make predictions."""
        return self.forward(x)
    
    def evaluate(self, x, y):
        """Evaluate accuracy on given data."""
        predictions = self.predict(x)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(y, axis=1)
        accuracy = np.mean(predicted_classes == true_classes)
        return accuracy


# ==================== TRAINING FUNCTION ====================

def train_cnn(model, X_train, y_train, X_test, y_test, epochs=5, batch_size=32, learning_rate=0.01):
    """Train the CNN model."""
    n_samples = X_train.shape[0]
    n_batches = n_samples // batch_size
    
    print(f"\n{'='*60}")
    print(f"Training CNN from Scratch")
    print(f"{'='*60}")
    print(f"Training samples: {n_samples}")
    print(f"Test samples: {X_test.shape[0]}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Epochs: {epochs}")
    print(f"{'='*60}\n")
    
    for epoch in range(epochs):
        # Shuffle training data
        indices = np.random.permutation(n_samples)
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]
        
        total_loss = 0
        
        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = start_idx + batch_size
            
            x_batch = X_shuffled[start_idx:end_idx]
            y_batch = y_shuffled[start_idx:end_idx]
            
            loss = model.train_step(x_batch, y_batch, learning_rate)
            total_loss += loss
            
            # Print progress
            if (batch_idx + 1) % 100 == 0:
                avg_loss = total_loss / (batch_idx + 1)
                print(f"Epoch {epoch + 1}/{epochs} - Batch {batch_idx + 1}/{n_batches} - Loss: {avg_loss:.4f}")
        
        # Evaluate on test set (using a subset for speed)
        test_subset = min(1000, X_test.shape[0])
        test_accuracy = model.evaluate(X_test[:test_subset], y_test[:test_subset])
        avg_loss = total_loss / n_batches
        
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{epochs} Complete")
        print(f"Average Loss: {avg_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
        print(f"{'='*60}\n")
    
    return model


# ==================== MAIN FUNCTION ====================

def main():
    print("\n" + "="*60)
    print("   CNN FROM SCRATCH - MNIST HANDWRITING RECOGNITION")
    print("="*60)
    
    # Load MNIST dataset
    print("\n[1/3] Loading MNIST dataset...")
    X_train, y_train, X_test, y_test = load_mnist()
    
    print(f"   - Training set: {X_train.shape}")
    print(f"   - Test set: {X_test.shape}")
    
    # One-hot encode labels
    y_train_onehot = one_hot_encode(y_train)
    y_test_onehot = one_hot_encode(y_test)
    
    # Use a subset for faster training (you can increase this)
    train_samples = 5000  # Increase for better accuracy
    test_samples = 1000
    
    X_train_subset = X_train[:train_samples]
    y_train_subset = y_train_onehot[:train_samples]
    X_test_subset = X_test[:test_samples]
    y_test_subset = y_test_onehot[:test_samples]
    
    print(f"   - Using {train_samples} training samples")
    print(f"   - Using {test_samples} test samples")
    
    # Create CNN model
    print("\n[2/3] Creating CNN model...")
    model = CNN()
    print("   - Model architecture created")
    print("   - Conv2D(1->8, 3x3) -> ReLU -> MaxPool(2x2)")
    print("   - Conv2D(8->16, 3x3) -> ReLU -> MaxPool(2x2)")
    print("   - Flatten -> Dense(784->64) -> ReLU -> Dense(64->10) -> Softmax")
    
    # Train the model
    print("\n[3/3] Training model...")
    model = train_cnn(
        model,
        X_train_subset,
        y_train_subset,
        X_test_subset,
        y_test_subset,
        epochs=3,
        batch_size=32,
        learning_rate=0.01
    )
    
    # Final evaluation
    print("\n" + "="*60)
    print("   FINAL EVALUATION")
    print("="*60)
    
    final_accuracy = model.evaluate(X_test_subset, y_test_subset)
    print(f"\n   Final Test Accuracy: {final_accuracy * 100:.2f}%")
    
    # Make some predictions
    print("\n   Sample Predictions:")
    print("   " + "-"*40)
    sample_indices = np.random.choice(test_samples, 10, replace=False)
    predictions = model.predict(X_test_subset[sample_indices])
    
    for i, idx in enumerate(sample_indices):
        true_label = np.argmax(y_test_subset[idx])
        pred_label = np.argmax(predictions[i])
        confidence = predictions[i][pred_label] * 100
        status = "✓" if true_label == pred_label else "✗"
        print(f"   {status} Sample {i+1}: True={true_label}, Predicted={pred_label} (Confidence: {confidence:.1f}%)")
    
    print("\n" + "="*60)
    print("   Training Complete!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
