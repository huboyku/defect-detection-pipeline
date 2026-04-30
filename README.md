# Defect Detection ML Pipeline

An end-to-end computer vision pipeline for synthetic semiconductor defect detection using PyTorch.

This project demonstrates a production-oriented machine learning workflow including dataset generation, model training, validation, inference benchmarking, and performance profiling.

---

# Project Overview

This project simulates a simplified semiconductor defect detection workflow.

Synthetic grayscale images are generated to represent different wafer inspection outcomes:

* `normal`
* `scratch`
* `spot`

A convolutional neural network (CNN) is trained to classify defect types. The project also includes:

* validation and confusion matrix analysis
* model save/load workflow
* inference benchmarking
* CPU and memory profiling
* throughput and latency measurements

The goal of the project is not only to train a model, but also to explore software engineering and systems considerations involved in deploying ML workloads.

---

# Features

* Synthetic defect image generation
* CNN-based image classification using PyTorch
* Training and validation pipeline
* Confusion matrix analysis
* Saved model inference (`predict.py`)
* Inference benchmarking
* Latency and throughput analysis
* CPU thread and memory profiling
* Modular project structure

---

# Technologies Used

* Python
* PyTorch
* Torchvision
* NumPy
* OpenCV
* Scikit-learn
* Pillow
* psutil
* Matplotlib

---

# Project Structure

```text
project-root/
│
├── src/
│   ├── benchmark_inference.py
│   ├── data_generator.py
│   ├── model.py
│   ├── predict.py
│   ├── train.py
│   └── utils.py
│
├── models/
│   └── simple_cnn.pth
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Dataset Generation

The dataset is synthetically generated using NumPy and OpenCV.

Images are grayscale and resized to `128x128`.

Each class simulates a different inspection condition:

| Class   | Description        |
| ------- | ------------------ |
| normal  | Random noise only  |
| scratch | Line-shaped defect |
| spot    | Circular defect    |

Example preprocessing pipeline:

```python
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])
```

---

# Model Architecture

The project uses a lightweight CNN implemented in PyTorch.

Architecture summary:

* 2 convolution layers
* ReLU activation
* max pooling
* fully connected classifier

The model is intentionally kept simple to focus on the ML systems workflow and inference analysis.

---

# Training Pipeline

Training is implemented in `train.py`.

Main components:

* `DataLoader`
* `CrossEntropyLoss`
* `Adam` optimizer
* training/validation split
* accuracy tracking
* confusion matrix evaluation

Example training output:

```text
Epoch 5/5
Train Loss: 0.5103
Train Accuracy: 0.9167
Validation Loss: 0.5157
Validation Accuracy: 0.8000
```

---

# Confusion Matrix Analysis

Validation predictions are analyzed using a confusion matrix.

Example:

```text
[[21  0  0]
 [ 0 15  0]
 [ 3  3 18]]
```

Observations:

* `normal` and `scratch` classes are classified reliably
* `spot` defects are more challenging and occasionally confused with other classes

This analysis helps identify class-level weaknesses beyond overall accuracy.

---

# Model Saving and Loading

After training, model weights are saved using:

```python
torch.save(model.state_dict(), "models/simple_cnn.pth")
```

Inference loads the model separately:

```python
model = SimpleCNN()
model.load_state_dict(torch.load("models/simple_cnn.pth"))
model.eval()
```

This mirrors common production-style PyTorch workflows where model architecture and weights are managed independently.

---

# Prediction Pipeline

`predict.py` performs single-image inference.

The pipeline:

1. Loads the trained model
2. Applies preprocessing transforms
3. Runs inference
4. Applies softmax
5. Returns predicted class and confidence score

Example:

```text
Prediction: spot
Confidence: 0.8855
```

---

# Inference Benchmarking

`benchmark_inference.py` measures:

* latency per image
* throughput
* memory usage
* CPU usage
* PyTorch CPU thread count

Benchmarking is repeated multiple times to reduce measurement noise.

Example benchmark:

```text
Batch size: 8 |
Latency/image: 1.99 ms |
Throughput: 507.25 images/sec |
Memory: 652.97 MB
```

Key observation:

* batching improves throughput
* larger batches increase memory usage
* beyond a certain point, larger batches may not improve performance

---

# Performance Profiling

The project includes lightweight system profiling utilities using `psutil`.

Measured metrics:

* process memory usage
* CPU utilization
* process ID
* PyTorch thread count

This helps analyze deployment trade-offs and system-level inference behavior.

---

# How to Run

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 2. Generate synthetic data

```bash
python3 src/data_generator.py
```

---

## 3. Train model

```bash
python3 src/train.py
```

---

## 4. Run prediction

```bash
python3 src/predict.py
```

---

## 5. Run inference benchmark

```bash
python3 src/benchmark_inference.py
```

---

# Future Improvements

Potential next steps:

* OpenCV preprocessing pipeline
* Data augmentation
* TorchScript optimization
* Quantization
* FastAPI inference service
* Docker deployment
* GPU benchmarking
* Real-world dataset integration
* Precision / recall / F1 analysis
* Advanced CNN architectures

---

# Goals

This project was designed to explore:

* production-oriented ML workflows
* inference optimization concepts
* performance benchmarking
* ML systems engineering
* PyTorch training and deployment patterns
* CPU resource profiling

---

# License

This project is intended for educational and portfolio purposes.
