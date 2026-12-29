# Fashion-MNIST Artificial Neural Network (PyTorch)

An end-to-end Artificial Neural Network (ANN) built from scratch in **PyTorch** to classify grayscale clothing images from the **Fashion-MNIST** dataset (10 classes). This project implements the complete core PyTorch training pipeline—custom dataset handling, mini-batch loading, OOP model definition, and training loop—without high-level wrapper libraries.

## Dataset
* **Fashion-MNIST**: 28×28 grayscale images of clothing items across 10 classes (`0`–`9`), flattened into 784 input features per sample.
* **Preprocessing**: Pixel values in `x_train` / `x_test` are normalized to `[0, 1]` by dividing by `255.0`. Target labels (`y_train` / `y_test`) are kept as integer class IDs (`0`–`9`).

## Pipeline Overview
1. **Custom Dataset (`customdataset`)** — Subclasses `torch.utils.data.Dataset` implementing `__init__`, `__len__`, and `__getitem__`.
2. **DataLoader** — Wraps the custom dataset for mini-batch iteration and shuffling (`shuffle=True`).
3. **Model (`nn.Module`)** — Object-oriented neural network defining layers in `__init__` and data flow in `forward()`.
4. **Training Loop** — Runs forward pass, loss computation, `optimizer.zero_grad()`, backpropagation (`loss.backward()`), and weight updates (`optimizer.step()`), tracking average epoch loss.

## Setup & Usage
1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd <your-repo-name>
