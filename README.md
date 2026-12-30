# NumPy Digit Classifier

A neural network built from scratch in NumPy that classifies handwritten digits, with no PyTorch, TensorFlow, or scikit-learn. It reaches **97.43% test accuracy** on MNIST.

**[Try the live demo](https://ethanborick.github.io/numpy-digit-classifier/demo/)**: draw a digit and watch it guess.

## How it works

| Layer | Size | Activation |
|---|---|---|
| Input | 784 (28 × 28 pixels) | none |
| Hidden | 128 | ReLU |
| Output | 10 (digits 0–9) | Softmax |

The network has 101,770 parameters. The forward pass, backpropagation, and weight updates are all written by hand in [`src/network.py`](src/network.py).

- **Loss:** cross-entropy
- **Optimizer:** mini-batch stochastic gradient descent
- **Initialization:** He initialization for the hidden layer, small random weights for the output layer

## Results

| Setting | Value |
|---|---|
| Training / validation / test images | 50,000 / 10,000 / 10,000 |
| Epochs | 15 |
| Batch size | 64 |
| Learning rate | 0.1 |
| Validation accuracy | 97.22% |
| **Test accuracy** | **97.43%** |

The test set was kept out of training and used only for the final score.

## The demo

The demo runs entirely in the browser. The trained weights are exported from NumPy, and the forward pass is reimplemented in JavaScript.

Raw drawings don't look like MNIST images, so each one is prepared the way MNIST was: scaled to fit a 20 × 20 box, then centered in a 28 × 28 image by its center of mass. This lets the network recognize digits of any size, drawn anywhere on the canvas.

## Run it yourself

```bash
git clone https://github.com/ethanborick/numpy-digit-classifier.git
cd numpy-digit-classifier
pip install numpy matplotlib

python src/train.py             # download MNIST, train, and save the weights
python src/export_weights.py    # export the weights for the demo
```

Then open `demo/index.html` in a browser.

## Project structure

```
numpy-digit-classifier/
├── src/
│   ├── data.py              # downloads and prepares MNIST
│   ├── network.py           # the neural network
│   ├── train.py             # training loop
│   └── export_weights.py    # converts the weights for the demo
├── demo/
│   ├── index.html           # drawing page
│   └── weights.js           # exported weights
└── data/
    ├── mnist.npz            # handwritten digits
    └── weights.npz          # trained weights
```
