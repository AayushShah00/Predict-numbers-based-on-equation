Simple PyTorch Linear Regression Model

This repository contains a single Python script (linear_regression.py - assuming the user saves the code as this) that implements a fundamental machine learning model: Linear Regression, built from scratch using the PyTorch library.

The purpose of this script is to demonstrate the core components of a typical deep learning workflow:

Creating synthetic data.

Defining a model architecture (nn.Module).

Setting up a Loss Function and Optimizer.

Executing a training and evaluation loop.

Visualizing the results (Loss Curves).

Prerequisites

To run this script, you need to have Python and the following libraries installed:

torch (PyTorch)

numpy

matplotlib

You can install the required packages using pip:

pip install torch numpy matplotlib


How to Run

Save the provided code into a file named linear_regression.py.

Execute the script from your terminal:

python linear_regression.py


Project Details

1. Synthetic Data Generation

The script generates a synthetic dataset based on the simple linear equation:

$$y = \text{weight} \cdot X + \text{bias}$$

The initial "true" values for the parameters are set as:

weight = 0.6

bias = 0.3

The data is split into 80% for training and 20% for testing.

2. Model Architecture

The model is defined within the linearRegressionModel class, which inherits from torch.nn.Module. It initializes two learnable parameters (self.weights and self.bias) using nn.Parameter and defines the forward pass to perform the linear operation.

3. Training Process

The model is trained for 5000 epochs.

Loss Function: nn.L1Loss() (Mean Absolute Error) is used to calculate the difference between the model's prediction and the true values.

Optimizer: torch.optim.SGD() (Stochastic Gradient Descent) with a learning rate (lr) of 0.01 is used to update the model's parameters based on the loss gradient.

4. Expected Results (Visualization)

Upon completion, the script will display a plot showing the Training and Test Loss Curves over the epochs.

Expected behavior: Since the problem is simple and the data is perfectly linear, you should see both the training loss and the test loss curves rapidly decrease and flatten out to a value close to zero, demonstrating that the model successfully learned the underlying relationship ($y = 0.6X + 0.3$).

Customization

You can easily modify the script to experiment with different parameters:

Change the True Relationship: Modify weight and bias at the beginning of the script to change the linear relationship the model needs to learn.

# Change this to anything you want
weight = 1.2
bias = -0.5


Adjust Training Time: Change the epochs variable to train for more or fewer iterations. For simple linear relationships, 5000 is often sufficient for convergence.

epochs = 1000 # Train faster


Change Learning Rate: Experiment with the lr value in the optimizer setup. A larger lr (e.g., 0.1) might converge faster but risk overshooting the minimum, while a smaller lr (e.g., 0.001) will be slower but potentially more stable.
