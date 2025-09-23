import numpy as np

# Activation function (sigmoid) and its derivative
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_deriv(x):
    return x * (1 - x)

# XOR dataset
X = np.array([[0,0],
              [0,1],
              [1,0],
              [1,1]])
y = np.array([[0],
              [1],
              [1],
              [0]])

# Random seed for reproducibility
np.random.seed(42)

# Network architecture
input_size = 2
hidden_size = 2
output_size = 1
learning_rate = 0.1

# Initialize weights and biases
W1 = np.random.uniform(-1, 1, (input_size, hidden_size))
b1 = np.zeros((1, hidden_size))
W2 = np.random.uniform(-1, 1, (hidden_size, output_size))
b2 = np.zeros((1, output_size))

# Training loop
epochs = 10000
for epoch in range(epochs):
    # ---- Forward pass ----
    z1 = np.dot(X, W1) + b1
    a1 = sigmoid(z1)

    z2 = np.dot(a1, W2) + b2
    a2 = sigmoid(z2)

    # ---- Loss (MSE) ----
    loss = np.mean((y - a2) ** 2)

    # ---- Backpropagation ----
    error = y - a2
    d_a2 = error * sigmoid_deriv(a2)

    error_hidden = d_a2.dot(W2.T)
    d_a1 = error_hidden * sigmoid_deriv(a1)

    # ---- Gradient Descent ----
    W2 += a1.T.dot(d_a2) * learning_rate
    b2 += np.sum(d_a2, axis=0, keepdims=True) * learning_rate
    W1 += X.T.dot(d_a1) * learning_rate
    b1 += np.sum(d_a1, axis=0, keepdims=True) * learning_rate

    # Print progress every 2000 epochs
    if epoch % 2000 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.4f}")

# ---- Final predictions ----
print("\nFinal predictions:")
print(a2.round(3))
