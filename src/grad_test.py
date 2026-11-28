import numpy as np
from softmax import     softmax_loss_and_gradient

n = 5   # Number of features
m = 100 # Number of samples
l = 3   # Number of classes

X = np.random.rand(n, m)  # Random feature matrix
B= np.ones((1, m))  # Bias term
X = np.vstack((X, B))  # Add bias term to the feature matrix
W = np.random.rand(n + 1, l)  # Random weight matrix
print ("X shape:", X.shape)
print ("w shape:", W.shape)

labels = np.random.randint(0, l, m)
C = np.eye(l)[labels].T
print ("C shape:", C.shape)

col_sums = np.sum(C, axis=0)
print(np.all(col_sums == 1))

D = np.random.randn(n + 1, l)  # Random perturbation matrix
original_loss, original_grad = softmax_loss_and_gradient(W, X, C)
epsilon = 0.1
W_new = W + epsilon * D

new_loss, new_grad = softmax_loss_and_gradient(W_new, X, C)
first_error = abs(new_loss - original_loss)

inner_product = np.sum(original_grad * D)

predicted_loss = original_loss + epsilon * inner_product
second_error = abs(new_loss - predicted_loss)

epsilon = 0.1

#The following code tests the gradient using different values of epsilon and prints the errors for each value. The first error is the absolute difference between the new loss and the original loss, while the second error is the absolute difference between the new loss and the predicted loss based on the gradient.
first_errors = []
second_errors = []

for k in range(1, 9):
    epsilon_k = epsilon * 0.5**k

    W_new = W + epsilon_k * D   

    new_loss, _ = softmax_loss_and_gradient(W_new, X, C)

    predicted_loss =   original_loss + epsilon_k * inner_product

    first_error = abs(new_loss - original_loss)
    second_error = abs(new_loss - predicted_loss)

    first_errors.append(first_error)
    second_errors.append(second_error)

    print(k, first_error, second_error)
    
    
#checking the pase of the errors
import matplotlib.pyplot as plt

iterations = range(1, 9)

plt.semilogy(iterations, first_errors, label="First error")
plt.semilogy(iterations, second_errors, label="Second error")

plt.xlabel("Iteration")
plt.ylabel("Error")
plt.title("Softmax Gradient Test")
plt.legend()
plt.grid(True)
plt.savefig("gradient_test.png", dpi=300, bbox_inches="tight")
plt.show()