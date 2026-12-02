
import numpy as np
import matplotlib.pyplot as plt
import os

def gradient_test(func, W, X, C):

    # Random perturbation matrix
    D = np.random.randn(*W.shape)

    original_loss, original_grad = func(W, X, C)

    inner_product = np.sum(original_grad * D)

    epsilon = 0.1

    epsilons = []
    first_errors = []
    second_errors = []

    # Test the gradient using different values of epsilon
    for k in range(1, 9):

        epsilon_k = epsilon * 0.5**k

        W_new = W + epsilon_k * D

        new_loss, _ = func(W_new, X, C)

        predicted_loss = original_loss + epsilon_k * inner_product

        first_error = abs(new_loss - original_loss)
        second_error = abs(new_loss - predicted_loss)

        epsilons.append(epsilon_k)
        first_errors.append(first_error)
        second_errors.append(second_error)

        print(k, first_error, second_error)

    # Convert lists to NumPy arrays
    epsilons = np.array(epsilons)
    first_errors = np.array(first_errors)
    second_errors = np.array(second_errors)

    # Calculate error ratios
    first_ratios = first_errors[:-1] / first_errors[1:] #this calculates the ratio of consecutive first errors, which can help assess the convergence rate of the gradient approximation.
    second_ratios = second_errors[:-1] / second_errors[1:] #this calculates the ratio of consecutive second errors, which can help assess the convergence rate of the gradient approximation.

    print("First error ratios:", first_ratios)
    print("Second error ratios:", second_ratios)

    # Reference lines
    reference_1 = first_errors[0] * (epsilons / epsilons[0])
    reference_2 = second_errors[0] * (epsilons / epsilons[0])**2

    # Plot the errors
    plt.figure()

    plt.loglog(epsilons, first_errors, label="First error")
    plt.loglog(epsilons, second_errors, label="Second error")

    plt.loglog(epsilons, reference_1, "--", label="Slope 1")
    plt.loglog(epsilons, reference_2, "--", label="Slope 2")

    plt.xlabel("Epsilon")
    plt.ylabel("Error")
    plt.title("Gradient Test")
    plt.legend()
    plt.grid(True)

    os.makedirs("figures", exist_ok=True)
    plt.savefig("figures/gradient_test.png", dpi=300, bbox_inches="tight")
    plt.show()

    return epsilons, first_errors, second_errors


if __name__ == "__main__":

    from softmax import softmax_loss_and_gradient

    np.random.seed(42) #each time we run the code, we will get the same random numbers and results. This is useful for debugging and reproducibility.

    n = 5    # Number of features
    m = 100  # Number of samples
    l = 3    # Number of classes

    X = np.random.rand(n, m)

    B = np.ones((1, m))
    X = np.vstack((X, B))

    W = np.random.rand(n + 1, l)

    labels = np.random.randint(0, l, m)
    C = np.eye(l)[labels].T

    print("X shape:", X.shape)
    print("W shape:", W.shape)
    print("C shape:", C.shape)

    col_sums = np.sum(C, axis=0)
    print(np.all(col_sums == 1))

    gradient_test(softmax_loss_and_gradient, W, X, C)
