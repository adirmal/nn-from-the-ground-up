import numpy as np
import matplotlib.pyplot as plt
import os
"""
    func is the layer actiation function
    q is the input we do a distturbance on
    U is a random matrix we do for the jacobian transpose test
    G is the gradient we got from the backward pass
    """
 
def jacobian_transpose_test(func, q, U, G, rng, name):

    # Generate a random perturbation direction
    D = rng.normal(size=q.shape)
    D = D / np.linalg.norm(D)

    # Calculate the original scalar function value
    g0 = np.sum(U * func(q)) #here is where we do the inner product of the Jacobian matrix and and U matrix (the value of the new defined function g(q) = U^T * f(q))

    # Calculate the directional derivative
    inner_product = np.sum(G * D)

    first_errors = []
    second_errors = []

    epsilon = 0.1

    for k in range(1, 9):

        epsilon_k = epsilon * 0.5**k

        # Perturb the tested variable
        q_new = q + epsilon_k * D

        # Evaluate the perturbed function
        g_new = np.sum(U * func(q_new))

        # First-order Taylor approximation
        predicted_g = g0 + epsilon_k * inner_product

        # Calculate errors
        first_error = abs(g_new - g0)
        second_error = abs(g_new - predicted_g)

        first_errors.append(first_error)
        second_errors.append(second_error)

    first_errors = np.array(first_errors)
    second_errors = np.array(second_errors)

    # Calculate error ratios
    first_ratios = first_errors[:-1] / first_errors[1:]
    second_ratios = np.divide(
    second_errors[:-1],
    second_errors[1:],
    out=np.full_like(second_errors[:-1], np.nan),
    where=second_errors[1:] != 0
)

    print(name)
    print("First error ratios:", first_ratios)
    print("Second error ratios:", second_ratios)

    # Plot the errors
    iterations = np.arange(1, 9)

    plt.figure()

    plt.semilogy(iterations, first_errors,
                 label="Zero order approximation")

    plt.semilogy(iterations, second_errors,
                 label="First order approximation")

    plt.xlabel("k")
    plt.ylabel("Error")
    plt.title(f"Jacobian Transpose Test - {name}")
    plt.legend()
    plt.grid(True)

    os.makedirs("figures/part2", exist_ok=True)

    plt.savefig(
        f"figures/part2/{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()