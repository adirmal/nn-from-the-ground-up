"""
Least squares demo (Part I, item 2):
verify that our SGD / ADAM optimizers really minimize a known problem.

    min_w  1/(2m) * ||A w - b||^2

We compute the reference solution using the normal equations, so we can measure how close
the optimizer gets to it after every epoch.

Run from the repo root:   py src/least_squares_demo.py
Output:                   figures/least_squares_convergence.png
"""
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.least_squares import least_squares_loss_and_gradient
from src.optimization import stochastic_grad_descent, adam_sgd

np.random.seed(0)  # same data and same results every run


# ---------- 1. Synthetic data ----------
m, n = 500, 10                                   # 500 samples, 10 unknowns
A = np.random.randn(m, n)
x_true = np.random.randn(n, 1)
b = A @ x_true + 0.01 * np.random.randn(m, 1)    # small noise, so no w fits perfectly

# Optimizer format: samples are COLUMNS of X, targets are one row c
X, c = A.T, b.T                                  # X: (n, m), c: (1, m)


# ---------- 2. The exact answer ----------
# Solve the normal equations
x_star = np.linalg.solve(A.T @ A, A.T @ b)
loss_star, _ = least_squares_loss_and_gradient(x_star, X, c)   # the lowest possible loss


# ---------- 3. Callback: distance to x* after every epoch ----------
def make_distance_tracker():
    distances = []

    def callback(epoch, w):
        distances.append(np.linalg.norm(w - x_star))
        return False                             # never stop early - run all epochs

    return callback, distances


# ---------- 4. Run the optimizers ----------
EPOCHS = 100
BATCH = 32
w0 = np.zeros((n, 1))

runs = {
    # name: (optimizer, its settings)
    "SGD (lr=0.05)":            (stochastic_grad_descent, dict(learning_rate=0.05)),
    "SGD + lr decay (x0.5/20)": (stochastic_grad_descent, dict(learning_rate=0.05, lr_decay=0.5, decay_every=20)),
    "ADAM (lr=0.05)":           (adam_sgd,                dict(learning_rate=0.05)),
}

results = {}
for name, (optimizer, settings) in runs.items():
    callback, distances = make_distance_tracker()
    w, loss_history = optimizer(
        w0, X, c,
        grad_func=least_squares_loss_and_gradient,
        epochs=EPOCHS,
        batch_size=BATCH,
        stopping_threshold=0,                    # 0 = never stop on loss change
        callback=callback,
        **settings,
    )
    results[name] = (loss_history, distances)
    print(f"{name:26s} final loss = {loss_history[-1]:.3e}   ||w - x*|| = {distances[-1]:.3e}")

print(f"{'optimal (lstsq)':26s} loss       = {loss_star:.3e}")


# ---------- 5. Plots ----------
fig, (ax_loss, ax_dist) = plt.subplots(1, 2, figsize=(12, 4.5))

for name, (loss_history, distances) in results.items():
    epochs = np.arange(1, len(loss_history) + 1)
    ax_loss.semilogy(epochs, loss_history, label=name)
    ax_dist.semilogy(epochs, distances, label=name)

ax_loss.axhline(loss_star, color="black", linestyle="--", label="optimal loss f(x*)")
ax_loss.set_title("Least squares: loss per epoch")
ax_loss.set_xlabel("epoch")
ax_loss.set_ylabel("loss (log scale)")
ax_loss.grid(True, which="both", alpha=0.3)
ax_loss.legend()

ax_dist.set_title("Least squares: distance to the exact solution")
ax_dist.set_xlabel("epoch")
ax_dist.set_ylabel(r"$\|w - x^*\|$ (log scale)")
ax_dist.grid(True, which="both", alpha=0.3)
ax_dist.legend()

plt.tight_layout()
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/least_squares_convergence.png", dpi=300, bbox_inches="tight")
plt.show()
