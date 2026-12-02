"""
B4 - learning rate x mini-batch size sweep for softmax regression on GMM (Part I, item 3).

Same grid as A5 (sweep_swiss.py):
    optimizer      : SGD, Adam
    learning rate  : 0.001, 0.01, 0.1, 0.5
    mini-batch size: 16, 64, 256

Stopping rule, as the assignment asks ("stop when more iterations do not improve
the accuracy, even if the learning rate decreases"):
    - the learning rate is halved every DECAY_EVERY epochs
    - a run stops when validation accuracy has not improved for PATIENCE epochs
      (PATIENCE > DECAY_EVERY, so a run always gets a smaller lr before it is stopped)

Run from the repo root:   py experiments/sweep_gmm.py   (or: py -m experiments.sweep_gmm)
Outputs:
    experiments/results/gmm_sweep.md            - table of all 24 runs, best first (for the report)
    figures/SGD_best_GMMData_accuracy.png  / _loss.png   - best SGD run
    figures/Adam_best_GMMData_accuracy.png / _loss.png   - best Adam run
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_dataset
from src.optimization import stochastic_grad_descent, adam_sgd
from src.softmax import softmax_loss_and_gradient, accuracy
from src.tracker import make_tracker
from test.optimization_test import plot_history

DATASET = "GMMData"
OPTIMIZERS = {"SGD": stochastic_grad_descent, "Adam": adam_sgd}
LEARNING_RATES = [0.001, 0.01, 0.1, 0.5]
BATCH_SIZES = [16, 64, 256]

MAX_EPOCHS = 200
LR_DECAY, DECAY_EVERY = 0.5, 20   # lr is halved every 20 epochs
PATIENCE = 25                     # stop after 25 epochs with no val-accuracy improvement
SAMPLE = 2000                     # subsample size for the per-epoch train/val metrics


if __name__ == "__main__":

    Xt, Ct, Xv, Cv = load_dataset(DATASET)
    print(f"{DATASET}: {Xt.shape[1]} train / {Xv.shape[1]} validation samples, "
          f"{Xt.shape[0] - 1} features, {Ct.shape[0]} classes\n")

    # ---------- 1. Run every combination ----------
    results = []
    for opt_name, optimizer in OPTIMIZERS.items():
        for lr in LEARNING_RATES:
            for batch in BATCH_SIZES:
                np.random.seed(42)  # same subsample + same shuffles in every run -> fair comparison
                W0 = np.zeros((Xt.shape[0], Ct.shape[0]))
                callback, history = make_tracker(Xt, Ct, Xv, Cv, sample=SAMPLE, patience=PATIENCE)

                start = time.time()
                W_final, _ = optimizer(
                    W0, Xt, Ct,
                    grad_func=softmax_loss_and_gradient,
                    epochs=MAX_EPOCHS,
                    learning_rate=lr,
                    batch_size=batch,
                    stopping_threshold=0,   # 0 = never stop on loss change; only the tracker decides
                    callback=callback,
                    lr_decay=LR_DECAY,
                    decay_every=DECAY_EVERY,
                )
                seconds = time.time() - start

                result = {
                    "optimizer": opt_name,
                    "lr": lr,
                    "batch": batch,
                    "epochs": len(history["val_acc"]),
                    "train_acc": accuracy(W_final, Xt, Ct),    # final accuracy on the FULL sets
                    "val_acc": accuracy(W_final, Xv, Cv),
                    "best_val_acc_sample": max(history["val_acc"]),
                    "seconds": seconds,
                    "history": history,
                }
                results.append(result)
                print(f"{opt_name:4s}  lr={lr:<6} batch={batch:<4} epochs={result['epochs']:<4} "
                      f"train={result['train_acc']:5.2f}%  val={result['val_acc']:5.2f}%  ({seconds:.1f}s)")

    # ---------- 2. Table for the report (best validation accuracy first) ----------
    results.sort(key=lambda r: (-r["val_acc"], r["epochs"]))

    table = [
        "| # | optimizer | lr | batch | epochs | train acc % | val acc % | time (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(results, 1):
        table.append(f"| {i} | {r['optimizer']} | {r['lr']} | {r['batch']} | {r['epochs']} | "
                     f"{r['train_acc']:.2f} | {r['val_acc']:.2f} | {r['seconds']:.1f} |")

    header = [
        f"# Softmax regression on {DATASET}: learning rate x batch size sweep",
        "",
        f"Up to {MAX_EPOCHS} epochs; lr halved every {DECAY_EVERY} epochs; stopped after "
        f"{PATIENCE} epochs without validation-accuracy improvement (measured on a random "
        f"subsample of {SAMPLE} samples). Final accuracies below are on the full train/validation sets.",
        "",
    ]
    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/gmm_sweep.md", "w", encoding="utf-8") as f:
        f.write("\n".join(header + table) + "\n")

    print("\n" + "\n".join(table))
    print("\nTable saved to experiments/results/gmm_sweep.md")

    # ---------- 3. Plots for the best SGD run and the best Adam run ----------
    for opt_name in OPTIMIZERS:
        best = next(r for r in results if r["optimizer"] == opt_name)  # sorted -> first one is the best
        plot_history(best["history"], DATASET, f"{opt_name}_best")
        print(f"Best {opt_name}: lr={best['lr']}, batch={best['batch']}, val acc {best['val_acc']:.2f}% "
              f"after {best['epochs']} epochs -> figures/{opt_name}_best_{DATASET}_accuracy.png / _loss.png")
