import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from scipy.io import loadmat

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.optimization import stochastic_grad_descent, adam_sgd


d_swiss = loadmat("data/SwissRollData.mat")

Yt_swiss, Ct_swiss = d_swiss["Yt"], d_swiss["Ct"]
Yv_swiss, Cv_swiss = d_swiss["Yv"], d_swiss["Cv"]
Xt_swiss = np.vstack([Yt_swiss, np.ones((1, Yt_swiss.shape[1]))])
Xv_swiss = np.vstack([Yv_swiss, np.ones((1, Yv_swiss.shape[1]))])
W0_swiss = np.zeros([Xt_swiss.shape[0], Ct_swiss.shape[0]])

d_GMM = loadmat("data/GMMData")

Yt_GMM, Ct_GMM = d_GMM["Yt"], d_GMM["Ct"]
Yv_GMM, Cv_GMM = d_GMM["Yv"], d_GMM["Cv"]
Xt_GMM = np.vstack([Yt_GMM, np.ones((1, Yt_GMM.shape[1]))])
Xv_GMM = np.vstack([Yv_GMM, np.ones((1, Yv_GMM.shape[1]))])
W0_gmm = np.zeros([Xt_GMM.shape[0], Ct_GMM.shape[0]])


new_W1 , history1 = stochastic_grad_descent(W0_swiss, Xt_swiss, Ct_swiss)
new_W2, history2 = stochastic_grad_descent(W0_gmm, Xt_GMM, Ct_GMM)
new_W3, history3 = adam_sgd(W0_gmm, Xt_GMM, Ct_GMM)

fig, axes = plt.subplots(1, 3, figsize=(10,4))
axes[0].plot(range(1, len(history1) + 1), history1)
axes[0].set_title("Swiss Roll")
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("loss")

axes[1].plot(range(1, len(history2) + 1), history2)
axes[1].set_title("GMM")
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("loss")

axes[2].plot(range(1, len(history2) + 1), history2)
axes[2].set_title("GMM ADAM SGD")
axes[2].set_xlabel("epoch")
axes[2].set_ylabel("loss")

plt.tight_layout()
plt.savefig("swissroll_loss", dpi = 150, bbox_inches = "tight")
plt.show()
