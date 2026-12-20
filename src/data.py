import numpy as np
from scipy.io import loadmat


def load_dataset(name):

    data = loadmat(f"data/{name}.mat")

    Xt = data["Yt"]
    Ct = data["Ct"]
    Xv = data["Yv"]
    Cv = data["Cv"]

   # Append a row of ones to absorb the bias into W

    Xt = np.vstack([Xt, np.ones((1, Xt.shape[1]))])

   # Apply the same operation to the validation data
    Xv = np.vstack([Xv, np.ones((1, Xv.shape[1]))])

    return Xt, Ct, Xv, Cv


if __name__ == "__main__":

    Xt, Ct, Xv, Cv = load_dataset("SwissRollData")

    print("Xt shape:", Xt.shape)
    print("Ct shape:", Ct.shape)
    print("Xv shape:", Xv.shape)
    print("Cv shape:", Cv.shape)
    print(np.all(Xt[-1, :] == 1))
    print(np.all(Xv[-1, :] == 1))