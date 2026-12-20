import numpy as np
from scipy.io import loadmat


def load_dataset(name, add_bias=True):

    data = loadmat(f"data/{name}.mat")

    Xt = data["Yt"]
    Ct = data["Ct"]
    Xv = data["Yv"]
    Cv = data["Cv"]

    if add_bias:
        # Append a row of ones to absorb the bias into W
        Xt = np.vstack([Xt, np.ones((1, Xt.shape[1]))])


        # Apply the same operation to the validation data
        Xv = np.vstack([Xv, np.ones((1, Xv.shape[1]))])

    return Xt, Ct, Xv, Cv


if __name__ == "__main__":

    for name in ["SwissRollData", "GMMData"]:

        # Load data with and without bias absorption
        Xt, Ct, Xv, Cv = load_dataset(name)
        Xt_raw, Ct_raw, Xv_raw, Cv_raw = load_dataset(
            name, add_bias=False
        )

        # Check dimensions
        assert Xt.shape[0] == Xt_raw.shape[0] + 1
        assert Xv.shape[0] == Xv_raw.shape[0] + 1

        # Check the additional row
        assert np.all(Xt[-1, :] == 1)
        assert np.all(Xv[-1, :] == 1)

        # Check that the original features remain unchanged
        assert np.array_equal(Xt[:-1, :], Xt_raw)
        assert np.array_equal(Xv[:-1, :], Xv_raw)

        # Check that the labels remain unchanged
        assert np.array_equal(Ct, Ct_raw)
        assert np.array_equal(Cv, Cv_raw)

        print(name)
        print("With bias:", Xt.shape)
        print("Without bias:", Xt_raw.shape)
        print("All tests passed")