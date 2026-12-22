import numpy as np


class SoftmaxHead:
    #dim is d, the number of features from the previous layer
    def __init__(self, in_dim, num_classes):

        # Save the dimensions
        self.in_dim = in_dim
        self.num_classes = num_classes

    def init_params(self, rng):

        # Initialize weights
        W = rng.normal(
            loc=0,
            scale=0.1,
            size=(self.num_classes, self.in_dim)
        )

        # Initialize biases
        b = np.zeros((self.num_classes, 1))

        return {"W": W, "b": b}

    def logits(self, H, params):

        # Retrieve the parameters
        W = params["W"]
        b = params["b"]

        # Calculate the logits
        Z = W @ H + b

        return Z
    
    def probabilities(self, H, params):

        Z = self.logits(H, params)

        # Subtract the maximum logit of each sample
        z_max = np.max(Z, axis=0, keepdims=True)
        z_stable = Z - z_max
        # Calculate the exponentials
        exp_z = np.exp(z_stable)
        # Normalize each column
        P = exp_z / np.sum(exp_z, axis=0, keepdims=True)

        return P


    def loss_and_backward(self, H, Y, params):

        W = params["W"]
        m = H.shape[1]

        # Calculate probabilities
        P = self.probabilities(H, params)

        # Calculate cross entropy loss
        loss = -np.sum(Y * np.log(P )) / m

        # Calculate the gradient with respect to Z
        delta = (P-Y)/m

        # Calculate the gradient with respect to W
        dW = delta @ H.T

        # Calculate the gradient with respect to b
        db = delta @ np.ones((m, 1))

        # Calculate the gradient with respect to H
        dH = W.T @ delta

        return loss, dH, {"W": dW, "b": db}