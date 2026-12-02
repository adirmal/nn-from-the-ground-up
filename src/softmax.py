import numpy as np


def softmax_loss_and_gradient(W, X, C):
    num_of_classes = W.shape[1] #l
    num_of_samples = X.shape[1] #m
    Z = W.T @ X
    max_Z = np.max(Z, axis=0, keepdims=True) #the maximum value of each sample's logits
    z_shifted = Z - max_Z # the shifted logits to avoid numerical instability
    exp_z = np.exp(z_shifted) #the exponentials of the shifted logits
    sum_exp_z = np.sum(exp_z, axis=0, keepdims=True) #the sum of the exponentials for each sample
    P = exp_z / sum_exp_z
    log_p = z_shifted - np.log(sum_exp_z)  #becuase algorithm is more stable when we use log-sum-exp trick
    loss = -np.sum(C * log_p) / num_of_samples #the average loss
    grad_W = X @ (P - C).T / num_of_samples #the gradient of the loss with respect to W
    
    return loss, grad_W

def accuracy(W, X, C): #this function calculates the accuracy of the model's predictions given the weights W, input data X, and true labels C.
    Z = W.T @ X
    predictions = np.argmax(Z, axis=0)
    true_labels = np.argmax(C, axis=0)
    acc = np.mean(predictions == true_labels) * 100 #the accuracy is calculated as the percentage of correct predictions out of the total number of samples.
    return acc

