import numpy as np
from src.softmax import softmax_loss_and_gradient

#Stochastic == random
'''as seen in 'search: stochast'''


#Epoch == Enough steps to see the whole dataset once
#Mini-batch	== a small group of samples used for one step
'''regular SGD'''

def stochastic_grad_descent(W, X, C, grad_func=None,
                            epochs=100, learning_rate=0.01,
                            batch_size=32, stopping_threshold=1e-6,
                            callback=None, lr_decay=1.0,
                            decay_every=50):

    m = X.shape[1]
    new_w = W.copy()
    previous_loss = np.inf
    history = []

    if grad_func is None:
        grad_func = softmax_loss_and_gradient

    for k in range(epochs):

        # Update the learning rate
        lr = learning_rate * lr_decay ** (k // decay_every)

        # Randomly shuffle the data samples
        indices = np.random.permutation(m)
        X = X[:, indices]
        C = C[:, indices]

        # Loop over the mini-batches
        for start in range(0, m, batch_size):

            batch_X = X[:, start:start + batch_size]
            batch_C = C[:, start:start + batch_size]

            # Compute the mini-batch gradient
            _, g = grad_func(new_w, batch_X, batch_C)

            # Apply a gradient descent step
            new_w -= lr * g

        # Calculate the loss after the epoch
        epoch_loss, _ = grad_func(new_w, X, C)
        history.append(epoch_loss)

        if callback is not None and callback(k, new_w):
            return new_w, history

        if abs(previous_loss - epoch_loss) < stopping_threshold:
            return new_w, history

        previous_loss = epoch_loss

    return new_w, history



'''Optimized SGD -> ADAM'''

def adam_sgd(W, X, C, grad_func=None,
             epochs=100, learning_rate=0.01,
             batch_size=32, beta1=0.9, beta2=0.999,
             eps=1e-8, stopping_threshold=1e-6,
             callback=None, lr_decay=1.0, decay_every=50):

    m = X.shape[1]
    new_w = W.copy()
    previous_loss = np.inf
    history = []

    if grad_func is None:
        grad_func = softmax_loss_and_gradient

    # Initialize the first and second moments
    momentum = np.zeros_like(new_w)
    v = np.zeros_like(new_w)
    t = 0

    for k in range(epochs):

        # Update the learning rate
        lr = learning_rate * lr_decay ** (k // decay_every)

        # Randomly shuffle the data samples
        indices = np.random.permutation(m)
        X = X[:, indices]
        C = C[:, indices]

        for start in range(0, m, batch_size):

            batch_X = X[:, start:start + batch_size]
            batch_C = C[:, start:start + batch_size]

            # Compute the mini-batch gradient
            _, g = grad_func(new_w, batch_X, batch_C)

            t += 1

            # Update the first moment
            momentum = beta1 * momentum + (1 - beta1) * g

            # Update the second moment
            v = beta2 * v + (1 - beta2) * g**2

            # Bias correction
            m_hat = momentum / (1 - beta1**t)
            v_hat = v / (1 - beta2**t)

            # Apply the ADAM update
            new_w -= lr * m_hat / (np.sqrt(v_hat) + eps)

        # Calculate the loss after the epoch
        epoch_loss, _ = grad_func(new_w, X, C)
        history.append(epoch_loss)

        if callback is not None and callback(k, new_w):
            return new_w, history

        if abs(previous_loss - epoch_loss) < stopping_threshold:
            return new_w, history

        previous_loss = epoch_loss

    return new_w, history
