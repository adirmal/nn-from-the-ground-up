import numpy as np
from src.softmax import softmax_loss_and_gradient

#Stochastic == random
'''as seen in 'search: stochast'''


#Epoch == Enough steps to see the whole dataset once
#Mini-batch	== a small group of samples used for one step
'''regular SGD'''
def stochastic_grad_descent(W, X, C, grad_func=None, 
                            epochs=100, learning_rate=0.01, 
                            batch_size=32, stopping_threshold=1e-6, callback=None,
                            lr_decay=1.0, decay_every=50):
    m = X.shape[1]  # The number of data points
    new_w = W.copy()
    previous_loss = np.inf
    history = []
    if grad_func is None:
        grad_func = softmax_loss_and_gradient

    for k in range(epochs):
        lr = learning_rate * lr_decay ** (k // decay_every)  # decays every decay_every epochs
        # Shuffle the data
        indices = np.random.permutation(m)
        X = X[:, indices] #choosing the correct random x_i
        C = C[:, indices] #choosing the correct random y_i
        
        epoch_loss = 0.0
        num_of_batches = 0
        for start in range(0, m, batch_size):
            batch_X = X[:, start : start + batch_size]
            batch_C = C[:, start : start + batch_size]
            loss, g = grad_func(new_w, batch_X, batch_C)
            new_w -= lr * g
            epoch_loss += loss
            num_of_batches += 1

        epoch_loss /= num_of_batches
        history.append(epoch_loss)
        
        if callback is not None and callback(k, new_w):
            return new_w, history

        if abs(previous_loss - epoch_loss) < stopping_threshold:
            return new_w ,history
        previous_loss = epoch_loss
    return new_w, history


'''Optimized SGD -> ADAM'''
def adam_sgd(W, X, C, grad_func=None, epochs=100, learning_rate=0.01,
         batch_size=32, beta1=0.9, beta2=0.999, eps=1e-8,
         stopping_threshold=1e-6, callback=None,
         lr_decay=1.0, decay_every=50):
    m = X.shape[1]
    new_w = W.copy()
    previous_loss = np.inf
    history = []
    if grad_func is None:
        grad_func = softmax_loss_and_gradient

    '''ADAM ADDITIONS'''
    m2 = np.zeros_like(new_w)
    v = np.zeros_like(new_w)
    t = 0
    '''ADAM ADDITIONS END'''

    for k in range(epochs):
        lr = learning_rate * lr_decay ** (k // decay_every)  # decays every decay_every epochs
        indices = np.random.permutation(m)
        X = X[:, indices]
        C = C[:, indices]

        epoch_loss = 0.0
        num_of_batches = 0
        for start in range(0, m, batch_size):
            batch_X = X[:, start : start + batch_size]
            batch_C = C[:, start : start + batch_size]
            loss, g = grad_func(new_w, batch_X, batch_C)

            '''ADAM ADDITIONS'''
            t += 1
            m2 = beta1 * m2 + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * g**2
            m_hat = m2 / (1 - beta1**t)
            v_hat = v / (1 - beta2**t)
            new_w -= lr * m_hat / (np.sqrt(v_hat) + eps)
            '''ADAM ADDITIONS END'''
            
            epoch_loss += loss
            num_of_batches += 1
        epoch_loss /= num_of_batches
        history.append(epoch_loss)
        if callback is not None and callback(k, new_w):
            return new_w, history

        if abs(previous_loss - epoch_loss) < stopping_threshold:
            return new_w, history
        previous_loss = epoch_loss

    return new_w, history