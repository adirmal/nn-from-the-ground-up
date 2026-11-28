import numpy as np


#Stochastic == random
'''as seen in 'search: stochast'''

'''leon's gd - need to delete after merge'''
def softmax_loss_and_gradient(W, X, C):
    num_of_samples = X.shape[1] #m
    Z = W.T @ X
    max_Z = np.max(Z, axis=0, keepdims=True) #the maximum value of each sample's logits
    z_shifted = Z - max_Z # the shifted logits to avoid numerical instability
    exp_z = np.exp(z_shifted) #the exponentials of the shifted logits
    sum_exp_z = np.sum(exp_z, axis=0, keepdims=True)   #the sum of the exponentials for each sample
    P = exp_z / sum_exp_z
    log_p = z_shifted - np.log(sum_exp_z)  #becuase algorithm is more stable when we use log-sum-exp trick
    loss = -np.sum(C * log_p) / num_of_samples #the average loss
    grad_W = X @ (P - C).T / num_of_samples      #the gradient of the loss with respect to W

    return loss, grad_W


#Epoch == Enough steps to see the whole dataset once
#Mini-batch	== a small group of samples used for one step
'''regular SGD'''
def stochastic_grad_descent(W, X, C, grad_func=None, 
                            epochs=100, learning_rate=0.1, 
                            batch_size=32, stopping_threshold=1e-6):
    m = X.shape[1]  # The number of data points
    new_w = W.copy()
    previous_loss = np.inf
    num_of_batches = m // batch_size
    history = []
    if grad_func is None:
        grad_func = softmax_loss_and_gradient

    for k in range(epochs):
        # Shuffle the data
        indices = np.random.permutation(m)
        X = X[:, indices] #choosing the correct random x_i
        C = C[:, indices] #choosing the correct random y_i
        
        epoch_loss = 0.0
        for i in range(num_of_batches):
            start = i * batch_size
            batch_X = X[:, start : start + batch_size]
            batch_C = C[:, start : start + batch_size]
            loss, g = grad_func(new_w, batch_X, batch_C)
            new_w -= learning_rate * g
            epoch_loss += loss
        epoch_loss /= num_of_batches
        history.append(epoch_loss)

        if abs(previous_loss - epoch_loss) < stopping_threshold:
            return new_w ,history
        previous_loss = epoch_loss
    return new_w, history


'''Optimized SGD -> ADAM'''
def adam_sgd(W, X, C, grad_func=None, epochs=100, learning_rate=0.001,
         batch_size=32, beta1=0.9, beta2=0.999, eps=1e-8,
         stopping_threshold=1e-6):
    m = X.shape[1]
    new_w = W.copy()
    previous_loss = np.inf
    num_of_batches = m // batch_size
    history = []
    if grad_func is None:
        grad_func = softmax_loss_and_gradient

    '''ADAM ADDITIONS'''
    m2 = np.zeros_like(new_w)
    v = np.zeros_like(new_w)
    t = 0
    '''ADAM ADDITIONS END'''

    for k in range(epochs):
        indices = np.random.permutation(m)
        X = X[:, indices]
        C = C[:, indices]

        epoch_loss = 0.0
        for i in range(num_of_batches):
            start = i * batch_size
            batch_X = X[:, start : start + batch_size]
            batch_C = C[:, start : start + batch_size]
            loss, g = grad_func(new_w, batch_X, batch_C)

            '''ADAM ADDITIONS'''
            t += 1
            m2 = beta1 * m2 + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * g**2
            m_hat = m2 / (1 - beta1**t)
            v_hat = v / (1 - beta2**t)
            new_w -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)
            '''ADAM ADDITIONS END'''
            
            epoch_loss += loss
        epoch_loss /= num_of_batches
        history.append(epoch_loss)

        if abs(previous_loss - epoch_loss) < stopping_threshold:
            return new_w, history
        previous_loss = epoch_loss

    return new_w, history