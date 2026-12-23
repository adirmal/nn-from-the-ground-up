import numpy as np
import src.nn.parameters as parameters

class NeuralNetwork:

    def __init__(self, layers, head):
        self.layers = layers
        self.head = head

        specs = []

        # Collect hidden layers' parameter specifications
        for i, layer in enumerate(self.layers):

            layer_specs = layer.parameter_specs()

            enumerate_specs = [
                (f"layer_{i}.{name}", shape)
                for name, shape in layer_specs
            ]

            specs.extend(enumerate_specs)

        # Collect the softmax head's parameter specifications
        head_specs = [
            (f"head.{name}", shape)
            for name, shape in self.head.parameter_specs()
        ]

        specs.extend(head_specs)
        self.layout = parameters.ParameterLayout(specs)
        
        
        
    def init_params(self, rng, scale=0.1):

        params = {}

        # Initialize all hidden layers
        for i, layer in enumerate(self.layers):

            # Initialize the current layer's parameters
            layer_params = layer.init_params(rng, scale)

            # Add each parameter to the global dictionary
            for name, value in layer_params.items():

                # T Create the parameter name with its layer prefix
                full_name = f"layer_{i}.{name}"

                params[full_name] = value

        # Initialize the softmax head
        head_params = self.head.init_params(rng, scale)

        for name, value in head_params.items():

            #  Add the head prefix to the parameter name
            full_name = f"head.{name}"

            params[full_name] = value

            #Pack all parameters into a single vector
        theta = self.layout.pack(params)

        return theta
    
    def _get_params(self, params, prefix, component):

        local_params = {}

        for name, shape in component.parameter_specs():

            #  Construct the global parameter name
            full_name = f"{prefix}.{name}"

            #  Extract the parameter from the global dictionary
            local_params[name] = params[full_name]

        return local_params
    
    
    def forward(self, X, theta):

        # Unpack the network parameters
        params = self.layout.unpack(theta)

        # The input of the first layer
        H = X

        # Store information for the backward pass
        caches = []

        for i, layer in enumerate(self.layers):

            # Extract the current layer's parameters
            layer_params = self._get_params(params, f"layer_{i}", layer)

            # Perform the layer's forward pass
            H, cache = layer.forward(H, layer_params)

            # Save the cache for backpropagation
            caches.append(cache)

        return H, caches
    
    def loss_and_grad(self, X, Y, theta):

        # Unpack all network parameters
        params = self.layout.unpack(theta)

        # Global dictionary for all parameter gradients
        grads = {}

        # Perform the forward pass
        H, caches = self.forward(X, theta)

        # Extract the softmax head parameters
        head_params = self._get_params(params, "head", self.head)

        # Calculate loss and softmax gradients
        loss, U, head_grads = self.head.loss_and_backward(
            H, Y, head_params
        )

        # Store the softmax head gradients
        for name, value in head_grads.items():
            full_name = f"head.{name}"
            grads[full_name] = value

        # Iterate over hidden layers in reverse order
        for i in range(len(self.layers) - 1, -1, -1):

            layer = self.layers[i]

            cache = caches[i]

            layer_params = self._get_params(
                params, f"layer_{i}", layer
            )

            # Perform the backward pass
            U, layer_grads = layer.backward(
                U, cache, layer_params
            )

            # Store the current layer's parameter gradients
            for name, value in layer_grads.items():
                full_name = f"layer_{i}.{name}"
                grads[full_name] = value

        # Pack all gradients after completing backpropagation
        grad_theta = self.layout.pack(grads)

        return loss, grad_theta
    
    
    def predict_proba(self, X, theta):

        # Unpack all network parameters
        params = self.layout.unpack(theta)

        # Perform forward pass through hidden layers
        H, _ = self.forward(X, theta)

        #  Extract the softmax head parameters
        head_params = self._get_params(params, "head", self.head)

        #  Calculate class probabilities
        P = self.head.probabilities(H, head_params)

        return P
    
    
    def predict(self, X, theta):

        # Calculate class probabilities
        P = self.predict_proba(X, theta)

        #  Find the most probable class for each sample
        predictions = np.argmax(P, axis=0)

        return predictions
