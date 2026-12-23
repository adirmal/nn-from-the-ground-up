import numpy as np


class ParameterLayout:

    def __init__(self, specs):

        self.layout = {}

        start = 0

        for name, shape in specs:
            if name in self.layout:
                raise ValueError(f"Duplicate parameter name: {name}")
            # Calculate the number of elements
            num_elements = np.prod(shape)

            # Calculate the end index
            end = start + num_elements

            # Save the start, end and shape in the dictionary
            self.layout[name] = (start, end, shape)
            # Update start
            start = end

        # Save the total number of parameters
        self.num_params = start
        
    def pack(self, params):

        theta = np.zeros(self.num_params)

        for name, (start, end, shape) in self.layout.items():

            # Retrieve the parameter
            param = params[name]
            if param.shape != shape:
                raise ValueError(
                    f"Invalid shape for {name}: "
                    f"expected {shape}, got {param.shape}"
    )
            # Flatten the parameter
            param_flat = param.ravel()

            # Insert it into the correct slice of theta
            theta[start:end] = param_flat

        return theta
    
    def unpack(self, theta):
        if theta.shape != (self.num_params,):
            raise ValueError(
                f"Expected theta shape {(self.num_params,)}, "
                f"got {theta.shape}"
            )

        params = {}

        for name, (start, end, shape) in self.layout.items():

            # Extract the relevant slice
            param_flat = theta[start:end]

            # Restore its original shape
            param = param_flat.reshape(shape)

            # Insert it into the dictionary
            params[name] = param

        return params