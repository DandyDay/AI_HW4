import numpy as np

class Layer:
    def forward(self, input):
        """
        Forward pass
        Args:
            input: input data
        Returns:
            output: output data
        """
        raise NotImplementedError
    
    def backward(self, grad_output):
        """
        Backward pass
        Args:
            grad_output: gradient of loss w.r.t. output of this layer
        Returns:
            grad_input: gradient of loss w.r.t. input of this layer
        """
        raise NotImplementedError


class Linear(Layer):
    # TODO
    def __init__(self, in_features, out_features):
        """
        Args:
            in_features: number of input features
            out_features: number of output features
        """
        # TODO
        std = np.sqrt(2.0 / in_features)
        self.W = np.random.randn(out_features, in_features) * std
        self.b = np.zeros(out_features)

        self.grad_W = np.zeros_like(self.W)
        self.grad_b = np.zeros_like(self.b)
        
        self.input = None

        return
    
    def forward(self, input):
        """
        Forward pass: y = xW^T + b
        Args:
            input: (batch_size, in_features)
        Returns:
            output: (batch_size, out_features)
        """
        # TODO
        self.input = input
        return input.dot(self.W.T) + self.b
    
    def backward(self, grad_output):
        """
        Backward pass
        Args:
            grad_output: (batch_size, out_features)
        Returns:
            grad_input: (batch_size, in_features)
        """
        # TODO
        # dL/dW
        self.grad_W = grad_output.T.dot(self.input)
        # dL/db
        self.grad_b = np.sum(grad_output, axis=0)
        # dL/dinput
        grad_input = grad_output.dot(self.W)

        return grad_input

class ReLU(Layer):
    def __init__(self):
        # TODO
        self.mask = None
        return
    
    def forward(self, input):
        """
        Forward pass:
        Args:
            input: any shape
        Returns:
            output: same shape as input
        """
        # TODO
        self.mask = (input > 0)
        return input * self.mask
    
    def backward(self, grad_output):
        """
        Backward pass
        Args:
            grad_output: same shape as input
        Returns:
            grad_input: same shape as input
        """
        # TODO
        # dL/dinput
        return grad_output * self.mask
    
def softmax(x):
    # TODO
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

class SimpleNetwork:
    """
    Simple 3-layer neural network
    Architecture: Linear -> ReLU -> Linear -> ReLU -> Linear
    """
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size):
        # TODO
        self.fc1 = Linear(input_size, hidden_size1)
        self.relu1 = ReLU()

        self.fc2 = Linear(hidden_size1, hidden_size2)
        self.relu2 = ReLU()

        self.fc3 = Linear(hidden_size2, output_size)
        
    def forward(self, x):
        # TODO
        out = self.fc1.forward(x)
        out = self.relu1.forward(out)
        out = self.fc2.forward(out)
        out = self.relu2.forward(out)
        out = self.fc3.forward(out)
        return out
    
    def backward(self, grad_output):
        # TODO
        grad = self.fc3.backward(grad_output)
        grad = self.relu2.backward(grad)
        grad = self.fc2.backward(grad)
        grad = self.relu1.backward(grad)
        grad = self.fc1.backward(grad)
        return grad
    
    
def train_with_gd(network, X_train, y_train, learning_rate, num_epochs):
    # TODO
    losses = []
    N = X_train.shape[0]

    for epoch in range(num_epochs):
        logits = network.forward(X_train)
        probs = softmax(logits)

        eps = 1e-15
        correct_logprobs = -np.log(probs[range(N), y_train] + eps)
        loss = correct_logprobs.mean()
        losses.append(loss)

        grad_logits = probs.copy()
        grad_logits[range(N), y_train] -= 1
        grad_logits /= N

        network.backward(grad_logits)
        
        # Update weights
        for layer in [network.fc1, network.fc2, network.fc3]:
            layer.W -= learning_rate * layer.grad_W
            layer.b -= learning_rate * layer.grad_b

    return losses


if __name__ == "__main__":
    np.random.seed(42)
    
    train_all = np.loadtxt('data/smallTrain.csv', dtype=int, delimiter=',')
    X_train = train_all[:, 1:]  
    y_train = train_all[:, 0]   

    valid_all = np.loadtxt('data/smallValidation.csv', dtype=int, delimiter=',')
    X_val = valid_all[:, 1:]   
    y_val = valid_all[:, 0]   

    input_size = 128    
    hidden_size1 = 128  
    hidden_size2 = 64   
    output_size = 10   

    network = SimpleNetwork(input_size, hidden_size1, hidden_size2, output_size)
    
    # Training parameters
    learning_rate = 0.1
    num_epochs = 100
    losses = train_with_gd(network, X_train, y_train, learning_rate, num_epochs)

    print(f"\nFinal Results:")

    # Training set evaluation
    logits_train = network.forward(X_train)
    probs_train = softmax(logits_train)
    predictions_train = np.argmax(probs_train, axis=1)
    accuracy_train = np.mean(predictions_train == y_train)

    print(f"  Training Loss: {losses[-1]:.4f}")
    print(f"  Training Accuracy: {accuracy_train:.2%}")

    # Validation set evaluation
    logits_val = network.forward(X_val)
    probs_val = softmax(logits_val)
    predictions_val = np.argmax(probs_val, axis=1)
    accuracy_val = np.mean(predictions_val == y_val)

    print(f"\n  Validation Accuracy: {accuracy_val:.2%}")