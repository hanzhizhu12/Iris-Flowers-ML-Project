import numpy as np

class Perceptron:
    def __init__(self, lr=0.01, iters=10000):
        self.lr = lr
        self.iters = iters
        self.activation_func = self._unit_step_func
        self.weights = None
        self.bias = None

    def _unit_step_func(self, X):
        return np.where(X >= 0, 1, 0)

    def fit(self, X, y):
        samples, features = X.shape

        self.weights = np.zeros(features)
        self.bias = 0
        y_ = np.array([1 if i > 0 else 0 for i in y])

        for i in range(self.iters):
            for idx, x_i in enumerate(X):
                linear_output = np.dot(x_i, self.weights) + self.bias
                y_predicted = self.activation_func(linear_output)

                dw = self.lr * (y_[idx] - y_predicted)
                self.weights += dw * x_i
                self.bias += dw

    def predict(self, X):
        linear_output = np.dot(X, self.weights) + self.bias
        y_predicted = self.activation_func(linear_output)
        return y_predicted

