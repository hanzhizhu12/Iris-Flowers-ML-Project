import numpy as np

class SVM:
    def __init__(self, lr=0.01, lambda_p=0.01, iters=1000):
        self.lr = lr
        self.lambda_p= lambda_p
        self.iters = iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        y_ = np.where(y <= 0, -1, 1)
        samples, features = X.shape

        self.weights = np.zeros(features)
        self.bias = 0

        for i in range(self.iters):
            for idx, x_i in enumerate(X):
                condition = y_[idx] * (np.dot(x_i, self.weights) - self.bias) >= 1
                if condition:
                    self.weights -= self.lr * (2 * self.lambda_p * self.weights)
                else:
                    self.weights -= self.lr * ((2 * self.lambda_p * self.weights) - np.dot(x_i, y_[idx]))
                    self.bias -= y_[idx]

    def predict(self, X):
        linear_output = np.dot(X, self.weights) - self.bias
        return np.sign(linear_output)

