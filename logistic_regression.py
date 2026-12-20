import numpy as np

class LogisticRegression:
    def __init__(self, lr=0.001, iters=1000):
        self.lr = lr
        self.iters = iters
        self.weights = None
        self.bias = None


    def fit(self, X, y):
        samples, features = X.shape
        self.weights = np.zeros(features)
        self.bias = 0

        for i in range(self.iters):
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self.sigmoid(linear_model)
            
            dw = (1 / samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / samples) * np.sum(y_predicted - y)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def predict(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        predicted = self.sigmoid(linear_model)
        predicted_cls = [1 if i> 0.5 else 0 for i in predicted]
        return predicted_cls