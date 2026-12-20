import numpy as np


class LinearRegression:
    def __init__(self, lr=0.001, iters=1000):
        self.lr = lr
        self.iters = iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        #init
        samples, features = X.shape
        self.weights = np.zeros(features)
        self.bias = 0
        
        for i in range(self.iters):
            y_predicted = np.dot(X, self.weights) + self.bias

            dw = (1 / samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / samples) * np.sum(y_predicted - y) #this is actually np.dot(1 vector, residual)
            #residual is shift + tilt, so if centered X.T * shift = 0 and 1.v * tilt = 0
            self.weights -= self.lr * dw
            self.bias -= self.lr * db


    def predict(self, X):
        y_predicted = np.dot(X, self.weights) + self.bias
        return y_predicted