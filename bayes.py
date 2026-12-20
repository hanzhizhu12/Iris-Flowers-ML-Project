import numpy as np

class NaiveBayes:
    def fit(self, X, y):
        samples, features = X.shape
        self.classes = np.unique(y)
        classes = len(self.classes)

        self.mean = np.zeros((classes, features), dtype=np.float64)
        self.var = np.zeros((classes, features), dtype=np.float64)
        self.priors = np.zeros(classes, dtype=np.float64)

        for idx, c in enumerate(self.classes):
            X_c = X[c == y]
            self.mean[idx,:] = X_c.mean(axis=0)
            self.var[idx,:] = X_c.var(axis=0)
            self.priors[idx] = X_c.shape[0] / float(samples) #prior


    def predict(self, X):
        pred = [self._predict(x) for x in X]
        return pred

    def _predict(self, x):
        posteriors = []
        for idx, c in enumerate(self.classes):
            prior = np.log(self.priors[idx])
            class_conditional = np.sum(np.log(self._pdf(idx, x)))
            posterior = prior + class_conditional
            posteriors.append(posterior)
        return self.classes[np.argmax(posteriors)]
    
    def _pdf(self, class_idx, x):
        mean = self.mean[class_idx]
        var = self.var[class_idx]
        numerator = np.exp(- (x - mean) ** 2 / (2 * var))
        denominator = np.sqrt(2 * np.pi * var)
        return numerator / denominator

            