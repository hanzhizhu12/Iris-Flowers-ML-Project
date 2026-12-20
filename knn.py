import numpy as np
from collections import Counter

def compute_distance(x1, x2):
    distance = np.sqrt(np.sum((x1 - x2)**2))
    return distance

class NeighborResult:
    def __init__(self, point, indices, distances, labels):
        self.point = point
        self.indices = indices
        self.distances = distances
        self.labels = labels
        self.predictions = Counter(labels).most_common(1)[0][0]
    
    def __repr__(self):
        return (f"NeighborResult(indices={self.indices}, " 
                f"labels={self.labels}, prediction={self.predictions})")


class KNN:
    def __init__(self, k = 3):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        predicted_labels = [self._predict(x) for x in X]
        return np.array(predicted_labels)
    
    def _predict(self, x):
        #distance
        distances = [compute_distance(x, x_train) for x_train in self.X_train]
        #knn
        k_indices = np.argsort(distances)[0:self.k] #this is an array of indices of the distances. so the k largest distances returns the indices of those

        k_nearest_labels = [self.y_train[i] for i in k_indices]

        #maj vote
        most_common = Counter(k_nearest_labels).most_common(1)
        return most_common[0][0]
    
    def neighbors(self, X):
        result = []
        for x in X:
            distances = np.array([compute_distance(x, x_train) for x_train in self.X_train])
            k_idx = np.argsort(distances)[0:self.k]
            result.append(NeighborResult(
                point=x,
                indices = k_idx,
                distances = distances[k_idx],
                labels = self.y_train[k_idx]
            ))
        return result








    
