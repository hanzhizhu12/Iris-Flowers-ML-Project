import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
cmap = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])

iris = datasets.load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state = 1234)




#print(X_train.shape)
#print(X_test[0])

#print(y_train.shape)
#print(y_test)

x_axis = 2
y_axis = 3


def accuracy(y_true, y_pred):
    accuracy = np.sum(y_true == y_pred) / len(y_true)
    return accuracy


from svm import SVM

features = [x_axis, y_axis]
X_train_2d = X_train[:, features]
X_test_2d = X_test[:, features]

clf = SVM(lr=0.01, lambda_p=0.01, iters=1000)
clf.fit(X_train_2d, y_train)
predictions = clf.predict(X_test_2d)

# SVM labels are -1 (setosa) / +1 (rest)
y_test_binary = np.where(y_test <= 0, -1, 1)
acc = accuracy(y_test_binary, predictions)
print("SVM accuracy:", acc)

# Boundary:  w0*x + w1*y - b = 0   ->  y = (b - w0*x) / w1
# Margins:   w0*x + w1*y - b = ±1  ->  y = (b ± 1 - w0*x) / w1
w0, w1 = clf.weights
b = clf.bias
x_vals = np.linspace(X[:, x_axis].min() - 0.5, X[:, x_axis].max() + 0.5, 100)
boundary = (b - w0 * x_vals) / w1
margin_pos = (b + 1 - w0 * x_vals) / w1
margin_neg = (b - 1 - w0 * x_vals) / w1

plt.figure(figsize=(8, 6))
plt.scatter(X_train[:, x_axis], X_train[:, y_axis], c=y_train, cmap=cmap,
            edgecolor='k', s=30, marker='o', label='train')
plt.scatter(X_test[:, x_axis], X_test[:, y_axis], c=y_test, cmap=cmap,
            edgecolor='k', s=60, marker='^', label='test')
plt.plot(x_vals, boundary, 'k-', linewidth=2, label='decision boundary')
plt.plot(x_vals, margin_pos, 'k--', linewidth=1, label='margin (+1 / -1)')
plt.plot(x_vals, margin_neg, 'k--', linewidth=1)
plt.ylim(X[:, y_axis].min() - 0.5, X[:, y_axis].max() + 0.5)
plt.xlabel(iris.feature_names[x_axis])
plt.ylabel(iris.feature_names[y_axis])
plt.title(f"SVM (setosa vs. rest), test accuracy = {acc:.2f}")
plt.legend()
plt.show()


'''
from bayes import NaiveBayes
nb = NaiveBayes()
nb.fit(X_train[:, [x_axis]], y_train)
predictions = nb.predict(X_test[:, [x_axis]])

print (accuracy(y_test, predictions))


from logistic_regression import LogisticRegression


regressor = LogisticRegression(lr=0.001, iters=10000)
regressor.fit(X_train[:, [x_axis]], y_train)
predictions = regressor.predict(X_test[:, [x_axis]])

print(accuracy(y_test, predictions))

plt.figure()
plt.scatter(X[:, x_axis], X[:, y_axis], c=y, cmap=cmap, edgecolor='k', s=20)
plt.xlabel(iris.feature_names[x_axis])
plt.ylabel(iris.feature_names[y_axis])
plt.show()

from linear_regression import LinearRegression

regressor = LinearRegression(lr=0.01)
regressor.fit(X_train[:, [x_axis]], y_train)
predicted = regressor.predict(X_test[:, [x_axis]])

def mse(y_true, predicted):
    error = np.mean((y_true - predicted) ** 2)
    return error
mse_value = mse(y_test, predicted)
print(mse_value)


order = np.argsort(X_train[:,[x_axis]][:, 0])
fit_line = regressor.predict(X_train[:, [x_axis]])

fig = plt.figure(figsize=(8,6))
m1 = plt.scatter(X_train[:, [x_axis]], y_train, s=10)
m2 = plt.scatter(X_test[:, [x_axis]], y_test, s=10)
plt.plot(X_train[:, [x_axis]][order], fit_line[order], color='black', linewidth=2)
plt.show()

KNN
from knn import KNN
clf = KNN(k=3)
clf.fit(X_train, y_train)
predictions = clf.predict(X_test)

neighbors = clf.neighbors(X_test)

acc = np.sum(predictions == y_test) / len(y_test)
#print(acc)
#print(predictions)

for neighbor in neighbors:
    print(neighbor)
'''
