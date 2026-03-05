import numpy as np


class Perceptron:
    def __init__(self, eta=0.01, nepoch=10, random_state=1):
        """Initialize perceptron hyperparameters."""
        self.eta = eta
        self.nepoch = nepoch
        self.random_state = random_state

    def fit(self, X, y):
        """Fit training data X with labels y."""
        rgen = np.random.RandomState(self.random_state)
        self.w = rgen.normal(loc=0.0, scale=0.01, size=1 + X.shape[1])
        self.errors = []

        for _ in range(self.nepoch):
            errors = 0
            for xi, target in zip(X, y):
                update = self.eta * (target - self.predict(xi))
                self.w[1:] += update * xi
                self.w[0] += update
                errors += int(update != 0.0)
            self.errors.append(errors)
        return self

    def net_input(self, x):
        """Compute linear net input."""
        return np.dot(x, self.w[1:]) + self.w[0]

    def predict(self, X):
        """Return class labels after unit step."""
        return np.where(self.net_input(X) >= 0.0, 1, -1)
