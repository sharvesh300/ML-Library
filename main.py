from metrices.classification import accuracy
import numpy as np

from naive_bayes import NaiveBayes

if __name__ == "__main__":
    # Training data
    # Two classes:
    # class 0 -> smaller values
    # class 1 -> larger values
    X_train = np.array([
        [150, 50],
        [160, 55],
        [155, 53],
        [170, 65],
        [175, 70],
        [180, 75]
    ], dtype=float)

    y_train = np.array([0, 0, 0, 1, 1, 1])

    # Test data
    X_test = np.array([
        [158, 54],
        [178, 72],
        [165, 60]
    ], dtype=float)

    y_test = np.array([0, 1, 0])

    model = NaiveBayes()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("Predictions:", y_pred)
    print("Accuracy:", accuracy(y_test, y_pred))