
from liner_regression import LinearRegression
from metrices.classification import accuracy
from metrices.regression import r_square

import numpy as np
if __name__ == "__main__":
    # Features (X)
    X_train = np.array([
        [1, 2],
        [2, 1],
        [3, 0],
        [4, -1],
        [5, -2]
    ], dtype=float)

    # Labels (y)
    y_train = np.array([
        [2*1 - 3*2 + 5],
        [2*2 - 3*1 + 5],
        [2*3 - 3*0 + 5],
        [2*4 - 3*(-1) + 5],
        [2*5 - 3*(-2) + 5]
    ], dtype=float)



    X_test = np.array([
        [6, -3],
        [0, 4],
        [-1, 2]
    ], dtype=float)

    y_test = np.array([
        [2*6 - 3*(-3) + 5],
        [2*0 - 3*4 + 5],
        [2*(-1) - 3*2 + 5]
    ], dtype=float)


    model = LinearRegression()
    model.fit(X_train,y_train)
    print(model.predict(X_test))
    print(model.evaluate(X_test,y_test,r_square))
