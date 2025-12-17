import numpy as np
from base_model import BaseModel

class LinearRegression(BaseModel):
    def __init__(self):
        super().__init__()
        self.weights = None

    def __add_bias(self,x):
        return np.hstack((x,np.ones((x.shape[0],1))))

    def fit(self,x,y): 
        A = self.__add_bias(x)
        y = y.reshape(-1,1)
        self.weights = np.linalg.pinv(A) @ y
        self.is_fitted = True

    def predict(self, x):
        if not self.is_fitted:
            raise Exception("Train the model!")
        x = self.__add_bias(x)
        return x @ self.weights
    
        