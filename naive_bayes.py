import numpy as np

from base_model import BaseModel

class NaiveBayes(BaseModel):
    def __init__(self):
        self.classes = None
        self.priors = None
        self.mean = None
        self.var = None

    def fit(self, X, y):
        n_samples,__ = X.shape
        self.classes = np.unique(y)
        self.mean = {}
        self.var = {}
        self.priors = {}

        for c in self.classes:
            X_c:np = X[y == c]
            self.priors[c] = X_c.shape[0] / n_samples
            self.mean[c] = np.mean(X_c,axis=0)
            self.var[c] = np.var(X_c,axis=0)
        pass

    def _likehood(self,x,mean,var):
        eps = 1e-9
        numerator = np.exp(-((x - mean) ** 2) / (2 * var + eps))
        denominator = np.sqrt(2 * np.pi * var + eps)
        return numerator / denominator
    

    def predict(self, X):
        # Implement the prediction logic for Naive Bayes
        return np.array([self._predict_single(x) for x in X])

    def _predict_single(self,x):
        posteriors = []
        for c in self.classes:
            likehoods = self._likehood(x,self.mean[c],self.var[c])
            log_likelihood = np.sum(np.log(likehoods + 1e-9))
            log_prior = np.log(self.priors[c])
            posterior = log_prior + log_likelihood
            posteriors.append(posterior)

        return self.classes[np.argmax(posteriors)]
