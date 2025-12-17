from abc import ABC, abstractmethod


class BaseModel(ABC):

    def __init__(self):
        self.is_fitted = False

    @abstractmethod
    def fit(self, x,y):
        """Train the model with the provided data."""
        pass

    @abstractmethod
    def predict(self, x):
        """Make predictions based on the input data."""
        pass

    def evaluate(self, x,y_true,metric):
        
        """Evaluate the model's performance on the test data."""
        if not self.is_fitted:
            raise Exception("Model must be trained before evaluation.")
        y_predicted = self.predict(x)
        
        # Placeholder for evaluation logic, e.g., calculating accuracy or loss
        return metric(y_true,y_predicted)