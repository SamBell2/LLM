import numpy as np


class OutputLayer:
    def __init__(self, D_MODEL: int, VOCABULARY_SIZE: int,
                 matrix: np.ndarray | None = None):
        self.D_MODEL = D_MODEL
        self.VOCABULARY_SIZE = VOCABULARY_SIZE
        if matrix is None:
            self.matrix = np.random.randn(D_MODEL, VOCABULARY_SIZE) * 0.02
        else:
            self.matrix = matrix
        self.inputs = np.zeros(D_MODEL)

    def __call__(self, x):
        self.inputs = x
        output = x @ self.matrix
        return output

    def backwards(self, gradient_output, learning_rate):
        # Uses Rule 1
        gradient_inputs = gradient_output @ self.matrix.T  # Rule 1.a
        gradient_matrix = self.inputs.T @ gradient_output  # Rule 1.b

        self.matrix -= learning_rate * gradient_matrix

        return gradient_inputs
