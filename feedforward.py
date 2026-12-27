import numpy as np


class FeedForward:
    def __init__(self, D_MODEL: int,
                 w1: np.ndarray | None = None,
                 w2: np.ndarray | None = None,
                 b1: np.ndarray | None = None,
                 b2: np.ndarray | None = None):
        self.D_MODEL = D_MODEL
        if w1 is not None:
            self.w1 = w1
        else:
            self.w1 = np.random.randn(D_MODEL, D_MODEL*4) * 0.02
        if w2 is not None:
            self.w2 = w2
        else:
            self.w2 = np.random.randn(D_MODEL*4, D_MODEL) * 0.02
        self.b1 = b1 if b1 is not None else np.zeros(D_MODEL*4)
        self.b2 = b2 if b2 is not None else np.zeros(D_MODEL)

    def __call__(self, array):
        self.inputs = array
        x = np.matmul(array, self.w1) + self.b1  # Numpy auto broadcasts b1
        self.inputs_2 = x
        x = np.maximum(x, 0)
        self.inputs_3 = x
        x = x @ self.w2 + self.b2  # Numpy auto broadcasts b2
        return x

    def backwards(self, output_gradient, learning_rate):
        gradient_inputs_3 = output_gradient @ self.w2.T  # Rule 1.a
        gradient_w2 = self.inputs_3.T @ output_gradient  # Rule 1.b
        gradient_b2 = np.sum(output_gradient, axis=0)  # Rule 3
        self.w2 -= learning_rate * gradient_w2
        self.b2 -= learning_rate * gradient_b2

        gradient_inputs_2 = gradient_inputs_3 * (self.inputs_2 > 0)  # Rule 2

        gradient_inputs = gradient_inputs_2 @ self.w1.T  # Rule 1.a
        gradient_w1 = self.inputs.T @ gradient_inputs_2  # Rule 1.b
        gradient_b1 = np.sum(gradient_inputs_2, axis=0)  # Rule 3
        # For gradients of b1 and b2, Rule 3 is changed so it copes with shape
        # Needed because Rule 11 applies because Numpy auto broadcasted b1 & b2
        self.w1 -= learning_rate * gradient_w1
        self.b1 -= learning_rate * gradient_b1

        return gradient_inputs
