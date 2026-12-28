import numpy as np


EPSILON = 1e-5


class LayerNorm:
    def __init__(self,
                 D_MODEL: int,
                 beta: np.ndarray | None = None,
                 gamma: np.ndarray | None = None):
        self.beta = beta if beta is not None else np.zeros((1, D_MODEL))
        self.gamma = gamma if gamma is not None else np.ones((1, D_MODEL))
        self.normalised_inputs = np.zeros(D_MODEL)

    def __call__(self, array: np.ndarray):
        self.inputs = array
        self.mean = np.sum(array, axis=-1, keepdims=True) / array.shape[-1]
        self.diff = array - self.mean
        self.sum_diff = np.sum(np.square(self.diff), axis=-1, keepdims=True)
        self.variance = self.sum_diff / array.shape[-1]
        self.std = np.sqrt(self.variance + EPSILON)
        self.normalised_inputs = self.diff / self.std
        return self.normalised_inputs * self.gamma + self.beta

    def backwards(self, output_gradient, learning_rate):
        gradient_beta = np.sum(output_gradient, axis=0)  # Rule 3
        # Rule 11 is needed because Numpy auto broadcasts beta in forward
        gradient_normalised = output_gradient * self.gamma  # Rule 4.a
        gradient_gamma = np.sum(
            self.normalised_inputs * output_gradient,
            axis=0
        )  # Rule 4.b and 11
        # Numpy auto broadcasts gamma in forward so rule 11 is needed

        gradient_diff = gradient_normalised / self.std  # Rule 5.a

        gradient_std = gradient_normalised * (
            -self.diff / self.std**2
        )  # Rule 5.b

        gradient_variance_epsilon = np.sum(
            gradient_std * (0.5 / self.std),
            axis=-1,
            keepdims=True
          )  # Rule 10
        gradient_variance = gradient_variance_epsilon  # Rule 3
        # (EPSILON also gets the gradient but can't be changed)

        # Rule 5.a
        gradient_sum_diff = gradient_variance / self.inputs.shape[-1]

        gradient_diff_squared = gradient_sum_diff  # Rule 3 or 6
        gradient_diff += 2 * gradient_diff_squared * self.diff  # Rule 9

        gradient_neg_mean = np.sum(
            gradient_diff,
            axis=-1,
            keepdims=True
        )  # Rule 3 and 11
        gradient_inputs = gradient_diff  # Rule 3

        gradient_mean = gradient_neg_mean * -1  # Rule 4.a

        gradient_inputs += gradient_mean / self.inputs.shape[-1]

        self.gamma -= learning_rate * gradient_gamma
        self.beta -= learning_rate * gradient_beta

        return gradient_inputs
