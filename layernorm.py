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
        mean = np.sum(array, axis=-1, keepdims=True) / array.shape[-1]
        self.mean = mean
        diff = array - mean
        self.diff = diff
        sum_diff = np.sum(np.square(diff), axis=-1, keepdims=True)
        self.sum_diff = sum_diff
        variance = sum_diff / array.shape[-1]
        self.variance = variance
        array = diff / (np.sqrt(variance + EPSILON))
        self.normalised_inputs = array
        return array * self.gamma + self.beta

    def backwards(self, output_gradient, learning_rate):
        print(self.inputs.shape, "From L:N")
        # Normalised is multiplied by gamma so gradient is output / normalised
        gradient_gamma = np.sum(
            output_gradient * self.normalised_inputs,
            axis=0
        )
        # Normalised is added to beta so gradient is output gradient
        gradient_beta = np.sum(output_gradient, axis=0)
        # Normalised is multiplied by gamma so gradient is output grad * gamma
        gradient_normalised = output_gradient * self.gamma

        gradient_diff = gradient_normalised / np.sqrt(self.variance + EPSILON)
        gradient_std = np.sum(
            gradient_normalised * -self.diff / (self.variance + EPSILON),
            axis=-1,
            keepdims=True
        )
        gradient_variance = gradient_std / (
            2 * np.sqrt(self.variance + EPSILON)
        )
        gradient_diff_squared = gradient_variance / self.diff.shape[-1]
        gradient_diff += gradient_diff_squared * 2 * self.diff
        gradient_inputs = gradient_diff - np.mean(
            gradient_diff,
            axis=-1,
            keepdims=True
        )

        self.gamma -= learning_rate * gradient_gamma
        self.beta -= learning_rate * gradient_beta

        return gradient_inputs
