import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def backwards(gradient_output, inputs):
    x = inputs - np.max(inputs, axis=-1, keepdims=True)
    exp_x = np.exp(x)
    output = exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    gradient_exp_x = gradient_output / np.sum(
        exp_x,
        axis=-1,
        keepdims=True
    )  # Rule 5.a
    gradient_sum_exp_x = gradient_output * (
        -exp_x / np.sum(exp_x, axis=-1, keepdims=True)**2
    )  # Rule 5.b
    gradient_exp_x += np.ones_like(exp_x) * gradient_sum_exp_x  # Rule 6

    gradient_x = gradient_exp_x * exp_x  # Rule 12

    gradient_inputs = gradient_x  # Rule 3
    # gradient_neg_max_inputs = gradient_x  # Rule 3

    # gradient_max_inputs = -np.sum(gradient_neg_max_inputs)  # Rule 4 & 11
    # maximums = np.argmax(inputs)
    # gradient_inputs[maximums] += gradient_max_inputs

    return gradient_inputs
