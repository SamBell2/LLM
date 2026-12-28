import numpy as np


class Embeddings:
    def __init__(self,
                 VOCABULARY_SIZE: int,
                 D_MODEL: int,
                 CONTEXT_LENGTH: int,
                 embeddings: np.ndarray | None = None,
                 position_embeddings: np.ndarray | None = None):
        if embeddings is None:
            self.embeddings = np.random.randn(VOCABULARY_SIZE, D_MODEL) * 0.02
            # * 0.02 is because its proven to work better
        else:
            self.embeddings = embeddings

        if position_embeddings is None:
            self.position_embeddings = np.random.randn(
                CONTEXT_LENGTH,
                D_MODEL
            ) * 0.01
        else:
            self.position_embeddings = position_embeddings

    def __call__(self, tokens):
        # print(tokens.shape)
        self.inputs = tokens
        x = self.embeddings[tokens]
        x += self.position_embeddings[:tokens.shape[-1]]
        return x

    def backwards(self, gradient_output, learning_rate):
        embedded = self.embeddings[self.inputs]

        gradient_token_embeddings = gradient_output  # Rule 3
        gradient_positioned_embeddings = gradient_output  # Rule 3

        gradient_embeddings = np.zeros_like(self.embeddings)
        for gradient, token in zip(gradient_token_embeddings, self.inputs):
            gradient_embeddings[token] += gradient

        gradient_positions = np.zeros_like(self.position_embeddings)
        gradient_positions[:self.inputs.shape[-1]] = gradient_positioned_embeddings

        self.embeddings -= learning_rate * gradient_embeddings
        self.position_embeddings -= learning_rate * gradient_positions
