import numpy as np

import softmax


class Attention:
    def __init__(self, D_MODEL: int, D_HEAD: int,
                 wq: np.ndarray | None = None,
                 wk: np.ndarray | None = None,
                 wv: np.ndarray | None = None):
        if wq is not None:
            self._wq = wq
        else:
            self._wq = np.random.randn(D_MODEL, D_HEAD) * 0.02
        if wk is not None:
            self._wk = wk
        else:
            self._wk = np.random.randn(D_MODEL, D_HEAD) * 0.02
        if wv is not None:
            self._wv = wv
        else:
            self._wv = np.random.randn(D_MODEL, D_HEAD) * 0.02
        self.D_MODEL = D_MODEL

    def __call__(self, embeddings: np.ndarray) -> np.ndarray:
        self.inputs = embeddings
        self.key_embeddings = embeddings @ self._wk
        self.query_embeddings = embeddings @ self._wq
        self.value_embeddings = embeddings @ self._wv

        scores = self.query_embeddings @ self.key_embeddings.T
        scores /= np.sqrt(self.D_MODEL)
        self.scores = scores
        mask = np.triu(
            np.ones(scores.shape[-2:], dtype=bool),
            k=1
        )
        scores = np.where(mask, -np.inf, scores)
        self.masked_scores = scores
        weights = softmax.softmax(scores)
        context = weights @ self.value_embeddings
        self.weights = weights
        return context

    def backwards(self, gradient_output, learning_rate):
        gradient_weights = gradient_output @ self.value_embeddings.T  # Rule 1a
        gradient_value_embeddings = self.weights.T @ gradient_output  # Rule 1b

        gradient_masked_scores = softmax.backwards(
            gradient_weights,
            self.masked_scores
        )

        mask = np.triu(
            np.ones(self.scores.shape[-2:], dtype=bool),
            k=1
        )
        gradient_scores = np.where(mask, 0, gradient_masked_scores)  # Unmask
        print(f"Gmasked = {gradient_masked_scores.shape} Gscores = {gradient_scores.shape}")

        gradient_scores = gradient_scores / np.sqrt(self.D_MODEL)  # Rule 5.a
        # Rule 5.b would apply but i can't train np.sqrt(D_MODEL)

        # Rule 1.a
        gradient_query_embeddings = gradient_scores @ self.key_embeddings
        # Rule 1.b
        gradient_key_embeddings_T = self.query_embeddings.T @ gradient_scores
        gradient_key_embeddings = gradient_key_embeddings_T.T  # Rule 8

        gradient_wv = self.inputs.T @ gradient_value_embeddings
        gradient_wq = self.inputs.T @ gradient_query_embeddings
        gradient_wk = self.inputs.T @ gradient_key_embeddings

        gradient_inputs = (
            gradient_value_embeddings @ gradient_wv.T
            + gradient_query_embeddings @ gradient_wq.T
            + gradient_key_embeddings @ gradient_wk.T
        )
        print("Shape of grad inputs is ", gradient_inputs.shape)
        print("Shape of grad wv... is", gradient_wv.shape)
        print("Shape of grad value... is", gradient_value_embeddings.shape)

        return gradient_inputs
