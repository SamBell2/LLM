import numpy as np

import embeddings
import outputlayer
import transformer


class GPT:
    def __init__(self, D_MODEL: int, CONTEXT_LENGTH: int,
                 NUM_HEADS: int, D_HEAD: int, NUM_TRANSFORMERS: int,
                 VOCABULARY_SIZE: int,
                 savefile: str | None = None):
        if savefile:
            print("loading savefile")
            npzfile = np.load(savefile, allow_pickle=True)
            D_MODEL = npzfile["D_MODEL"]
            CONTEXT_LENGTH = npzfile["CONTEXT_LENGTH"]
            NUM_HEADS = npzfile["NUM_HEADS"]
            D_HEAD = npzfile["D_HEAD"]
            NUM_TRANSFORMERS = npzfile["NUM_TRANSFORMERS"]
            VOCABULARY_SIZE = npzfile["VOCABULARY_SIZE"]
            vocab_embeddings = npzfile["vocab_embeddings"]
            position_embeddings = npzfile["position_embeddings"]
            wqs = npzfile["wqs"]
            # print(wqs)
            wks = npzfile["wks"]
            wvs = npzfile["wvs"]
            w1s = npzfile["w1s"]
            w2s = npzfile["w2s"]
            b1s = npzfile["b1s"]
            b2s = npzfile["b2s"]
            beta1s = npzfile["beta1s"]
            gamma1s = npzfile["gamma1s"]
            beta2s = npzfile["beta2s"]
            gamma2s = npzfile["gamma2s"]
            output_matrix = npzfile["output_matrix"]
        else:
            vocab_embeddings = None
            position_embeddings = None
            wqs = None
            wks = None
            wvs = None
            w1s = None
            w2s = None
            b1s = None
            b2s = None
            beta1s = None
            gamma1s = None
            beta2s = None
            gamma2s = None
            output_matrix = None

        self.embedder = embeddings.Embeddings(VOCABULARY_SIZE, D_MODEL,
                                              CONTEXT_LENGTH, vocab_embeddings,
                                              position_embeddings)
        self.blocks = []
        for i in range(NUM_TRANSFORMERS):
            if wqs is None:
                trans = transformer.Transformer(D_MODEL, D_HEAD)
            else:
                trans = transformer.Transformer(D_MODEL, D_HEAD,
                                                wqs[i], wks[i], wvs[i], w1s[i],
                                                w2s[i], b1s[i], b2s[i],
                                                beta1s[i], gamma1s[i],
                                                beta2s[i], gamma2s[i])
            self.blocks.append(trans)
        self.ol = outputlayer.OutputLayer(D_MODEL,
                                          VOCABULARY_SIZE,
                                          output_matrix)
        self.D_MODEL = D_MODEL
        self.CONTEXT_LENGTH = CONTEXT_LENGTH
        self.NUM_HEADS = NUM_HEADS
        self.D_HEAD = D_HEAD
        self.NUM_TRANSFORMERS = NUM_TRANSFORMERS
        self.VOCABULARY_SIZE = VOCABULARY_SIZE
        self.vocab_embeddings = self.embedder.embeddings
        self.position_embeddings = self.embedder.position_embeddings
        self.wqs = np.array([block.attention._wq for block in self.blocks])
        self.wks = np.array([block.attention._wk for block in self.blocks])
        self.wvs = np.array([block.attention._wv for block in self.blocks])
        self.w1s = np.array([block.ffn.w1 for block in self.blocks])
        self.w2s = np.array([block.ffn.w2 for block in self.blocks])
        self.b1s = np.array([block.ffn.b1 for block in self.blocks])
        self.b2s = np.array([block.ffn.b2 for block in self.blocks])
        self.beta1s = np.array([
            block.layernorm1.beta for block in self.blocks
        ])
        self.gamma1s = np.array([
            block.layernorm1.gamma for block in self.blocks
        ])
        self.beta2s = np.array([
            block.layernorm2.beta for block in self.blocks
        ])
        self.gamma2s = np.array([
            block.layernorm2.gamma for block in self.blocks
        ])
        self.output_matrix = self.ol.matrix

    def __call__(self, intputs: np.ndarray) -> None:
        x = self.embedder(intputs)
        for block in self.blocks:
            x = block(x)
        x = self.ol(x)
        return x

    def backwards(self, gradient_output, learning_rate):
        gradient = self.ol.backwards(gradient_output, learning_rate)
        for block in reversed(self.blocks):
            gradient = block.backwards(gradient, learning_rate)
        self.embedder.backwards(gradient, learning_rate)

    def save(self, filename: str) -> None:
        self.vocab_embeddings = self.embedder.embeddings
        self.position_embeddings = self.embedder.position_embeddings
        self.wqs = np.array([block.attention._wq for block in self.blocks])
        self.wks = np.array([block.attention._wk for block in self.blocks])
        self.wvs = np.array([block.attention._wv for block in self.blocks])
        self.w1s = np.array([block.ffn.w1 for block in self.blocks])
        self.w2s = np.array([block.ffn.w2 for block in self.blocks])
        self.b1s = np.array([block.ffn.b1 for block in self.blocks])
        self.b2s = np.array([block.ffn.b2 for block in self.blocks])
        self.beta1s = np.array([
            block.layernorm1.beta for block in self.blocks
        ])
        self.gamma1s = np.array([
            block.layernorm1.gamma for block in self.blocks
        ])
        self.beta2s = np.array([
            block.layernorm2.beta for block in self.blocks
        ])
        self.gamma2s = np.array([
            block.layernorm2.gamma for block in self.blocks
        ])
        self.output_matrix = self.ol.matrix
        np.savez(filename, D_MODEL=self.D_MODEL,
                 CONTEXT_LENGTH=self.CONTEXT_LENGTH,
                 NUM_HEADS=self.NUM_HEADS,
                 D_HEAD=self.D_HEAD,
                 NUM_TRANSFORMERS=self.NUM_TRANSFORMERS,
                 VOCABULARY_SIZE=self.VOCABULARY_SIZE,
                 vocab_embeddings=self.vocab_embeddings,
                 position_embeddings=self.position_embeddings,
                 wqs=self.wqs,
                 wks=self.wks,
                 wvs=self.wvs,
                 w1s=self.w1s,
                 w2s=self.w2s,
                 b1s=self. b1s,
                 b2s=self.b2s,
                 beta1s=self.beta1s,
                 gamma1s=self.gamma1s,
                 beta2s=self.beta2s,
                 gamma2s=self.gamma2s,
                 output_matrix=self.output_matrix)
