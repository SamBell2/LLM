import numpy as np
from numpy.dtypes import StringDType

import tokeniser
import gpt
import softmax


TRAINING_TEXT_PATH = "training_data_shakespeare copy.txt"
with open(TRAINING_TEXT_PATH) as f:
    TRAINING_TEXT: str = f.read()

# Model dimension
D_MODEL: int = 4
# Number of tokens model looks at to predict next one
CONTEXT_LENGTH: int = 8
# Number of attention heads to use
NUM_HEADS: int = 1
# Size of vector handled by each head
D_HEAD: int = D_MODEL // NUM_HEADS
# Number of transformer blocks to use
NUM_TRANSFORMERS: int = 4
# Layer normalization parameters
BETA: float = 0
GAMMA: float = 1


def main() -> None:
    # train()
    next_token = ''
    tokenizer = tokeniser.Tokeniser(CONTEXT_LENGTH, TRAINING_TEXT)
    text = input("Enter prompt:\n > ")
    GPT = gpt.GPT(D_MODEL, CONTEXT_LENGTH, NUM_HEADS,
                  D_HEAD, NUM_TRANSFORMERS, tokenizer.num_tokens,
                  savefile="savefile.npz")
    GPT.save("savefile.npz")
    print(text[0], end=' ')
    while "[EOS]" not in next_token:
        tokens = tokenizer(text)
        x = GPT(tokens)
        probabilities = softmax.softmax(x)[-1, :]
        next_token = tokenizer.tokenToString(np.argmax(probabilities))
        text += ' ' + next_token
        print(next_token, end='', flush=True)


if __name__ == "__main__":
    main()
