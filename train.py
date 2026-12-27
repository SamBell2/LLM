import numpy as np

import tokeniser
import gpt
import softmax

import json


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


def sample(tokens, num_samples):
    length = len(tokens)
    samples = []
    for _ in range(num_samples):
        start = np.random.randint(0, length-CONTEXT_LENGTH)
        start = 5
        end = start + CONTEXT_LENGTH
        section = tokens[start:end+1]
        samples.append(section)
    return np.array(samples)


def log_softmax(x):
    # assumes x is a vector
    x_max = np.max(x)
    return x - x_max - np.log(np.sum(np.exp(x - x_max)))


def cross_entropy(y_hat, y_true):
    return -log_softmax(y_hat)[y_true]


def train(learning_rate):
    tokenizer = tokeniser.Tokeniser(CONTEXT_LENGTH, TRAINING_TEXT)
    # print("Tokenising text...")
    # tokens = tokenizer._tokeniseString(TRAINING_TEXT)
    # with open("tokenised.json", 'w') as f:
    #     json.dump(tokens, f)
    with open("tokenised.json") as f:
        tokens = json.load(f)

    samples = sample(tokens, 1)
    print("Tokenised")

    GPT = gpt.GPT(D_MODEL, CONTEXT_LENGTH, NUM_HEADS,
                  D_HEAD, NUM_TRANSFORMERS, tokenizer.num_tokens,
                  savefile="savefile.npz")

    print(samples.shape)
    for example in samples:
        x = GPT(example[:-1])
        # for i in range(CONTEXT_LENGTH):
        #     correct_token = example[i+1]
        #     ce_loss = cross_entropy(x[0][i], correct_token)
        #     # ce_loss = -np.log(probabilities[batch][i][correct_token])
        #     print(ce_loss)
        for i in range(CONTEXT_LENGTH):
            ce_loss = cross_entropy(x[i], example[i+1])
            print(ce_loss)
            # Calculate gradient of output (p - y)
        probabilities = softmax.softmax(x)
        print(probabilities.shape)
        Y = np.zeros_like(probabilities)
        for i, row in enumerate(Y):
            Y[i][example[i+1]] = 1
        gradient = probabilities - Y

        # Backprop entire GPT
        GPT.backwards(gradient, learning_rate)


def main() -> None:
    train(0.001)
    # next_token = ''
    # tokenizer = tokeniser.Tokeniser(CONTEXT_LENGTH, TRAINING_TEXT)
    # text = np.array([input("Enter prompt:\n > ")], dtype=StringDType())
    # GPT = gpt.GPT(D_MODEL, CONTEXT_LENGTH, BATCH_SIZE, NUM_HEADS,
    #               D_HEAD, NUM_TRANSFORMERS, tokenizer.num_tokens,
    #               savefile="savefile.npz")
    # GPT.save("savefile.npz")
    # print(text[0], end=' ')
    # while "[EOS]" not in next_token:
    #     tokens = tokenizer(text)
    #     x = GPT(tokens)
    #     probabilities = softmax.softmax(x)[:, -1, :]
    #     indexes = []
    #     for batch in probabilities:
    #         # indexes.append(np.random.choice(
    #         #     range(tokenizer.num_tokens),
    #         #     p=batch
    #         # ))
    #         indexes.append(np.argmax(batch))
    #         # print(batch[indexes[-1]])
    #     # indexes = probabilities.argmax(axis=-1)
    #     # print(indexes.shape)
    #     next_token = tokenizer.tokenToString(indexes[0])
    #     text[0] = text[0] + ' ' + next_token
    #     print(next_token, end=' ', flush=True)


if __name__ == "__main__":
    main()
