# Tokens and Embeddings

> How raw text is chopped into tokens with **byte-pair encoding (BPE)**, and how each token becomes a **vector** the network can compute with.

## Key idea

A language model **never sees text**. It sees a sequence of **integers**.

Two steps happen before the model can do anything:

1. **Tokenization**: text → integers (token IDs)
2. **Embedding**: integers → vectors

## The full pipeline

```
text:  "The cat sat"
          │
          ▼   tokenizer
[464, 3797, 3332]              ← token IDs (integers)
          │
          ▼   embedding lookup
3 vectors of size d            ← one vector per token
          │
          ▼
Transformer blocks             ← where the "thinking" happens
          │
          ▼   unembedding + softmax
P(next token)                  ← probability for every token in the vocabulary
```

## 1. Tokenizer (text → integers)

- Splits text into pieces called **tokens**, and maps each one to an ID from a fixed **vocabulary**.
- Tokens are usually **subwords**: not whole words, and not single characters.
  - Example (GPT-2): `"The cat sat"` → `["The", " cat", " sat"]` → `[464, 3797, 3332]`
  - Note: the **space is part of the token** (`" cat"`, not `"cat"`).

### Byte-Pair Encoding (BPE)

1. Start with individual bytes/characters as the vocabulary.
2. Count every adjacent pair in the training text.
3. Merge the **most frequent pair** into a new token.
4. Repeat until the vocabulary reaches the target size (e.g. ~50k for GPT-2).

Result: common words become one token, and rare words get split into pieces (e.g. `"tokenization"` → `"token" + "ization"`).

## 2. Embedding lookup (integers → vectors)

- The embedding is a big table (matrix) of shape **`[vocab_size, d]`**.
- Each token ID selects **one row**, and that row is the token's vector.
- `d` = model dimension (e.g. 768 in GPT-2 small).
- These vectors are **learned during training**, so similar tokens end up close together.

`"The cat sat"` → 3 token IDs → **3 vectors of size d**

## 3. Transformer blocks

- Take the sequence of vectors and let them exchange information (attention), layer after layer.
- Output: still one vector of size `d` per token, but now it carries context.

## 4. Unembedding + softmax (vectors → probabilities)

- **Unembedding**: multiply the final vector by a `[d, vocab_size]` matrix, which gives one score (**logit**) per vocabulary token.
- **Softmax**: turns the logits into probabilities that sum to 1, giving **P(next token)**.

## Code examples

```python
# pip install tiktoken
import tiktoken

enc = tiktoken.get_encoding("gpt2")
ids = enc.encode("The cat sat")
print(ids)                               # [464, 3797, 3332]
print([enc.decode([i]) for i in ids])    # ['The', ' cat', ' sat']
```

```python
# Embedding lookup is just indexing into a matrix
import torch

vocab_size, d = 50257, 768
embedding = torch.nn.Embedding(vocab_size, d)

ids = torch.tensor([464, 3797, 3332])
vectors = embedding(ids)
print(vectors.shape)                     # torch.Size([3, 768])
```

## Questions / to explore

- Why subwords instead of whole words or characters?
- How do embeddings capture meaning (e.g. king − man + woman ≈ queen)?
- Where does **position** information come in? (positional embeddings)
