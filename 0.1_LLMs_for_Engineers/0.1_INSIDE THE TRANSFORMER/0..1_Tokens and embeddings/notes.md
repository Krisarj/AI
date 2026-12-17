# Tokens and Embeddings

How raw text is chopped into tokens with byte-pair encoding, and how each token becomes a vector the network can compute with.

A language model never sees text. It sees a sequence of integers.

- **Tokenization**: text → integers
- **Embedding**: integers → vectors

```
text: The cat sat
   ↓  tokenizer
[464, 3797, 3332]
   ↓  embedding lookup
3 vectors of size d
   ↓
Transformer blocks
   ↓  unembedding + softmax
P(next token)
```
