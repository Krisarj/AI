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

## Why not just use characters or words?

**Words** give short sequences, but the vocabulary explodes. English alone has hundreds of thousands of word forms, before you count names, typos, code, URLs and every other language. Any word not in the vocabulary becomes an `<unknown>` token, and the model is blind to it.

**Characters** (or bytes) give a tiny vocabulary and nothing is ever unknown, but sequences get long. A 1,000-word essay becomes roughly 5,000 characters. Attention compares every position with every other position, so compute grows roughly with the square of sequence length. Long sequences are expensive.

## Byte-pair encoding

Byte Pair Encoding (BPE) is a tokenization algorithm that learns how to divide text into frequently occurring pieces called tokens.

Instead of treating every word as one token or every character as one token, BPE learns combinations of characters or bytes that occur frequently.

Example: `low`, `lower`, `lowest`

### 1. Initial representation

```
low    → l | o | w
lower  → l | o | w | e | r
lowest → l | o | w | e | s | t
```

### 2. First merge: l + o → lo

BPE discovers that `l` followed by `o` occurs frequently, so it merges them into one token.

| Word   | Before                      | After                   |
|--------|-----------------------------|-------------------------|
| low    | l \| o \| w                 | lo \| w                 |
| lower  | l \| o \| w \| e \| r       | lo \| w \| e \| r       |
| lowest | l \| o \| w \| e \| s \| t  | lo \| w \| e \| s \| t  |

Notice: the same merge is applied wherever that pair occurs.

### 3. Second merge: lo + w → low

| Word   | Before                  | After               |
|--------|-------------------------|---------------------|
| low    | lo \| w                 | low                 |
| lower  | lo \| w \| e \| r       | low \| e \| r       |
| lowest | lo \| w \| e \| s \| t  | low \| e \| s \| t  |

BPE has learned the token `low` and can reuse it in all three words.

### 4. Third merge: e + r → er

- low remains `low`
- lower becomes `low | er`
- lowest remains `low | e | s | t`

### 5. Fourth merge: e + s → es

| Word   | Representation   |
|--------|------------------|
| low    | low              |
| lower  | low \| er        |
| lowest | low \| es \| t   |

### 6. Fifth merge: es + t → est

### Final tokenization

| Word   | Tokens       | Count    |
|--------|--------------|----------|
| low    | low          | 1 token  |
| lower  | low \| er    | 2 tokens |
| lowest | low \| est   | 2 tokens |

## First, what is a byte?

A byte is a unit of digital information containing 8 bits.

```
1 byte = 8 bits
```

A single byte can represent 256 different values: **0 to 255**.

Therefore, we can create a base vocabulary containing all 256 possible byte values.

## UTF-8

Unicode has predetermined code points for virtually all standardized writing characters and symbols used in human languages and digital text.

For example:
- English alphabets: A–Z, a–z
- Indian scripts: Devanagari, Telugu, Kannada, Tamil, etc.
- Other languages: Chinese, Japanese, Arabic, Greek, Russian, etc.
- Numbers: 0–9 and other numeral systems
- Punctuation: ., !, ?, @, #
- Mathematical symbols: ∑, ∫, √, π
- Currency symbols: ₹, $, €, £
- Emojis: 😊, ❤️, 🚀
- Special symbols: ©, ®, ™

### A few actual Unicode assignments

| Character | Code point |
|-----------|------------|
| A         | U+0041     |
| Z         | U+005A     |
| अ         | U+0905     |
| క         | U+0C15     |
| க         | U+0B95     |
| π         | U+03C0     |
| ₹         | U+20B9     |
| 😊        | U+1F60A    |
