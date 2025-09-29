# Byte-Pair Encoding (BPE) Tokenizer

A pure Python implementation of Byte-Pair Encoding (BPE) subword tokenization, commonly used in modern NLP models like GPT, BERT, and T5.

## Features

- **Pure Python Implementation**: No external dependencies required
- **Full BPE Training**: Learn subword merges from any text corpus
- **Flexible Vocabulary**: Configurable vocabulary size and special tokens
- **Encoding/Decoding**: Convert text to token IDs and back
- **Save/Load**: Persist trained tokenizers to disk
- **Special Token Support**: Handle unknown tokens, padding, and sentence boundaries

## What is BPE?

Byte-Pair Encoding is a subword tokenization algorithm that:

1. Starts with character-level tokenization
2. Iteratively merges the most frequent pairs of tokens
3. Builds a vocabulary of subword units
4. Handles out-of-vocabulary words by breaking them into known subwords

This approach balances between word-level and character-level tokenization, making it effective for handling rare words and morphologically rich languages.

## Quick Start

```python
from bpe_tokenizer import BPETokenizer

# Create tokenizer
tokenizer = BPETokenizer(vocab_size=1000, special_tokens=['<unk>', '<pad>', '<s>', '</s>'])

# Train on your corpus
corpus = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is a subset of artificial intelligence.",
    "Natural language processing helps computers understand human language."
]
tokenizer.train(corpus)

# Tokenize text
text = "The quick brown fox jumps over the lazy dog."
tokens = tokenizer.tokenize(text)
print(tokens)  # ['The', 'quick', 'brown', 'fox', 'jumps', 'over', 'the', 'lazy', 'dog', '.']

# Encode to token IDs
token_ids = tokenizer.encode(text)
print(token_ids)  # [45, 123, 67, 89, 234, 12, 45, 156, 78, 9]

# Decode back to text
decoded = tokenizer.decode(token_ids)
print(decoded)  # "The quick brown fox jumps over the lazy dog."
```

## API Reference

### BPETokenizer

#### `__init__(vocab_size=10000, special_tokens=None)`
Initialize the BPE tokenizer.

- `vocab_size`: Maximum vocabulary size (including special tokens)
- `special_tokens`: List of special tokens (default: `['<unk>', '<pad>', '<s>', '</s>']`)

#### `train(corpus, verbose=False)`
Train the tokenizer on a corpus of text.

- `corpus`: List of text strings to train on
- `verbose`: Whether to print training progress

#### `tokenize(text)`
Tokenize text into subword units.

- `text`: Input text to tokenize
- Returns: List of subword tokens

#### `encode(text)`
Encode text to token IDs.

- `text`: Input text to encode
- Returns: List of token IDs

#### `decode(token_ids)`
Decode token IDs back to text.

- `token_ids`: List of token IDs to decode
- Returns: Decoded text string

#### `save(filepath)`
Save the tokenizer to a JSON file.

#### `load(filepath)`
Load the tokenizer from a JSON file.

#### `get_vocab_size()`
Get the current vocabulary size.

#### `get_vocab()`
Get the vocabulary dictionary.

#### `get_merges()`
Get the list of learned merges.

## Examples

### Basic Usage

```python
from bpe_tokenizer import BPETokenizer

# Create and train tokenizer
tokenizer = BPETokenizer(vocab_size=500)
corpus = ["hello world", "hello there", "world peace"]
tokenizer.train(corpus)

# Tokenize
tokens = tokenizer.tokenize("hello world")
print(tokens)  # ['hello', 'world']
```

### With Special Tokens

```python
tokenizer = BPETokenizer(
    vocab_size=1000,
    special_tokens=['<unk>', '<pad>', '<s>', '</s>', '<mask>']
)
```

### Save and Load

```python
# Save trained tokenizer
tokenizer.save('my_tokenizer.json')

# Load tokenizer
new_tokenizer = BPETokenizer()
new_tokenizer.load('my_tokenizer.json')
```

### Handle Unknown Words

```python
# Train on limited corpus
tokenizer.train(["hello world", "good morning"])

# Test with unknown words
tokens = tokenizer.tokenize("hello universe")  # 'universe' is unknown
# Will be broken down into known subwords or use <unk> token
```

## Testing

Run the test suite:

```bash
python test_bpe_tokenizer.py
```

This will run unit tests and a demonstration of the tokenizer's capabilities.

## Algorithm Details

The BPE algorithm works as follows:

1. **Initialize**: Start with character-level tokenization
2. **Count Pairs**: Count frequency of all consecutive token pairs
3. **Merge**: Replace the most frequent pair with a new merged token
4. **Repeat**: Continue until desired vocabulary size is reached
5. **Build Vocabulary**: Create final vocabulary from all learned merges

### Example Training Process

Starting with corpus: `["hello", "world", "hello", "there"]`

1. Character-level: `h-e-l-l-o`, `w-o-r-l-d`, `h-e-l-l-o`, `t-h-e-r-e`
2. Most frequent pair: `l-l` (appears in "hello")
3. Merge: `h-e-ll-o`, `w-o-r-l-d`, `h-e-ll-o`, `t-h-e-r-e`
4. Continue until vocabulary size reached

## Performance Notes

- Training time scales with corpus size and vocabulary size
- Memory usage is proportional to vocabulary size
- Tokenization is fast after training
- No external dependencies required

## Use Cases

- **Language Models**: Preprocessing for GPT-style models
- **Machine Translation**: Handling rare words and morphologies
- **Text Classification**: Consistent tokenization across domains
- **Research**: Understanding subword tokenization effects

## Limitations

- Requires training on representative corpus
- May not handle very rare languages well
- Vocabulary size affects compression vs. coverage trade-off
- No built-in normalization (case, accents, etc.)

## Contributing

This is a educational implementation. For production use, consider:
- Adding Unicode normalization
- Implementing more efficient data structures
- Adding batch processing
- Supporting different tokenization strategies

## License

This implementation is provided for educational purposes. Feel free to use and modify as needed.