"""
Byte-Pair Encoding (BPE) Tokenizer Implementation

This module implements a BPE-based subword tokenizer that can:
1. Train on a corpus to learn subword merges
2. Tokenize text into subword units
3. Detokenize subword units back to text
4. Handle special tokens and vocabulary management
"""

import re
import json
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Set, Optional, Union
import unicodedata


class BPETokenizer:
    """
    Byte-Pair Encoding tokenizer implementation.
    
    BPE works by iteratively merging the most frequent pairs of tokens
    in the training corpus, building up a vocabulary of subword units.
    """
    
    def __init__(self, vocab_size: int = 10000, special_tokens: Optional[List[str]] = None):
        """
        Initialize the BPE tokenizer.
        
        Args:
            vocab_size: Maximum vocabulary size (including special tokens)
            special_tokens: List of special tokens (e.g., ['<unk>', '<pad>', '<s>', '</s>'])
        """
        self.vocab_size = vocab_size
        self.special_tokens = special_tokens or ['<unk>', '<pad>', '<s>', '</s>']
        self.vocab = {}
        self.merges = []
        self.word_freqs = Counter()
        self.splits = {}
        
        # Initialize special tokens
        for i, token in enumerate(self.special_tokens):
            self.vocab[token] = i
    
    def _get_word_freqs(self, corpus: List[str]) -> Counter:
        """Extract word frequencies from corpus."""
        word_freqs = Counter()
        for text in corpus:
            # Simple whitespace tokenization
            words = text.split()
            for word in words:
                word_freqs[word] += 1
        return word_freqs
    
    def _get_splits(self, word: str) -> List[str]:
        """Split word into characters with end-of-word marker."""
        return list(word) + ['</w>']
    
    def _get_pairs(self, word: List[str]) -> Set[Tuple[str, str]]:
        """Get all consecutive pairs in a word."""
        pairs = set()
        prev_char = word[0]
        for char in word[1:]:
            pairs.add((prev_char, char))
            prev_char = char
        return pairs
    
    def _merge_vocab(self, pair: Tuple[str, str], vocab: Dict[Tuple[str, ...], int]) -> Dict[Tuple[str, ...], int]:
        """Merge a pair in the vocabulary."""
        bigram = re.escape(' '.join(pair))
        p = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
        new_vocab = {}
        word = ' '.join(pair)
        replacement = ''.join(pair)
        
        for word_in_vocab in vocab:
            new_word = p.sub(replacement, ' '.join(word_in_vocab))
            new_word = tuple(new_word.split())
            new_vocab[new_word] = vocab[word_in_vocab]
        
        return new_vocab
    
    def train(self, corpus: List[str], verbose: bool = False) -> None:
        """
        Train the BPE tokenizer on a corpus.
        
        Args:
            corpus: List of text strings to train on
            verbose: Whether to print training progress
        """
        if verbose:
            print("Starting BPE training...")
        
        # Get word frequencies
        self.word_freqs = self._get_word_freqs(corpus)
        if verbose:
            print(f"Found {len(self.word_freqs)} unique words")
        
        # Initialize vocabulary with characters
        vocab = {}
        for word, freq in self.word_freqs.items():
            word_tokens = self._get_splits(word)
            vocab[tuple(word_tokens)] = freq
        
        # Get all unique characters
        alphabet = set()
        for word in self.word_freqs.keys():
            for letter in word:
                alphabet.add(letter)
        alphabet.add('</w>')
        
        # Add characters to vocabulary
        for char in alphabet:
            vocab[(char,)] = 0
        
        # Calculate initial character frequencies
        for word, freq in self.word_freqs.items():
            word_tokens = self._get_splits(word)
            for token in word_tokens:
                vocab[(token,)] += freq
        
        # BPE training loop
        num_merges = self.vocab_size - len(self.special_tokens) - len(alphabet)
        if verbose:
            print(f"Will perform {num_merges} merges")
        
        for i in range(num_merges):
            pairs = self._get_pairs(list(vocab.keys()))
            if not pairs:
                break
            
            # Calculate pair frequencies
            pair_freqs = defaultdict(int)
            for word, freq in vocab.items():
                word_pairs = self._get_pairs(list(word))
                for pair in word_pairs:
                    pair_freqs[pair] += freq
            
            # Find most frequent pair
            if not pair_freqs:
                break
                
            best_pair = max(pair_freqs, key=pair_freqs.get)
            self.merges.append(best_pair)
            
            # Merge the pair
            vocab = self._merge_vocab(best_pair, vocab)
            
            if verbose and (i + 1) % 100 == 0:
                print(f"Completed {i + 1} merges")
        
        # Build final vocabulary
        self.vocab = {}
        
        # Add special tokens
        for i, token in enumerate(self.special_tokens):
            self.vocab[token] = i
        
        # Add all unique tokens from the final vocabulary
        vocab_idx = len(self.special_tokens)
        for word in vocab.keys():
            token = ''.join(word)
            if token not in self.vocab:
                self.vocab[token] = vocab_idx
                vocab_idx += 1
        
        if verbose:
            print(f"Training completed. Final vocabulary size: {len(self.vocab)}")
    
    def _apply_merges(self, word: str) -> List[str]:
        """Apply learned merges to a word."""
        word = self._get_splits(word)
        
        for pair in self.merges:
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                    new_word.append(pair[0] + pair[1])
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        
        return word
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into subword units.
        
        Args:
            text: Input text to tokenize
            
        Returns:
            List of subword tokens
        """
        tokens = []
        words = text.split()
        
        for word in words:
            subword_tokens = self._apply_merges(word)
            tokens.extend(subword_tokens)
        
        return tokens
    
    def encode(self, text: str) -> List[int]:
        """
        Encode text to token IDs.
        
        Args:
            text: Input text to encode
            
        Returns:
            List of token IDs
        """
        tokens = self.tokenize(text)
        token_ids = []
        
        for token in tokens:
            if token in self.vocab:
                token_ids.append(self.vocab[token])
            else:
                # Handle unknown tokens
                if '<unk>' in self.vocab:
                    token_ids.append(self.vocab['<unk>'])
                else:
                    # Fallback: use the last token in vocab
                    token_ids.append(len(self.vocab) - 1)
        
        return token_ids
    
    def decode(self, token_ids: List[int]) -> str:
        """
        Decode token IDs back to text.
        
        Args:
            token_ids: List of token IDs to decode
            
        Returns:
            Decoded text string
        """
        # Create reverse vocabulary
        id_to_token = {v: k for k, v in self.vocab.items()}
        
        tokens = []
        for token_id in token_ids:
            if token_id in id_to_token:
                token = id_to_token[token_id]
                # Remove end-of-word markers and add space
                if token.endswith('</w>'):
                    token = token[:-4] + ' '
                tokens.append(token)
        
        return ''.join(tokens).strip()
    
    def save(self, filepath: str) -> None:
        """Save the tokenizer to a file."""
        data = {
            'vocab': self.vocab,
            'merges': self.merges,
            'vocab_size': self.vocab_size,
            'special_tokens': self.special_tokens
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def load(self, filepath: str) -> None:
        """Load the tokenizer from a file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.vocab = data['vocab']
        self.merges = [tuple(merge) for merge in data['merges']]
        self.vocab_size = data['vocab_size']
        self.special_tokens = data['special_tokens']
    
    def get_vocab_size(self) -> int:
        """Get the current vocabulary size."""
        return len(self.vocab)
    
    def get_vocab(self) -> Dict[str, int]:
        """Get the vocabulary dictionary."""
        return self.vocab.copy()
    
    def get_merges(self) -> List[Tuple[str, str]]:
        """Get the list of learned merges."""
        return self.merges.copy()


def create_sample_corpus() -> List[str]:
    """Create a sample corpus for testing."""
    return [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is a subset of artificial intelligence.",
        "Natural language processing helps computers understand human language.",
        "Deep learning uses neural networks with multiple layers.",
        "Tokenization is the process of splitting text into smaller units.",
        "Subword tokenization helps handle out-of-vocabulary words.",
        "Byte-pair encoding is an effective subword tokenization method.",
        "The transformer architecture revolutionized natural language processing.",
        "Attention mechanisms allow models to focus on relevant parts of input.",
        "Pre-trained language models can be fine-tuned for specific tasks."
    ]


if __name__ == "__main__":
    # Example usage
    print("BPE Tokenizer Example")
    print("=" * 50)
    
    # Create tokenizer
    tokenizer = BPETokenizer(vocab_size=1000, special_tokens=['<unk>', '<pad>', '<s>', '</s>'])
    
    # Create sample corpus
    corpus = create_sample_corpus()
    print(f"Training on {len(corpus)} sentences")
    
    # Train the tokenizer
    tokenizer.train(corpus, verbose=True)
    
    # Test tokenization
    test_text = "The quick brown fox jumps over the lazy dog."
    print(f"\nOriginal text: {test_text}")
    
    tokens = tokenizer.tokenize(test_text)
    print(f"Tokens: {tokens}")
    
    token_ids = tokenizer.encode(test_text)
    print(f"Token IDs: {token_ids}")
    
    decoded = tokenizer.decode(token_ids)
    print(f"Decoded text: {decoded}")
    
    # Show vocabulary info
    print(f"\nVocabulary size: {tokenizer.get_vocab_size()}")
    print(f"Number of merges learned: {len(tokenizer.get_merges())}")
    
    # Show some vocabulary entries
    vocab = tokenizer.get_vocab()
    print(f"\nFirst 20 vocabulary entries:")
    for i, (token, idx) in enumerate(sorted(vocab.items(), key=lambda x: x[1])):
        if i < 20:
            print(f"  {idx}: '{token}'")
        else:
            break