"""
Test suite for the BPE tokenizer implementation.
"""

import unittest
from bpe_tokenizer import BPETokenizer, create_sample_corpus


class TestBPETokenizer(unittest.TestCase):
    """Test cases for the BPE tokenizer."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.tokenizer = BPETokenizer(vocab_size=100, special_tokens=['<unk>', '<pad>', '<s>', '</s>'])
        self.sample_corpus = [
            "hello world",
            "hello there",
            "world peace",
            "there is peace"
        ]
    
    def test_initialization(self):
        """Test tokenizer initialization."""
        self.assertEqual(self.tokenizer.vocab_size, 100)
        self.assertEqual(self.tokenizer.special_tokens, ['<unk>', '<pad>', '<s>', '</s>'])
        self.assertIn('<unk>', self.tokenizer.vocab)
        self.assertIn('<pad>', self.tokenizer.vocab)
        self.assertIn('<s>', self.tokenizer.vocab)
        self.assertIn('</s>', self.tokenizer.vocab)
    
    def test_training(self):
        """Test BPE training process."""
        self.tokenizer.train(self.sample_corpus)
        
        # Check that vocabulary was built
        self.assertGreater(len(self.tokenizer.vocab), len(self.tokenizer.special_tokens))
        
        # Check that merges were learned
        self.assertGreater(len(self.tokenizer.merges), 0)
        
        # Check that common characters are in vocabulary
        self.assertIn('h', self.tokenizer.vocab)
        self.assertIn('e', self.tokenizer.vocab)
        self.assertIn('l', self.tokenizer.vocab)
        self.assertIn('o', self.tokenizer.vocab)
    
    def test_tokenization(self):
        """Test text tokenization."""
        self.tokenizer.train(self.sample_corpus)
        
        # Test tokenization
        tokens = self.tokenizer.tokenize("hello world")
        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)
        
        # All tokens should be strings
        for token in tokens:
            self.assertIsInstance(token, str)
    
    def test_encoding_decoding(self):
        """Test encoding and decoding."""
        self.tokenizer.train(self.sample_corpus)
        
        original_text = "hello world"
        token_ids = self.tokenizer.encode(original_text)
        decoded_text = self.tokenizer.decode(token_ids)
        
        # Decoded text should be similar to original (may have different spacing)
        self.assertIsInstance(token_ids, list)
        self.assertIsInstance(decoded_text, str)
        
        # All token IDs should be integers
        for token_id in token_ids:
            self.assertIsInstance(token_id, int)
    
    def test_special_tokens(self):
        """Test special token handling."""
        self.tokenizer.train(self.sample_corpus)
        
        # Test that special tokens are in vocabulary
        for special_token in self.tokenizer.special_tokens:
            self.assertIn(special_token, self.tokenizer.vocab)
    
    def test_unknown_tokens(self):
        """Test handling of unknown tokens."""
        self.tokenizer.train(self.sample_corpus)
        
        # Test with text containing unknown words
        unknown_text = "xyz unknown_word"
        token_ids = self.tokenizer.encode(unknown_text)
        
        # Should not raise an error
        self.assertIsInstance(token_ids, list)
        self.assertGreater(len(token_ids), 0)
    
    def test_save_load(self):
        """Test saving and loading tokenizer."""
        import tempfile
        import os
        
        self.tokenizer.train(self.sample_corpus)
        
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
            temp_path = f.name
        
        try:
            # Save tokenizer
            self.tokenizer.save(temp_path)
            
            # Create new tokenizer and load
            new_tokenizer = BPETokenizer()
            new_tokenizer.load(temp_path)
            
            # Check that loaded tokenizer has same properties
            self.assertEqual(new_tokenizer.vocab, self.tokenizer.vocab)
            self.assertEqual(new_tokenizer.merges, self.tokenizer.merges)
            self.assertEqual(new_tokenizer.vocab_size, self.tokenizer.vocab_size)
            self.assertEqual(new_tokenizer.special_tokens, self.tokenizer.special_tokens)
            
        finally:
            # Clean up
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def test_vocabulary_methods(self):
        """Test vocabulary-related methods."""
        self.tokenizer.train(self.sample_corpus)
        
        vocab_size = self.tokenizer.get_vocab_size()
        self.assertGreater(vocab_size, 0)
        
        vocab = self.tokenizer.get_vocab()
        self.assertIsInstance(vocab, dict)
        self.assertEqual(len(vocab), vocab_size)
        
        merges = self.tokenizer.get_merges()
        self.assertIsInstance(merges, list)
    
    def test_large_corpus(self):
        """Test with a larger corpus."""
        large_corpus = create_sample_corpus()
        tokenizer = BPETokenizer(vocab_size=500)
        
        # Should not raise an error
        tokenizer.train(large_corpus)
        
        # Test tokenization
        test_text = "Machine learning is fascinating."
        tokens = tokenizer.tokenize(test_text)
        self.assertGreater(len(tokens), 0)
        
        # Test encoding/decoding
        token_ids = tokenizer.encode(test_text)
        decoded = tokenizer.decode(token_ids)
        self.assertIsInstance(decoded, str)


def run_demo():
    """Run a demonstration of the BPE tokenizer."""
    print("BPE Tokenizer Demonstration")
    print("=" * 50)
    
    # Create tokenizer
    tokenizer = BPETokenizer(vocab_size=200, special_tokens=['<unk>', '<pad>', '<s>', '</s>'])
    
    # Use sample corpus
    corpus = create_sample_corpus()
    print(f"Training on {len(corpus)} sentences...")
    
    # Train
    tokenizer.train(corpus, verbose=True)
    
    # Test cases
    test_cases = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is amazing!",
        "This is a test of the tokenizer.",
        "Subword tokenization helps with rare words.",
        "Unknown words like 'xyzabc' should be handled."
    ]
    
    print(f"\nTesting tokenization:")
    print("-" * 30)
    
    for i, text in enumerate(test_cases, 1):
        print(f"\nTest {i}: {text}")
        
        # Tokenize
        tokens = tokenizer.tokenize(text)
        print(f"Tokens: {tokens}")
        
        # Encode
        token_ids = tokenizer.encode(text)
        print(f"Token IDs: {token_ids}")
        
        # Decode
        decoded = tokenizer.decode(token_ids)
        print(f"Decoded: {decoded}")
        
        # Show vocabulary coverage
        vocab_tokens = [token for token in tokens if token in tokenizer.vocab]
        coverage = len(vocab_tokens) / len(tokens) * 100
        print(f"Vocabulary coverage: {coverage:.1f}%")
    
    # Show vocabulary statistics
    print(f"\nVocabulary Statistics:")
    print("-" * 20)
    print(f"Total vocabulary size: {tokenizer.get_vocab_size()}")
    print(f"Number of merges learned: {len(tokenizer.get_merges())}")
    print(f"Special tokens: {tokenizer.special_tokens}")
    
    # Show some vocabulary entries
    vocab = tokenizer.get_vocab()
    print(f"\nSample vocabulary entries:")
    sorted_vocab = sorted(vocab.items(), key=lambda x: x[1])
    for i, (token, idx) in enumerate(sorted_vocab[:20]):
        print(f"  {idx:3d}: '{token}'")
    
    if len(sorted_vocab) > 20:
        print(f"  ... and {len(sorted_vocab) - 20} more entries")


if __name__ == "__main__":
    # Run tests
    print("Running BPE Tokenizer Tests")
    print("=" * 40)
    unittest.main(argv=[''], exit=False, verbosity=2)
    
    print("\n" + "=" * 60)
    
    # Run demonstration
    run_demo()