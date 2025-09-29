#!/usr/bin/env python3
"""
Example usage of the BPE tokenizer.
This script demonstrates how to train and use the BPE tokenizer.
"""

from bpe_tokenizer import BPETokenizer, create_sample_corpus


def main():
    print("BPE Tokenizer Example Usage")
    print("=" * 50)
    
    # Create a tokenizer with custom settings
    tokenizer = BPETokenizer(
        vocab_size=500,
        special_tokens=['<unk>', '<pad>', '<s>', '</s>', '<mask>']
    )
    
    # Use the sample corpus or create your own
    corpus = create_sample_corpus()
    print(f"Training corpus contains {len(corpus)} sentences")
    
    # Train the tokenizer
    print("\nTraining tokenizer...")
    tokenizer.train(corpus, verbose=True)
    
    # Test different types of text
    test_cases = [
        "Hello world!",
        "Machine learning is fascinating.",
        "This is a test with some unknown words like 'xyzabc'.",
        "The quick brown fox jumps over the lazy dog.",
        "Natural language processing helps computers understand text."
    ]
    
    print(f"\nTesting tokenization on {len(test_cases)} examples:")
    print("-" * 60)
    
    for i, text in enumerate(test_cases, 1):
        print(f"\nExample {i}:")
        print(f"Original: {text}")
        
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
        known_tokens = [t for t in tokens if t in tokenizer.vocab]
        coverage = len(known_tokens) / len(tokens) * 100 if tokens else 0
        print(f"Vocabulary coverage: {coverage:.1f}%")
    
    # Show vocabulary statistics
    print(f"\nVocabulary Statistics:")
    print(f"Total vocabulary size: {tokenizer.get_vocab_size()}")
    print(f"Number of merges learned: {len(tokenizer.get_merges())}")
    print(f"Special tokens: {tokenizer.special_tokens}")
    
    # Save the tokenizer
    print(f"\nSaving tokenizer to 'example_tokenizer.json'...")
    tokenizer.save('example_tokenizer.json')
    print("Tokenizer saved successfully!")
    
    # Demonstrate loading
    print(f"\nLoading tokenizer from file...")
    new_tokenizer = BPETokenizer()
    new_tokenizer.load('example_tokenizer.json')
    
    # Test that loaded tokenizer works the same
    test_text = "Hello world!"
    original_tokens = tokenizer.tokenize(test_text)
    loaded_tokens = new_tokenizer.tokenize(test_text)
    
    print(f"Original tokenizer tokens: {original_tokens}")
    print(f"Loaded tokenizer tokens: {loaded_tokens}")
    print(f"Tokens match: {original_tokens == loaded_tokens}")
    
    # Show some learned merges
    print(f"\nFirst 10 learned merges:")
    merges = tokenizer.get_merges()
    for i, merge in enumerate(merges[:10]):
        print(f"  {i+1}: '{merge[0]}' + '{merge[1]}' -> '{merge[0]}{merge[1]}'")
    
    if len(merges) > 10:
        print(f"  ... and {len(merges) - 10} more merges")


if __name__ == "__main__":
    main()