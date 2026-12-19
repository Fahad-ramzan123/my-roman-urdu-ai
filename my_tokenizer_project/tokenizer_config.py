# tokenizer_config.py
"""Shared configuration for the custom multilingual tokenizer."""

VOCAB_SIZE = 32_768
MIN_FREQUENCY = 2

# Special tokens reserved at start of vocab (IDs 0..6)
SPECIAL_TOKENS = [
    "<|pad|>",
    "<|endoftext|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
]

TOKENIZER_JSON = "my_custom_tokenizer.json"
CORPUS_DIR = "corpus"

# Training ke liye balanced languages
TARGET_LANGUAGES = [
    "English",
    "Roman Urdu",
    "Roman Hindi",
    "Korean",
    "Chinese",
    "Trading/Numbers",
]
