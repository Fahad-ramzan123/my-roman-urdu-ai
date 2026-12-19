# build_tokenizer.py
"""Build a Byte-Level BPE tokenizer with individual digits and special tokens."""

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, processors, trainers
from tokenizer_config import SPECIAL_TOKENS, VOCAB_SIZE, MIN_FREQUENCY


def build_untrained_tokenizer() -> Tokenizer:
    """Create Byte-Level BPE tokenizer (no <unk> needed)."""
    tokenizer = Tokenizer(models.BPE(unk_token=None))

    # Digits alag alag tokens banenge (trading/prices ke liye behtareen)
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])

    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    return tokenizer


def build_trainer() -> trainers.BpeTrainer:
    """Configure BPE trainer for 32,768 vocab and reserved special tokens."""
    return trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=MIN_FREQUENCY,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
