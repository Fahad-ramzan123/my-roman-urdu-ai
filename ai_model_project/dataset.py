import numpy as np
import torch
from config import TRAIN_BIN_PATH, VAL_BIN_PATH

class BinaryTokenDataset:
    def __init__(self, bin_path, block_size: int, device: str):
        self.bin_path = bin_path
        self.block_size = block_size
        self.device = device
        if not bin_path.exists():
            raise FileNotFoundError(f"Binary data file nahi mili: {bin_path}")
        self.tokens = np.memmap(str(bin_path), dtype=np.uint16, mode="r")
        self.n_tokens = len(self.tokens)
        if self.n_tokens <= block_size + 1:
            raise ValueError(f"{bin_path.name} mein sirf {self.n_tokens} tokens hain, block_size={block_size}")

    def get_batch(self, batch_size: int, generator=None):
        max_start = self.n_tokens - self.block_size - 1
        ix = np.random.randint(0, max_start, size=batch_size)
        x_np = np.stack([self.tokens[i : i + self.block_size] for i in ix]).astype(np.int64)
        y_np = np.stack([self.tokens[i + 1 : i + 1 + self.block_size] for i in ix]).astype(np.int64)
        return torch.from_numpy(x_np).to(self.device), torch.from_numpy(y_np).to(self.device)
