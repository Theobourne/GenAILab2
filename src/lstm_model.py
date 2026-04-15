"""
LSTM model for character-level and word-level text generation.
Implemented from scratch using PyTorch (no pretrained models).
"""
import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """
    LSTM for sequence generation.
    Can be used for both character-level and word-level generation.
    """

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers=1, dropout=0.2):
        """
        Args:
            vocab_size: Size of the vocabulary.
            embedding_dim: Dimension of the embedding layer.
            hidden_dim: Number of hidden units in the LSTM.
            num_layers: Number of stacked LSTM layers.
            dropout: Dropout rate between LSTM layers.
        """
        super(LSTMModel, self).__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden=None):
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, seq_length)
            hidden: Tuple of (h_0, c_0) hidden states

        Returns:
            output: Logits of shape (batch_size, seq_length, vocab_size)
            hidden: Updated hidden state tuple (h_n, c_n)
        """
        emb = self.dropout(self.embedding(x))  # (batch, seq, emb_dim)
        out, hidden = self.lstm(emb, hidden)    # (batch, seq, hidden_dim)
        out = self.dropout(out)
        logits = self.fc(out)                   # (batch, seq, vocab_size)
        return logits, hidden

    def init_hidden(self, batch_size, device):
        """Initialize hidden state (h_0, c_0) with zeros."""
        h_0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        c_0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        return (h_0, c_0)

    def generate(self, seed_indices, length, device, temperature=0.8):
        """
        Generate a sequence given seed indices.

        Args:
            seed_indices: list of starting token indices.
            length: number of tokens to generate.
            device: torch device.
            temperature: sampling temperature.

        Returns:
            list of generated token indices (including seed).
        """
        self.eval()
        result = list(seed_indices)
        hidden = self.init_hidden(1, device)

        # Feed seed
        input_seq = torch.tensor([seed_indices], dtype=torch.long, device=device)
        with torch.no_grad():
            logits, hidden = self.forward(input_seq, hidden)

        # Get last prediction
        last_logits = logits[0, -1, :]

        for _ in range(length):
            # Apply temperature
            if temperature <= 0:
                next_idx = torch.argmax(last_logits).item()
            else:
                probs = torch.softmax(last_logits / temperature, dim=-1)
                next_idx = torch.multinomial(probs, 1).item()

            result.append(next_idx)

            # Feed next token
            input_next = torch.tensor([[next_idx]], dtype=torch.long, device=device)
            with torch.no_grad():
                logits, hidden = self.forward(input_next, hidden)
                last_logits = logits[0, -1, :]

        return result

    def get_model_info(self):
        """Return model parameter count and configuration."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "model": "LSTM",
            "vocab_size": self.vocab_size,
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "total_params": total_params,
            "trainable_params": trainable_params,
        }
