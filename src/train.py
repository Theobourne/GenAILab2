"""
Training loop utilities for RNN and LSTM models.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.utils import TrainingTracker


def train_model(model, dataset, epochs=20, batch_size=64, lr=0.003,
                clip_grad=5.0, device=None, verbose=True):
    """
    Generic training loop for RNN / LSTM models.

    Args:
        model: nn.Module (VanillaRNN or LSTMModel)
        dataset: CharDataset or WordDataset
        epochs: Number of training epochs
        batch_size: Batch size
        lr: Learning rate
        clip_grad: Gradient clipping value
        device: Torch device
        verbose: Print progress

    Returns:
        dict with training history and tracker info
    """
    if device is None:
        device = torch.device("cpu")

    model = model.to(device)
    model.train()

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    tracker = TrainingTracker()
    tracker.start()

    history = {"epoch": [], "loss": []}

    for epoch in range(1, epochs + 1):
        total_loss = 0
        num_batches = 0

        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            hidden = model.init_hidden(batch_size, device)

            # Detach hidden state for LSTM (tuple) or RNN (tensor)
            if isinstance(hidden, tuple):
                hidden = tuple(h.detach() for h in hidden)
            else:
                hidden = hidden.detach()

            optimizer.zero_grad()

            logits, hidden = model(x_batch, hidden)

            # Reshape for loss: (batch * seq_length, vocab_size) vs (batch * seq_length,)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y_batch.reshape(-1))
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        history["epoch"].append(epoch)
        history["loss"].append(avg_loss)

        tracker.update_memory()

        if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == 1):
            print(f"  Epoch {epoch}/{epochs} — Loss: {avg_loss:.4f}")

    tracker.stop()

    return {
        "history": history,
        "tracker": tracker.summary(),
    }
