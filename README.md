# GenAILab2 - Character-Level and Word-Level Text Generation

## Generative AI - Lab 2
### Kaunas University of Technology

## Overview
This project implements **three text generation models** at both character-level and word-level:
1. **Markov Chain Model (MCM)** — statistical n-gram based approach
2. **Vanilla RNN** — Recurrent Neural Network (trained from scratch)
3. **LSTM** — Long Short-Term Memory network (trained from scratch)

No pretrained models are used.

## Project Structure
```
GenAILab2/
├── data/
│   └── dataset.txt          # English text dataset (10K+ words)
├── models/                   # Saved model checkpoints
├── results/                  # Output tables, plots, analysis
├── src/
│   ├── data_preparation.py   # Dataset loading & preprocessing
│   ├── markov_model.py       # MCM for char-level & word-level
│   ├── rnn_model.py          # Vanilla RNN for char-level & word-level
│   ├── lstm_model.py         # LSTM for char-level & word-level
│   ├── train.py              # Training loop utilities
│   └── utils.py              # Helper functions (timing, memory, etc.)
├── main_notebook.ipynb       # Main notebook with all experiments
├── requirements.txt          # Python dependencies
├── .gitignore
└── README.md
```

## Setup
```bash
pip install -r requirements.txt
```

## Usage
Run `main_notebook.ipynb` to:
1. Prepare the dataset
2. Train all 6 models (3 char-level + 3 word-level)
3. Generate text samples
4. Compare results in a summary table

## Requirements
- Python 3.8+
- PyTorch
- NumPy
- Matplotlib
- psutil (for memory tracking)
