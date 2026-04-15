"""
Markov Chain Model for character-level and word-level text generation.
"""
import random
from collections import defaultdict


class MarkovChainModel:
    """
    N-gram Markov Chain Model.
    Works for both character-level and word-level depending on the tokens supplied.
    """

    def __init__(self, order=3):
        """
        Args:
            order: The order of the Markov chain (n-gram size for context).
        """
        self.order = order
        self.transitions = defaultdict(lambda: defaultdict(int))
        self.context_totals = defaultdict(int)
        self._trained = False
        self.mode = None  # 'char' or 'word'

    def train(self, tokens, mode="char"):
        """
        Train the Markov chain on a sequence of tokens.

        Args:
            tokens: list of characters (char mode) or list of words (word mode).
            mode: 'char' or 'word'
        """
        self.mode = mode
        self.transitions = defaultdict(lambda: defaultdict(int))
        self.context_totals = defaultdict(int)

        for i in range(len(tokens) - self.order):
            context = tuple(tokens[i : i + self.order])
            next_token = tokens[i + self.order]
            self.transitions[context][next_token] += 1
            self.context_totals[context] += 1

        self._trained = True

    def generate(self, seed_tokens, length=200, temperature=1.0):
        """
        Generate a sequence starting from seed tokens.

        Args:
            seed_tokens: list of starting tokens (must be >= order length).
            length: number of tokens to generate.
            temperature: controls randomness (lower = more deterministic).

        Returns:
            list of generated tokens.
        """
        if not self._trained:
            raise RuntimeError("Model not trained yet. Call train() first.")

        if len(seed_tokens) < self.order:
            raise ValueError(
                f"Seed must have at least {self.order} tokens, got {len(seed_tokens)}"
            )

        result = list(seed_tokens)

        for _ in range(length):
            context = tuple(result[-self.order :])

            if context not in self.transitions:
                # Fallback: pick random known context
                context = random.choice(list(self.transitions.keys()))

            candidates = self.transitions[context]

            if temperature <= 0:
                # Greedy
                next_token = max(candidates, key=candidates.get)
            else:
                # Weighted sampling with temperature
                tokens_list = list(candidates.keys())
                counts = list(candidates.values())

                # Apply temperature
                weights = [c ** (1.0 / temperature) for c in counts]
                total = sum(weights)
                probs = [w / total for w in weights]

                next_token = random.choices(tokens_list, weights=probs, k=1)[0]

            result.append(next_token)

        return result

    def generate_text(self, seed, length=200, temperature=1.0):
        """
        Generate text from a seed string.

        Args:
            seed: seed string (for char mode) or list of words (for word mode).
            length: number of tokens to generate.
            temperature: sampling temperature.

        Returns:
            Generated text as a string.
        """
        if self.mode == "char":
            seed_tokens = list(seed)
            if len(seed_tokens) < self.order:
                raise ValueError(
                    f"Seed string must be at least {self.order} characters long."
                )
            generated = self.generate(seed_tokens, length, temperature)
            return "".join(generated)
        else:
            if isinstance(seed, str):
                seed_tokens = seed.split()
            else:
                seed_tokens = list(seed)
            if len(seed_tokens) < self.order:
                raise ValueError(
                    f"Seed must have at least {self.order} words."
                )
            generated = self.generate(seed_tokens, length, temperature)
            return " ".join(generated)

    def get_model_info(self):
        """Return model information."""
        return {
            "model": "Markov Chain",
            "order": self.order,
            "mode": self.mode,
            "num_contexts": len(self.transitions),
            "total_transitions": sum(self.context_totals.values()),
        }
