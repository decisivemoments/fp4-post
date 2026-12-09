"""Record the actual sampled-token probability and vocabulary entropy during generation."""

import torch
from transformers import LogitsProcessor


class RolloutTokenStats(LogitsProcessor):
    def __init__(self):
        self.previous = None
        self.sampled = []
        self.entropies = []

    def _record_choice(self, token_ids):
        self.sampled.append(self.previous.gather(1, token_ids[:, None]).squeeze(1))

    def __call__(self, input_ids, scores):
        # At this call the last input token is the choice made from the preceding scores.
        if self.previous is not None:
            self._record_choice(input_ids[:, -1])
        self.previous = torch.log_softmax(scores, dim=-1, dtype=torch.float32)
        probabilities = self.previous.exp()
        self.entropies.append(-torch.special.xlogy(probabilities, probabilities).sum(dim=-1))
        return scores

    def finish(self, generated):
        if self.previous is None or len(self.entropies) != generated.shape[1]:
            raise ValueError("Sampling statistics do not match generated sequence positions.")
        self._record_choice(generated[:, -1])
        return torch.stack(self.sampled, dim=1), torch.stack(self.entropies, dim=1)
