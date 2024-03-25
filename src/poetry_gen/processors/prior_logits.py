import torch
import torch.nn.functional as F
from transformers import LogitsProcessor


class InfusePriorLogits(LogitsProcessor):
    def __init__(self, prior: torch.FloatTensor, entropy_threshold: float, device: torch.device | str | int = None):
        """
        A logitsprocessor that infuses a given prior of the vocabulary into the logits when the entropy is
        below a certain threshold.
        """
        device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.prior = prior.to(device)
        self.prior_log = self.prior.log()

        self.entropy_threshold = entropy_threshold

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        probs = F.softmax(scores, dim=-1)
        log_probs = torch.log(probs + 1e-20)  # Adding a small value to prevent log(0)

        # Calculate entropy
        entropy = -(probs * log_probs).sum(dim=-1, keepdim=True)
        # Adjust scores by adding the prior log
        adjusted_scores = scores + self.prior_log
        # Use the adjusted scores where entropy is below the threshold
        scores = torch.where(entropy < self.entropy_threshold, adjusted_scores, scores)

        return scores
