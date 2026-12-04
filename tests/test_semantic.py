from types import SimpleNamespace

import numpy as np
import torch

from poetry_gen.metrics import LineSemSimMetric


def test_each_candidate_gets_its_own_similarity():
    embeddings = {"target": [1.0, 0.0], "same": [1.0, 0.0], "orthogonal": [0.0, 1.0], "opposite": [-1.0, 0.0]}
    model = SimpleNamespace(
        encode=lambda texts: np.array([embeddings[text] for text in texts]),
        similarity=lambda a, b: torch.tensor(np.array(a)) @ torch.tensor(np.array(b)).T,
    )
    metric = LineSemSimMetric(model=model, target="last_line", batch_size=2)

    assert [score.value for score in metric.batch_score(["same", "orthogonal", "opposite"], ["target"])] == [
        1.0,
        0.0,
        -1.0,
    ]
