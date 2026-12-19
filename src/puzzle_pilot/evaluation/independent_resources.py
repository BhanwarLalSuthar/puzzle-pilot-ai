"""Synchronized development-only resource measurements for deployment."""

import torch

from puzzle_pilot.models import greedy_action, masked_probabilities
from puzzle_pilot.training.run_files import write_json

from .independent import OUT, act, board_inputs, development, models, setup
from .inference_artifact import _times, benchmark_model


class Full(torch.nn.Module):
    """Include value computation in timed calls while selecting from actor logits."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)[0]


def episode(m, board, device):
    b = board.copy()
    while b.get_action_mask().any():
        x, mask = board_inputs([b], device)
        act(b, greedy_action(m(x), mask).item())


@torch.inference_mode()
def measure():
    setup()
    ms = models()
    pool = development()
    result = []
    settings = dict(sizes=[4, 6, 8], batches=[1, 32, 128], warmups=5, repeats=30)
    for device in ("cpu", "cuda"):
        for name, m in [
            ("V2-D", ms["V2-D"]),
            ("RL-P2", ms["RL-P2"].actor),
            ("RL-P2 full", Full(ms["RL-P2"])),
        ]:
            m.to(device).eval()
            rows = benchmark_model(m, pool, device, settings)
            for row in rows:
                boards = pool[row["size"]]
                x, mask = board_inputs(
                    [boards[i % len(boards)] for i in range(row["batch"])], device
                )
                logits = m(x)
                row.update(
                    model=name,
                    parameters=sum(p.numel() for p in m.parameters()),
                    tensor_bytes=sum(p.numel() * p.element_size() for p in m.state_dict().values()),
                    selection=_times(
                        lambda logits=logits, mask=mask: (
                            masked_probabilities(logits, mask),
                            greedy_action(logits, mask),
                        ),
                        device,
                        5,
                        30,
                    ),
                )
                if row["batch"] == 1:
                    row["episode"] = _times(
                        lambda m=m, boards=boards, device=device: episode(m, boards[0], device),
                        device,
                        5,
                        30,
                    )
                del x, mask, logits
            result.extend(rows)
            print(device, name, flush=True)
            m.cpu()
            torch.cuda.empty_cache()
    write_json(OUT / "resources.json", result)


if __name__ == "__main__":
    measure()
