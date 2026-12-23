"""Stop a training run and continue it later without changing its result.

`state.pt` holds everything the next epoch depends on: the three networks, the optimizer, how far the run got, the
evaluation log and the state of every random number generator. `ckpt.pt` stays what it was, the networks alone, for
evaluation. The file is written under a temporary name and then renamed, so an interruption never leaves half a file.
"""
import os
import random

import torch

# Settings that may differ between the two halves of a run without changing what it computes.
NOT_PART_OF_THE_RUN = ("out_dir", "num_workers", "device", "eval")


def random_state():
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_random_state(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def comparable(cfg):
    cfg = {key: value for key, value in cfg.items() if key not in NOT_PART_OF_THE_RUN}
    cfg["data"] = {key: value for key, value in cfg["data"].items() if key != "root"}
    return cfg


def save_state(folder, **state):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "state.pt")
    torch.save({**state, "random": random_state()}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_state(folder, cfg):
    """The saved state on the CPU, or None if there is none yet. Refuses the state of a different run."""
    path = os.path.join(folder, "state.pt")
    if not os.path.isfile(path):
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    if comparable(state["config"]) != comparable(cfg):
        raise SystemExit(f"{path} belongs to a run with other settings. Use another --resume folder, or the same settings.")
    return state
