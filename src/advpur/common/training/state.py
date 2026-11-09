from __future__ import annotations

import random
import copy
import numpy as np
import torch


def validate_resume_config(saved, config, sections):
    """Reject silent changes to the stochastic optimization problem on resume."""
    old = saved.get("training_config")
    if old is None:
        raise ValueError("Resume checkpoint lacks its training configuration")
    if old["profile"] != config["profile"] or old["seed"] != config["seed"] or old["method"] != config["method"]:
        raise ValueError("Resume profile, seed or method changed")
    for section in sections:
        previous, current = copy.deepcopy(old[section]), copy.deepcopy(config[section])
        # A new total step target and checkpoint/log frequency are operational.
        ignored = {"resume", "max_steps", "save_every", "log_every"}
        if section == "teacher_training":
            ignored.add("epochs")  # Adam teacher has no epoch-dependent scheduler.
        for key in ignored:
            previous.pop(key, None)
            current.pop(key, None)
        if section == "rrpd":
            for value in (previous.get("joint", {}), current.get("joint", {})):
                for key in ignored:
                    value.pop(key, None)
        if previous != current:
            raise ValueError(f"Resume training section changed: {section}")


def rng_state():
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), state[2], state[3], state[4]],
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def cpu_state(module):
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def batches_from_step(dataset, loader_config, seed, start_step=0):
    """Reconstruct a deterministic epoch permutation, including mid-epoch resume."""
    from ..data import make_loader
    length = (len(dataset) + loader_config["batch_size"] - 1) // loader_config["batch_size"]
    epoch, offset = divmod(start_step, length)
    while True:
        generator = torch.Generator().manual_seed(seed + epoch)
        loader = make_loader(dataset, loader_config, shuffle=True, generator=generator)
        for i, batch in enumerate(loader):
            if i >= offset:
                yield batch
        epoch += 1
        offset = 0
