"""Epoch-boundary checkpoints, including optimizer and random-number state."""
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src._01_ingest import save


def save_epoch(state):
    folder = state["folder"]
    epoch = state["epoch"]
    destination = folder / f"resume_epoch_{epoch:04d}"
    pending = folder / f"resume_epoch_{epoch:04d}.partial"
    if destination.exists():
        raise RuntimeError(f"Checkpoint already exists: {destination}")
    pending.mkdir(exist_ok=True)
    state["model"].save_pretrained(pending)
    state["tokenizer"].save_pretrained(pending)
    history = state["history"]
    best_record = max(history, key=lambda row: row["val_ap"])
    payload = dict(
        epoch=epoch,
        optimizer=state["optimizer"].state_dict(),
        scaler=state["scaler"].state_dict(),
        python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all(),
        history=history,
        best=best_record["val_ap"],
        best_epoch=best_record["epoch"],
        train_truncation=state["train_truncation"],
        elapsed=state.get("previous_elapsed", 0) + time.perf_counter() - state["started"],
        config=state["cfg"],
    )
    torch.save(payload, pending / "training_state.pt")
    save(pending / "complete.json", dict(epoch=epoch, next_epoch=epoch + 1))
    pending.replace(destination)
    save(folder / "resume.json", dict(checkpoint=destination.name, epoch=epoch, next_epoch=epoch + 1))
    print(f"C: saved resumable checkpoint after epoch {epoch}", flush=True)


def pause_requested(folder, epoch):
    request = folder / "pause_after_epoch.json"
    return request.exists() and epoch >= json.loads(request.read_text(encoding="utf8"))["epoch"]


def finish_epoch(state):
    save_epoch(state)
    if pause_requested(state["folder"], state["epoch"]):
        save(state["folder"] / "paused.json", dict(
            epoch=state["epoch"], next_epoch=state["epoch"] + 1,
            reason="Requested pause after validation and resumable checkpoint save",
        ))
        print(f"C: paused after epoch {state['epoch']}; resume at epoch {state['epoch'] + 1}", flush=True)
        raise SystemExit(0)


def install_live_pause():
    """Install a one-shot hook at the existing trainer's epoch-history save."""
    module = sys.modules["stage2._25_train_securebert"]
    if getattr(module, "_epoch_pause_installed", False):
        return
    original_save = module.save

    def save_and_pause(path, value):
        original_save(path, value)
        if Path(path).name != "history.json":
            return
        frame = sys._getframe(1)
        if frame.f_code.co_name != "train_securebert":
            return
        state = frame.f_locals
        if not pause_requested(state["folder"], state["epoch"]):
            return
        # The original live trainer writes history immediately before its best-model save.
        best_record = max(state["history"], key=lambda row: row["val_ap"])
        if best_record["epoch"] == state["epoch"]:
            state["model"].save_pretrained(state["folder"] / "checkpoint")
            state["tokenizer"].save_pretrained(state["folder"] / "checkpoint")
        finish_epoch(state)

    module.save = save_and_pause
    module._epoch_pause_installed = True
    for frame in sys._current_frames().values():
        while frame is not None:
            if frame.f_code.co_name == "train_securebert":
                folder = frame.f_locals["folder"]
                save(folder / "pause_hook_installed.json", dict(
                    pid=os.getpid(), epoch=frame.f_locals.get("epoch"),
                    step=frame.f_locals.get("step"), rows=frame.f_locals.get("total"),
                ))
                return
            frame = frame.f_back
    raise RuntimeError("No active SecureBERT training frame found")
