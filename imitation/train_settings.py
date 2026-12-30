"""One walking network for several settings, with a flag that says which one.

python imitation/train_settings.py              # one network with the flag
python imitation/train_settings.py --no-flag    # for comparison: the same data without the flag
python imitation/train_settings.py --only queue # for comparison: a network for one setting

    setting     data                                      from
    queue       py/queue.py with the following model      our rules
    airplane    py/airplane.py with the following model   our rules
    oval        Juelich oval, see people_data.py          real people

The network sees gap, own speed, speed of the person ahead, preferred speed, "am I
first in line" and the flag. The flag is one switch per setting (queue = 1, 0, 0)
and not 1, 2, 3, because 3 is not "more" than 1. The output is the acceleration.
Every setting counts the same, no matter how many examples it has.
evaluate_settings.py compares the networks. Saves settings/policy*.pt.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_following
import train_people
import train_queue
from people_data import load_runs
from scenes.queue_following import MAX_ACCEL
from train_bc import BCPolicy

OUT = HERE / "settings"
SETTINGS = ("queue", "airplane", "oval")
HIDDEN = (64, 64)                # three settings need more room than one (separate: 32, 32)
EXAMPLES = 600_000               # per setting and epoch


def with_first(x):
    """Airplane and oval: nobody is first in a line at a counter."""
    return np.c_[x, np.zeros(len(x), np.float32)]


def load_data():
    """setting -> (states n x 5, accelerations n, how often each example is drawn)"""
    file = OUT / "data.npz"      # collecting takes a while; not in the repository
    if file.exists():
        saved = np.load(file)
        return {s: tuple(saved[f"{s}_{k}"] for k in "xyw") for s in SETTINGS}
    print("Collecting the examples of all settings")
    data = {}
    x, y = train_queue.collect(train_queue.TRAIN_SEEDS, train_queue.DISTURB)
    data["queue"] = x, y, np.ones(len(x), np.float32)

    teacher = train_following.OUT / "teacher_data.npz"
    if not teacher.exists():
        x, y = train_following.collect(train_following.TRAIN_SEEDS, train_following.DISTURB)
        xv, yv = train_following.collect(train_following.VALIDATION_SEEDS, 0.0)
        np.savez_compressed(teacher, x=x, y=y, xv=xv, yv=yv)
    saved = np.load(teacher)
    data["airplane"] = with_first(saved["x"]), saved["y"], np.ones(len(saved["x"]), np.float32)

    # The same examples as in train_people.py: real people, and our rules only
    # for situations that never happen on the oval.
    x, y, w = train_people.examples([run for run in load_runs() if not run["test"]])
    more_x, more_y = train_people.fill_gaps(x)
    data["oval"] = (with_first(torch.cat([x, more_x]).numpy()), torch.cat([y, more_y]).numpy(),
                    torch.cat([w, torch.full((len(more_x),), w.mean().item())]).numpy())
    np.savez(file, **{f"{s}_{k}": v for s in SETTINGS for k, v in zip("xyw", data[s])})
    return data


def flag(setting, n):
    out = np.zeros((n, len(SETTINGS)), np.float32)
    out[:, SETTINGS.index(setting)] = 1
    return out


def load_policy(name, setting):
    """Return a function: states (n, 4 or 5) -> accelerations (n,) for one setting."""
    saved = torch.load(OUT / f"{name}.pt", weights_only=True)
    model = BCPolicy(len(saved["mean"]), 1, saved["hidden"])
    model.load_state_dict(saved["model"])
    model.eval()

    def policy(states):
        states = np.asarray(states, np.float32)
        if states.shape[1] == 4:
            states = with_first(states)
        if saved["flag"]:
            states = np.c_[states, flag(setting, len(states))]
        with torch.no_grad():
            x = (torch.as_tensor(states, dtype=torch.float32) - saved["mean"]) / saved["std"]
            return model(x)[:, 0].numpy() * MAX_ACCEL
    return policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-flag", action="store_true")
    parser.add_argument("--only", choices=SETTINGS)
    parser.add_argument("--size", type=int, help="units per layer")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    data = load_data()
    use_flag = not (args.no_flag or args.only)
    settings = [args.only] if args.only else SETTINGS

    torch.manual_seed(args.seed)
    draw = np.random.default_rng(args.seed)
    parts = []
    for s in settings:
        x, y, w = data[s]
        print(f"{s}: {len(x)} examples")
        x = np.c_[x, flag(s, len(x))] if use_flag else x
        # Divided by the spread, so that every setting counts the same.
        parts.append((torch.tensor(x), torch.tensor(y)[:, None] / MAX_ACCEL,
                      1 / (y.std() / MAX_ACCEL) ** 2, np.cumsum(w / w.sum(dtype=np.float64))))
    sample = torch.cat([p[0][draw.integers(0, len(p[0]), 200_000)] for p in parts])
    mean, std = sample.mean(0), sample.std(0).clamp(min=1e-3)

    hidden = [args.size] * 2 if args.size else [32, 32] if args.only else list(HIDDEN)
    model = BCPolicy(len(mean), 1, hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    batch = 2048
    for epoch in range(1, args.epochs + 1):
        picks = [torch.tensor(np.searchsorted(p[3], draw.random(EXAMPLES)).clip(0, len(p[0]) - 1))
                 for p in parts]
        errors = np.zeros(len(parts))
        for k in range(0, EXAMPLES, batch):
            losses = []
            for (x, y, scale, _), pick in zip(parts, picks):
                i = pick[k:k + batch]
                losses.append(scale * ((model((x[i] - mean) / std) - y[i]) ** 2).mean())
            optimizer.zero_grad()
            sum(losses).backward()
            optimizer.step()
            errors += [loss.item() * len(i) / EXAMPLES for loss in losses]
        scheduler.step()
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch}: explains " + ", ".join(
                f"{s} {100 * (1 - e):.1f}%" for s, e in zip(settings, errors)), flush=True)

    name = f"policy_only_{args.only}" if args.only else "policy_no_flag" if args.no_flag else "policy"
    name += f"_{args.size}units" if args.size else ""
    name += f"_{args.seed}" if args.seed else ""
    torch.save({"model": model.state_dict(), "mean": mean, "std": std, "flag": use_flag,
                "hidden": hidden},
               OUT / f"{name}.pt")
    print("Saved", OUT / f"{name}.pt")


if __name__ == "__main__":
    main()
