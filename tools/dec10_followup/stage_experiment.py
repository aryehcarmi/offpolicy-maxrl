"""Materialize the archived launch-source layout and its public scientific inputs."""

import argparse
import re
import shutil
from pathlib import Path


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[1] / "results/lag-window-dec10-exploratory/references"


def stage(destination, references=REFERENCES, *, primary="acarmi",
          secondary="aryehcarmi", secondary_profile="profile-secondary"):
    bindings = {"acarmi": primary, "aryehcarmi": secondary,
                "profile-secondary": secondary_profile}
    if primary == secondary or not all(re.fullmatch(r"[a-zA-Z0-9_-]+", v) for v in bindings.values()):
        raise ValueError("Use distinct workspace names and alphanumeric, hyphen or underscore aliases.")
    # The GPU image builders expect these at their original relative paths. The
    # canonical files live with the public result data, including the frozen panels.
    resources = {
        "sorting/calibration.json": references / "sorting-calibration.json",
        "sorting/control-reference.json": references / "sorting-control-reference.json",
        "sorting/untouched-panel.json": references / "sorting-untouched-panel.json",
    }
    countdown = references / "countdown"
    for relative in ("original-test.json", "untouched-panel.json"):
        resources[f"replay/reference/{relative}"] = countdown / relative
    for seed in range(101, 106):
        for name in ("baseline.json", "reference.json"):
            resources[f"replay/reference/{seed}/{name}"] = countdown / str(seed) / name
    for src in resources.values():
        if not src.is_file():
            raise FileNotFoundError(src)
    shutil.copytree(HERE / "experiment", destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if any(k != v for k, v in bindings.items()):
        aliases = re.compile("|".join(map(re.escape, bindings)))
        for src in destination.rglob("*"):
            if src.suffix in (".py", ".json"):
                original = src.read_text()
                bound = aliases.sub(lambda m: bindings[m.group()], original)
                if original != bound:
                    src.write_text(bound)
    for relative, src in resources.items():
        dst = destination / relative
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, dst)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path, help="A new directory for the original code/ tree.")
    cli.add_argument("--references", type=Path, default=REFERENCES)
    cli.add_argument("--primary", default="acarmi", help="Primary workspace and its matching profile alias.")
    cli.add_argument("--secondary", default="aryehcarmi", help="Secondary workspace.")
    cli.add_argument("--secondary-profile", default="profile-secondary", help="Profile alias for the secondary workspace.")
    args = cli.parse_args()
    stage(args.destination, args.references, primary=args.primary,
          secondary=args.secondary, secondary_profile=args.secondary_profile)
