import argparse
import glob
import os
import re

import torch
import yaml

from clean.data import DeepCleanInferenceDataset
from clean.infer import OnlineInference
from clean.model import InferenceModel

# options that can be given in the YAML config and/or on the command
# line (command-line values take precedence)
OPTIONS = {
    "train_dir": (str, None, "Training run directory (containing model.pt, "
                  "config.yaml and the scalers) or the training output "
                  "directory containing lightning_logs/version_*"),
    "hoft_dir": (str, None, "Directory of the 1 s strain frames"),
    "witness_dir": (str, None, "Directory of the 1 s witness frames"),
    "outdir": (str, None, "Directory for the cleaned frames and logs"),
    "sample_rate": (float, None, "Sample rate the model was trained at"),
    "device": (str, "cuda", "Device to run the model on"),
    "batch_size": (int, 32, "Number of windows per inference batch"),
    "max_frames": (int, 0, "Stop after this many cleaned frames "
                   "(0: run until stopped)"),
}


def parse_arguments(args=None):
    parser = argparse.ArgumentParser(
        description="Run DeepClean online cleaning on a stream of frames."
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="YAML file with any of the options below",
    )
    for name, (type_, _, help_) in OPTIONS.items():
        flag = "--" + name.replace("_", "-")
        parser.add_argument(flag, dest=name, type=type_, default=None,
                            help=help_)
    args = parser.parse_args(args)

    config = {}
    if args.config is not None:
        with open(args.config, "r") as file:
            config = yaml.safe_load(file) or {}

    options = {}
    for name, (type_, default, _) in OPTIONS.items():
        value = getattr(args, name)
        if value is None:
            value = config.get(name, default)
        if value is None:
            parser.error(f"--{name.replace('_', '-')} is required "
                         "(on the command line or in --config)")
        options[name] = type_(value)
    return options


def find_training_run(path):
    """
    Accept either a training run directory (lightning_logs/version_N,
    containing model.pt and config.yaml) or the training output
    directory; in the latter case use the most recent complete run.
    """

    def is_run(d):
        return all(
            os.path.exists(os.path.join(d, f))
            for f in ["model.pt", "config.yaml", "X_scaler.pt", "y_scaler.pt"]
        )

    if is_run(path):
        return path

    def version(d):
        match = re.search(r"version_(\d+)$", d)
        return int(match.group(1)) if match else -1

    versions = glob.glob(os.path.join(path, "lightning_logs", "version_*"))
    runs = sorted(filter(is_run, versions), key=version)
    if not runs:
        raise FileNotFoundError(
            f"No training run (model.pt, config.yaml, scalers) found in "
            f"{path} or {os.path.join(path, 'lightning_logs', 'version_*')}"
        )
    return runs[-1]


def main(args=None):
    options = parse_arguments(args)
    train_dir = find_training_run(options["train_dir"])

    model = InferenceModel(
        train_dir, options["sample_rate"], options["device"]
    )
    inference_dataset = DeepCleanInferenceDataset(
        hoft_dir=options["hoft_dir"],
        witness_dir=options["witness_dir"],
        model=model,
        batch_size=options["batch_size"],
        device=options["device"],
    )
    online_inference = OnlineInference(
        dataset=inference_dataset,
        model=model,
        outdir=options["outdir"],
        device=options["device"],
    )

    # clean one frame per iteration; max_frames == 0 runs until stopped
    num_frames = 0
    with torch.no_grad():
        while not options["max_frames"] or num_frames < options["max_frames"]:
            online_inference.predict_and_write()
            num_frames += 1
            if num_frames == options["max_frames"]:
                break
            online_inference.dataset.update()


if __name__ == "__main__":
    main()
