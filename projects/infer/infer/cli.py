import os

import torch
from lightning.pytorch.cli import LightningCLI
from lightning.pytorch.cli import ReduceLROnPlateau

from train.data import DeepCleanDataset
from train.model import DeepClean
from utils.logging import configure_logging
from train.cli import AframeCLI
from jsonargparse import ActionConfigFile, ArgumentParser
import glob
import re
from gwpy.timeseries import TimeSeriesDict, TimeSeries

def get_best_checkpoint_path(checkpoint_dir):
    """
    Return the checkpoint that Lightning's ModelCheckpoint callback
    recorded as best (lowest val_loss) during training.

    Checkpoint file names do not contain the metric
    (auto_insert_metric_name=False), so read the callback state stored
    in the most recent checkpoint instead of parsing file names.
    """
    checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "*.ckpt"))
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")

    checkpoints = {
        f: torch.load(f, map_location="cpu", weights_only=False)
        for f in checkpoint_files
    }
    latest = max(checkpoints, key=lambda f: checkpoints[f]["global_step"])
    states = [
        state
        for key, state in checkpoints[latest].get("callbacks", {}).items()
        if key.startswith("ModelCheckpoint")
    ]
    if not states or not states[0].get("best_model_path"):
        raise ValueError(
            f"Checkpoint {latest} does not record a best model path"
        )

    # the stored path is the one used during training, which may
    # point to another machine/directory; resolve it relative to
    # the checkpoint directory we were given
    best = os.path.join(
        checkpoint_dir, os.path.basename(states[0]["best_model_path"])
    )
    if not os.path.exists(best):
        raise FileNotFoundError(
            f"Best checkpoint {best} recorded in {latest} does not exist"
        )
    return best

def find_training_run(path):
    """
    Return the directory of the training run that holds the
    checkpoints/ directory and the X/y scalers.

    Training writes these into the logger's log_dir, i.e.
    <save_dir>/lightning_logs/version_<N>. Accept either that directory
    itself or the save_dir; in the latter case use the most recent
    version that contains a complete training run (inference adds
    version directories with only a config.yaml to the same save_dir).
    """

    def is_run(d):
        return os.path.isdir(os.path.join(d, "checkpoints")) and all(
            os.path.exists(os.path.join(d, f"{i}_scaler.pt")) for i in "Xy"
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
            f"No training run (checkpoints/ and X/y scalers) found in {path} "
            f"or {os.path.join(path, 'lightning_logs', 'version_*')}"
        )
    return runs[-1]


def get_file_info(filename):
    f = filename.split('/')[-1]
    prefix = f.split('-')[0]
    start = f.split('-')[1]
    duration = f.split('-')[2].replace('.hdf5', '')
    return prefix, start, duration

def main(args=None):

    cli = AframeCLI(
        model_class=DeepClean,
        datamodule_class=DeepCleanDataset,
        seed_everything_default=101588,
        run=False,
        parser_kwargs={"default_env": True},
        save_config_kwargs={"overwrite": True},
        args=args,
    )

    # recover model from checkpoint
    path = find_training_run(cli.trainer.logger.save_dir)
    best_ckpt = get_best_checkpoint_path(os.path.join(path, "checkpoints"))
    weights = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    cli.model.load_state_dict(weights["state_dict"])
    # initilize scaler
    for i in ["X", "y"]:
        name = f"{i}_scaler"
        module = getattr(cli.datamodule, name)
        values = torch.load(os.path.join(path, f"{name}.pt"))
        module.load_state_dict(values)

    # run predictions
    cli.trainer.predict(cli.model, datamodule=cli.datamodule)
    # combine predictions to one strain
    noise, raw = cli.model.metric.compute(reduce=False)
    clean = (raw - noise).detach().numpy()[0,:]
    raw = raw.detach().numpy()[0,:]

    # TODO: save noise and raw output in new frame file
    prefix, start, duration = get_file_info(cli.datamodule.hparams.fname)
    strain = cli.datamodule.hparams.channels[0]

    # the predict split starts `start_offset` seconds into the file;
    # with framed filtering the first 1s frame is dropped as well
    metric = cli.model.metric
    t0 = float(start) + cli.datamodule.hparams.start_offset
    if metric.filter_mode == "framed":
        t0 += 1

    ts_dict = TimeSeriesDict()
    ts_dict[strain] = TimeSeries(data=raw, t0=t0, sample_rate=cli.model.metric.sample_rate,
                channel=strain, unit='seconds')
    ts_dict[strain + "_DC"] = TimeSeries(data=clean, t0=t0, sample_rate=cli.model.metric.sample_rate,
                channel=strain+"_DC", unit='seconds')

    fname = "{}-{}-{}.gwf".format(
            prefix, int(start), int(duration)
        )
    fname = os.path.join(cli.config["output_dir"], fname)
    ts_dict.write(fname, format="gwf")

if __name__ == "__main__":
    main()
