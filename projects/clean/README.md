## Online cleaning

Cleans a live stream of 1 s strain and witness frames, one frame at a
time, with a model trained by [`projects/train`](../train). For each
new frame, the most recent frames are kept in a rolling buffer
(resampled to the training sample rate), the model predicts the noise
in overlapping windows, and the target second is bandpassed and
subtracted from the raw strain. Window length, inference rate,
`edge_pad` and `filter_pad` are read from the training run's
`config.yaml`.

The recommended way to run it is the `OnlineClean` luigi task, see the
[main README](../../README.md#online-cleaning).

### Running without luigi
Initialize the submodules and install the project with
[poetry](https://python-poetry.org/docs/):

```bash
git submodule update --init --recursive
cd projects/clean
poetry install
```

Then run the cleaning, either with all options on the command line

```bash
export CUDA_VISIBLE_DEVICES=0
poetry run python clean \
    --train-dir $RESULTS_DIR/my-first-run \
    --hoft-dir /path/to/llhoft/H1 \
    --witness-dir /path/to/lldetchar/H1 \
    --outdir $RESULTS_DIR/online \
    --sample-rate 4096
```

or with a YAML file holding the same options (`train_dir`,
`hoft_dir`, `witness_dir`, `outdir`, `sample_rate`, `device`,
`batch_size`, `max_frames`), see [`config_clean.yaml`](./config_clean.yaml);
options given on the command line override the file:

```bash
poetry run python clean --config config_clean.yaml --max-frames 100
```

`--max-frames N` stops after `N` cleaned frames; by default the
cleaning runs until it is stopped. Run `poetry run python clean --help`
for all options.
