import os

import law
import luigi

from deepclean.base import DeepCleanTask


class OnlineClean(DeepCleanTask):
    """
    Online cleaning (projects/clean): clean a live stream of 1 s strain
    and witness frames, one frame at a time, with a trained model.

    The task runs until it is stopped unless `max_frames` is set; in
    that case it stops after `max_frames` cleaned frames and marks
    itself complete.
    """

    train_dir = luigi.Parameter(
        description="Training run directory (lightning_logs/version_N) "
        "or the training output directory"
    )
    hoft_dir = luigi.Parameter(description="Directory of the strain frames")
    witness_dir = luigi.Parameter(
        description="Directory of the witness frames"
    )
    output_dir = luigi.Parameter(
        description="Directory for the cleaned frames and logs"
    )
    sample_rate = luigi.FloatParameter(
        default=4096, description="Sample rate the model was trained at"
    )
    device = luigi.Parameter(default="cuda")
    batch_size = luigi.IntParameter(default=32)
    max_frames = luigi.IntParameter(
        default=0,
        description="Stop after this many frames (0: run until stopped)",
    )

    @property
    def python(self) -> str:
        return "/opt/env/bin/python"

    def output(self):
        return law.LocalFileTarget(
            os.path.join(self.output_dir, "online-clean.done")
        )

    @property
    def command(self) -> list[str]:
        return [
            self.python,
            "/opt/deepclean/projects/clean/clean",
            "--train-dir",
            self.train_dir,
            "--hoft-dir",
            self.hoft_dir,
            "--witness-dir",
            self.witness_dir,
            "--outdir",
            self.output_dir,
            "--sample-rate",
            str(self.sample_rate),
            "--device",
            self.device,
            "--batch-size",
            str(self.batch_size),
            "--max-frames",
            str(self.max_frames),
        ]

    def run(self):
        super().run()
        # only reached when the cleaning stops by itself (max_frames > 0)
        self.output().touch()
