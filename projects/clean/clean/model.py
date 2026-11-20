import math
import os

import yaml
import torch
from ml4gw.transforms import ChannelWiseScaler
from utils.filt import BandpassFilter


class InferenceModel:
    def __init__(self, train_dir, sample_rate, device='cpu'):
        self.device = device
        
        # Load configuration from YAML
        with open(os.path.join(train_dir, "config.yaml"), 'r') as file:
            train_config = yaml.safe_load(file)
        
        num_witnesses = len(train_config['data']['channels']) - 1

        # windowing and postprocessing settings used during training
        data_config = train_config['data']
        metric_config = train_config['model']['metric']['init_args']
        self.kernel_length = float(data_config['kernel_length'])
        self.inference_sampling_rate = float(
            data_config['inference_sampling_rate']
        )
        self.edge_pad = float(metric_config['edge_pad'])
        self.filter_pad = float(metric_config['filter_pad'])
        self.freq_low   = train_config['data']['freq_low']
        self.freq_high  = train_config['data']['freq_high']
        filt_order = int(train_config['data']['filt_order'])
        self.sample_rate = sample_rate

        # Load model
        self.model = torch.jit.load(os.path.join(train_dir, "model.pt")).to(device)
        
        # Load scalers
        self.y_scaler = ChannelWiseScaler()
        self.y_scaler.load_state_dict(torch.load(os.path.join(train_dir, "y_scaler.pt")))
        
        self.X_scaler = ChannelWiseScaler(num_witnesses)
        self.X_scaler.load_state_dict(torch.load(os.path.join(train_dir, "X_scaler.pt")))
        
        # Initialize bandpass filter
        self.bandpass = BandpassFilter(self.freq_low, self.freq_high, sample_rate, filt_order)
        
        self._set_geometry()

        # Set channels 
        channels = train_config['data']['channels']
        # temporary fix for saleem's purpose
        # channels[0] = 'H1:GDS-CALIB_STRAIN_CLEAN'
        self.channels = channels

    def _set_geometry(self):
        """
        Derive the layout of the rolling data buffer from the training
        settings (all sizes in samples):

        - windows of `kernel_size` start every `stride` samples in the
          buffer; from each window only the `stride` samples ending
          `edge_pad` before its right edge are kept (`offset` is the
          position of these samples inside the window)
        - the target second starts at `target_start`, which leaves
          enough history for `filter_pad` plus the window offset
        - the buffer extends `filter_pad + edge_pad` (rounded up to
          whole seconds) past the target second
        """
        fs = int(self.sample_rate)
        self.kernel_size = int(self.kernel_length * fs)
        self.stride = int(fs / self.inference_sampling_rate)
        self.edge_pad_size = int(self.edge_pad * fs)
        self.filter_pad_size = int(self.filter_pad * fs)

        if fs % self.stride:
            raise ValueError(
                "Online cleaning needs an inference stride that divides "
                f"1 s, got {self.stride} samples at {fs} Hz"
            )
        self.offset = self.kernel_size - self.edge_pad_size - self.stride
        if self.offset < 0:
            raise ValueError(
                "edge_pad + stride must not exceed the kernel length"
            )

        history = math.ceil((self.filter_pad_size + self.offset) / fs)
        future = math.ceil((self.filter_pad_size + self.edge_pad_size) / fs)
        self.target_start = history * fs
        self.future_duration = future
        self.buffer_duration = history + 1 + future
