from collections.abc import Callable
from typing import Optional

import torch
from ml4gw.transforms import SpectralDensity
from scipy.signal.windows import hann
from torchmetrics import Metric


class PsdRatio(torch.nn.Module):
    """
    PSD-ratio (+ optional MSE) loss, matching the composite loss of
    the original DeepClean production code
    (`deepclean_prod.criterion.CompositePSDLoss`):

        loss = psd_weight * PSD-ratio + mse_weight * MSE

    where the PSD-ratio term is the band-integrated ratio of the
    Welch PSD of the residual (strain - pred) over the Welch PSD
    of the strain, normalized by the total bandwidth:

        sum_{fl < f < fh} ratio(f) * df / sum(fh - fl)

    Args:
        sample_rate: Sample rate of the timeseries
        fftlength: FFT length in seconds of the Welch PSD estimate
        freq_low: Low edges of the frequency bands
        freq_high: High edges of the frequency bands
        overlap: Overlap of Welch segments in seconds.
            Defaults to `fftlength / 2`.
        asd: If True, use the ratio of ASDs instead of PSDs
        average: How to average Welch segments, "mean" or "median"
        psd_weight: Weight of the PSD-ratio term
        mse_weight: Weight of the MSE term
        reduction: How to reduce the per-sample loss over the batch,
            one of "sum", "mean" or "none"
    """

    def __init__(
        self,
        sample_rate: float,
        fftlength: float,
        freq_low: list[float],
        freq_high: list[float],
        overlap: Optional[float] = None,
        asd: bool = False,
        average: str = "mean",
        psd_weight: float = 1.0,
        mse_weight: float = 0.0,
        reduction: str = "sum",
    ) -> None:
        super().__init__()
        if reduction not in ("sum", "mean", "none"):
            raise ValueError(
                f'reduction must be "sum", "mean" or "none", got {reduction}'
            )
        self.spectral_density = SpectralDensity(
            sample_rate,
            fftlength,
            overlap=overlap,
            average=average,
            fast=True,
        )
        self.asd = asd
        self.sample_rate = sample_rate
        self.psd_weight = psd_weight
        self.mse_weight = mse_weight
        self.reduction = reduction

        # only include frequency bins strictly inside each band
        nperseg = int(fftlength * sample_rate)
        freqs = torch.linspace(0.0, sample_rate / 2, nperseg // 2 + 1)
        mask = torch.zeros_like(freqs, dtype=torch.bool)
        bandwidth = 0.0
        for fl, fh in zip(freq_low, freq_high):
            mask |= (fl < freqs) & (freqs < fh)
            bandwidth += fh - fl
        self.register_buffer("mask", mask)
        self.df = float(freqs[1] - freqs[0])
        self.bandwidth = bandwidth

    def psd_loss(self, pred, strain):
        cleaned = strain - pred
        residual = self.spectral_density(cleaned.double())
        target = self.spectral_density(strain.double())

        ratio = residual / target
        ratio = ratio[:, self.mask]
        if self.asd:
            ratio = ratio**0.5
        return ratio.sum(dim=-1) * self.df / self.bandwidth

    def mse_loss(self, pred, strain):
        return ((strain.double() - pred.double()) ** 2).mean(dim=-1)

    def forward(self, pred, strain):
        if self.mse_weight == 0:
            loss = self.psd_weight * self.psd_loss(pred, strain)
        elif self.psd_weight == 0:
            loss = self.mse_weight * self.mse_loss(pred, strain)
        else:
            loss = self.psd_weight * self.psd_loss(pred, strain)
            loss = loss + self.mse_weight * self.mse_loss(pred, strain)

        if self.reduction == "sum":
            return loss.sum()
        elif self.reduction == "mean":
            return loss.mean()
        return loss


class OnlinePsdRatio(Metric):
    """
    Builds the noise prediction for a full timeseries from the
    predictions on (overlapping) windows, postprocesses it in 1s
    frames and compares it with the raw strain.

    Args:
        stitch:
            How to combine the window predictions into one
            timeseries. "overlap_add" (default) sums all windows
            weighted by a Hann window scaled by 2 * stride / kernel,
            as in the original DeepClean cleaning (dc-prod-clean).
            "edge" keeps from each window only the last stride that
            is at least `edge_pad` away from its right edge, which
            mimics the low-latency online cleaning in projects/clean.
        filter_mode:
            How to postprocess (unscale + bandpass) the stitched noise
            prediction. "whole" (default) filters the full timeseries
            at once, as in the original offline DeepClean cleaning
            (dc-prod-clean); the output covers the whole segment.
            "framed" filters 1s frames padded by `filter_pad` on each
            side, mimicking online cleaning; the first and last frame
            are dropped, so the output starts 1s into the segment.
    """

    def __init__(
        self,
        inference_sampling_rate: float,
        kernel_length: float,
        edge_pad: float,
        filter_pad: float,
        sample_rate: float,
        bandpass: Callable,
        y_scaler: torch.nn.Module,
        stitch: str = "overlap_add",
        filter_mode: str = "whole",
    ) -> None:
        super().__init__()
        if stitch not in ("overlap_add", "edge"):
            raise ValueError(
                f'stitch must be "overlap_add" or "edge", got {stitch}'
            )
        self.stitch = stitch
        if filter_mode not in ("whole", "framed"):
            raise ValueError(
                f'filter_mode must be "whole" or "framed", got {filter_mode}'
            )
        self.filter_mode = filter_mode
        self.stride = int(sample_rate / inference_sampling_rate)
        self.kernel_size = int(kernel_length * sample_rate)
        self.filter_pad = int(filter_pad * sample_rate)
        self.edge_pad = int(edge_pad * sample_rate)
        self.sample_rate = sample_rate

        self.loss_fn = None
        self.bandpass = bandpass
        self.y_scaler = y_scaler

        self.add_state("predictions", default=[])
        self.add_state("strain", default=[])

    def update(self, y, kind):
        if self.loss_fn is None:
            raise ValueError("Must provide loss_fn before calling update")
        getattr(self, kind).append(y)

    def _stitch_edge(self, size):
        # first build our overlapping predictions
        # into a single timeseries of noise predictions
        batch_size = len(self.predictions[0])
        device = self.predictions[0].device
        dtype = self.predictions[0].dtype

        y_pred = torch.zeros(
            (size - self.edge_pad,), device=device, dtype=dtype
        )

        # for each predicted window, only slice out
        # the single stride of new data from it that's
        # sufficiently far from the edge to be considered
        # "safe" and place it in the corresponding position
        # in the full timeseries. We can do this array-style
        # with some fancy indexing. We'll start by building
        # the array of indices we'll grab from the predicted batches
        get_idx = torch.arange(self.stride, device=device)
        # take the last stride of each window that is at least
        # `edge_pad` away from the window's right edge
        offset = self.kernel_size - self.edge_pad - self.stride
        get_idx += offset

        # then turn this into a matrix of indices where
        # each row of predictions will go in the timeseries
        set_idx = get_idx.view(1, -1).repeat(batch_size, 1)
        batch_offset = torch.arange(batch_size, device=device)
        set_idx += batch_offset[:, None] * self.stride

        for i, y in enumerate(self.predictions):
            sidx = set_idx[: len(y)] + i * batch_size * self.stride
            # the last window may be padded past the end of the
            # timeseries, so drop anything that falls outside of it
            keep = sidx < len(y_pred)
            y_pred[sidx[keep]] = y[:, get_idx][keep]

            # for the very first frame, we have no choice
            # but to fill the left side with our predictions.
            # This won't really matter since we don't end up
            # measuring ourselves on this frame, but we'll need
            # it for providing filter padding.
            if not i:
                y_pred[:offset] = y[0, :offset]
        return y_pred

    def _stitch_overlap_add(self, size):
        # overlap-add of all window predictions with a Hann window
        # normalized as in the original DeepClean code
        # (deepclean_prod.signal._parse_window), i.e.
        # hann(kernel) * 2 * stride / kernel
        device = self.predictions[0].device
        dtype = self.predictions[0].dtype
        kernel_size = self.predictions[0].shape[-1]
        window = hann(kernel_size) * 2 * self.stride / kernel_size
        window = torch.tensor(window, device=device, dtype=dtype)

        num_windows = sum([len(y) for y in self.predictions])
        length = max(size, (num_windows - 1) * self.stride + kernel_size)
        y_pred = torch.zeros((length,), device=device, dtype=dtype)

        kernel_idx = torch.arange(kernel_size, device=device)
        start = 0
        for y in self.predictions:
            starts = torch.arange(start, start + len(y), device=device)
            idx = starts[:, None] * self.stride + kernel_idx
            y_pred.index_add_(0, idx.flatten(), (y * window).flatten())
            start += len(y)

        # cut off any padding beyond the end of the timeseries
        return y_pred[:size]

    def clean(self):
        # first build our overlapping predictions
        # into a single timeseries of noise predictions
        size = sum([i.numel() for i in self.strain])
        if self.stitch == "overlap_add":
            y_pred = self._stitch_overlap_add(size)
        else:
            y_pred = self._stitch_edge(size)

        if self.filter_mode == "whole":
            return self._postprocess_whole(y_pred)
        return self._postprocess_framed(y_pred)

    def _postprocess_whole(self, y_pred):
        # offline cleaning as in the original DeepClean code: undo the
        # target scaling and bandpass the full noise prediction at once
        device = y_pred.device
        noise = self.y_scaler(y_pred.double(), reverse=True)
        noise = self.bandpass(noise.cpu().detach().numpy())
        noise = torch.tensor(noise, device=device).reshape(1, -1)

        # raw strain over the same samples (edge stitching does not
        # produce predictions for the last `edge_pad` samples)
        raw = torch.cat(self.strain, dim=0).reshape(1, -1)
        raw = raw[:, : noise.shape[-1]]
        return noise, raw.double()

    def _postprocess_framed(self, y_pred):
        device = y_pred.device

        # now clean the target timeseries in the
        # online fashion, one frame at a time, plus
        # some filter settle-in padding on each side.
        # Ignore the first and last frames to account
        # for this filter settle-in.
        num_frames = int((len(y_pred) - self.filter_pad) // self.sample_rate)
        noise = []
        for i in range(1, num_frames - 1):
            start = int(i * self.sample_rate) - self.filter_pad
            stop = int((i + 1) * self.sample_rate) + self.filter_pad
            noise.append(y_pred[start:stop])

        # postprocess, doing the bandpass filtering back
        # in numpy because torchaudio won't work
        noise = torch.stack(noise).double()
        noise_before_process = noise
        noise = self.y_scaler(noise, reverse=True)
        noise = self.bandpass(noise.cpu().detach().numpy())
        noise = torch.tensor(noise, device=device)

        # slice out the filter padding so that the
        # frames in each row are no longer overlapping,
        # then reshape them to a proper timeseries
        noise = noise[:, self.filter_pad : -self.filter_pad]
        noise = noise.reshape(1, -1)

        # reshape our raw strain into a timeseries
        raw = torch.cat(self.strain, dim=0)[1 : num_frames - 1]
        raw = raw.view(1, -1)
        return noise, raw.double()

    def compute(self, reduce: bool = True):
        noise, raw = self.clean()
        if reduce:
            return self.loss_fn(noise, raw).mean()
        return noise, raw
