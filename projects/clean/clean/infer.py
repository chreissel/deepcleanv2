import os
import torch # type: ignore
from gwpy.timeseries import TimeSeries, TimeSeriesDict # type: ignore
import logging
import numpy as np # type: ignore
from datetime import datetime

#from train.model import DeepClean
#from train.architectures import Autoencoder
#from train.metrics import OnlinePsdRatio
#from ml4gw.transforms import ChannelWiseScaler
#from utils.filt import BandpassFilter
#from clean.data import DeepCleanInferenceDataset


class OnlineInference:
    """
    The top-level inference class
        - uses frame directories, pre-loaded models, 
        and output directories as inputs
        
        - get pre-processed data to feed to the model
        - produces predictions 
        - postprocess the prediction
        - writes the cleaned frames   
    """

    def __init__(self, dataset, model, outdir, device):
        self.__logger = logging.getLogger("DeepClean Online Inference")
        self.model = model
        self.device = device
        self.dataset = dataset
        self.outdir = outdir
        self.logdir = os.path.join(self.outdir, "logs")
        # pads as used during training (in samples)
        self.edge_pad = self.model.edge_pad_size
        self.filter_pad = self.model.filter_pad_size
        self.current_log_file = None
        self.current_date = None

        if not os.path.exists(outdir):
            os.makedirs(self.outdir)
        if not os.path.exists(self.logdir):
            os.makedirs(self.logdir)
        
    def predict(self):
        # Making 1 batch of prediction.
        # witness = next(iter(self.dataset.X_inference))
        # self.pred = self.model.model(witness.to(self.device))
        self.pred = [
            self.model.model(X) \
            for X in iter(self.dataset.X_inference)
        ]

        # Aggregating prediction to y_pred.
        sample_rate = int(self.model.sample_rate)
        size = len(self.dataset.y_inference.X)
        stride = self.model.stride
        batch_size = len(self.pred[0])
        edge_pad = self.edge_pad
        filter_pad = self.filter_pad
        device = self.device
        dtype = self.dataset.y_inference.X.dtype
        self.y_pred = torch.zeros(
            (size - edge_pad),
            device=device,
            dtype=dtype,
        )
        
        # keep from each window the last stride that is at least
        # `edge_pad` away from its right edge
        get_idx = torch.arange(stride, device=device)
        get_idx += self.model.offset
        set_idx = get_idx.view(1, -1).repeat(batch_size, 1)
        batch_offset = torch.arange(batch_size, device=device)
        set_idx += batch_offset[:, None] * stride
        for i, y in enumerate(self.pred):
            sidx = set_idx[:len(y)]
            self.y_pred[sidx + i*batch_size*stride] = y[:, get_idx]

        # the target second plus `filter_pad` on each side; the
        # buffer layout guarantees these samples are all predicted
        target = self.model.target_start
        self.start = target - filter_pad
        self.stop = target + sample_rate + filter_pad
        self.noise = self.y_pred[self.start:self.stop]

        return self.noise

    def postprocess(self):
        """
            Performs reverse scaling and bandpass of the noise prediction
        """
        self.noise = self.model.y_scaler(self.noise.double().cpu(), reverse=True)
        self.noise = self.model.bandpass(self.noise.detach().numpy())
        self.noise = torch.tensor(self.noise, device=self.device).flatten()
        self.noise = self.noise[self.filter_pad:-self.filter_pad].double()
        
        self.raw   = self.dataset.y_inference.X.to(self.device).flatten()
        self.raw   = self.raw[self.start + self.filter_pad:self.stop - self.filter_pad]
        self.raw   = self.raw.double() 

        self.cleaned = self.raw - self.noise

        self.set_fname()

        self.ts = self.make_gwpy_TimeSeries(
                data = self.cleaned, 
                channel = self.dataset.strain_channel+"_DC")
        
        self.ts_raw   = self.make_gwpy_TimeSeries(
                 data = self.raw, 
                 channel = self.dataset.strain_channel)
        
        self.ts_noise   = self.make_gwpy_TimeSeries(
                data = self.noise, 
                channel = self.dataset.strain_channel+"_pred")

        return self.ts_noise, self.ts_raw, self.ts

    def compute_asdr(self):
        asd_cleaned  = self.ts.asd(fftlength=1,overlap=0.0,method='median')
        asd_raw      = self.ts_raw.asd(fftlength=1,overlap=0.0,method='median')
        # freq_low/freq_high are lists of bands (from the training
        # config), so select the frequencies inside any of them
        freqs = asd_raw.frequencies.value
        inband = np.zeros(len(freqs), dtype=bool)
        for low, high in zip(self.model.freq_low, self.model.freq_high):
            inband |= (freqs >= low) & (freqs <= high)
        asd_ratio = asd_cleaned.value[inband] / asd_raw.value[inband]
        self.mean_asd_ratio = np.mean(asd_ratio)
        self.max_asd_ratio = max(asd_ratio)

        
    def write_logs(self):
        self.compute_asdr()
        
        current_date = datetime.utcnow().strftime('%Y-%m-%d')
        
        if current_date != self.current_date:
            if self.current_log_file:
                self.current_log_file.close()
                
            log_filename = os.path.join(self.logdir, f"asdr_{current_date}.log")
            self.current_log_file = open(log_filename, 'a')
            self.current_date = current_date
        
        log_entry = f"{self.output_t0}, {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} - Mean ASDR: {self.mean_asd_ratio}, Max ASDR: {self.max_asd_ratio}\n"
        self.current_log_file.write(log_entry)
        self.current_log_file.flush()

    def set_fname(self):
        # dataset.t0 is the second-to-last frame in the buffer; the
        # target second lies `future_duration` seconds before the
        # most recent frame
        self.output_t0 = self.dataset.t0 + 1 - self.model.future_duration
        self.fname = f"{self.dataset.prefix}-{int(self.output_t0)}-{int(self.dataset.duration)}.gwf"
        self.outfile_path = os.path.join(self.outdir, self.fname)

    def make_gwpy_TimeSeries(self, data, channel):
        data = np.array(data.cpu().numpy(), dtype=np.float64)
        ts = TimeSeries(data=data, t0=self.output_t0, sample_rate=self.model.sample_rate,
                channel=channel, unit='seconds') 
        return ts 
        

    def write(self):
        
        # Create a TimeSeriesDict and add the TimeSeries objects to it
        ts_dict = TimeSeriesDict()
        ts_dict[self.dataset.strain_channel+"_DC"] = self.ts

        # Write the TimeSeriesDict to a file
        ts_dict.write(self.outfile_path)
        
        self.__logger.info(f"Data written to file: {self.outfile_path}")
        print(f"Writing cleaned frame {self.outfile_path}")
        
        
    def predict_and_write(self):
        self.predict()
        self.postprocess()
        self.write()
        self.write_logs()
