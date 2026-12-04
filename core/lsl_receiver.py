import time
import threading
from typing import Optional, Tuple
import numpy as np

try:
    from pylsl import StreamInlet, resolve_streams
    HAS_PYLSL = True
except ImportError:
    HAS_PYLSL = False


class LSLReceiver:
    """
    LSL (Lab Streaming Layer) EEG Stream Receiver.
    Maintains a thread-safe rolling buffer and supports synthetic EEG mock generation.
    """
    def __init__(
        self,
        stream_name: Optional[str] = None,
        channel_count: int = 2,
        channel_indices: Tuple[int, ...] = (4, 5),
        sample_rate: int = 1000,
        buffer_seconds: float = 1.0,
        mock: bool = False,
        mock_paradigm: str = "alpha",
        max_retries: int = 5,
        retry_interval: float = 1.0
    ):
        self.stream_name = stream_name
        self.channel_count = channel_count
        self.channel_indices = channel_indices
        self.sample_rate = sample_rate
        self.buffer_seconds = buffer_seconds
        self.buffer_size = int(sample_rate * buffer_seconds)
        self.mock = mock
        self.mock_paradigm = mock_paradigm.lower()
        self.max_retries = max(1, max_retries)
        self.retry_interval = max(0.5, retry_interval)

        self.buffer = np.zeros((self.channel_count, self.buffer_size), dtype=np.float32)
        self.lock = threading.Lock()
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.inlet: Optional[StreamInlet] = None
        self.samples_collected = 0

        self._initialize()

    @classmethod
    def list_available_streams(cls, wait_time: float = 1.5) -> list:
        """
        Scan the network and return a list of dictionaries describing all discovered LSL streams.
        """
        if not HAS_PYLSL:
            return []
        try:
            streams = resolve_streams(wait_time=wait_time)
            results = []
            for idx, s in enumerate(streams):
                srate = float(s.nominal_srate())
                results.append({
                    "index": idx,
                    "name": s.name(),
                    "type": s.type(),
                    "channel_count": s.channel_count(),
                    "sample_rate": srate,
                    "is_continuous": srate > 0,
                    "source_id": s.source_id(),
                })
            return results
        except Exception:
            return []

    def _initialize(self):
        if self.mock:
            print("[INFO] [LSLReceiver] Starting in [Mock EEG Mode]!")
            self._start_thread(self._mock_worker)
            return

        if not HAS_PYLSL:
            print("[WARN] [LSLReceiver] pylsl is not installed. Switching to [Mock EEG Mode].")
            self.mock = True
            self._start_thread(self._mock_worker)
            return

        print("[INFO] [LSLReceiver] Searching for active continuous LSL EEG streams (excluding 0 Hz marker streams)...")

        target = None
        for attempt in range(1, self.max_retries + 1):
            streams = resolve_streams(wait_time=1.5)

            # Separate continuous signal streams (>0 Hz) from irregular event/marker streams (0 Hz)
            continuous_streams = [s for s in streams if s.nominal_srate() > 0]
            zero_hz_streams = [s for s in streams if s.nominal_srate() <= 0]

            if streams:
                print(f"[INFO] [LSLReceiver] Detected {len(streams)} stream(s) (Continuous EEG: {len(continuous_streams)}, 0Hz Event/Marker: {len(zero_hz_streams)}) [Attempt {attempt}/{self.max_retries}]:")
                for idx, s in enumerate(streams):
                    srate = s.nominal_srate()
                    ch_cnt = s.channel_count()
                    stype = s.type()
                    spec = f"{srate:.1f} Hz, {ch_cnt}ch"
                    if srate > 0:
                        print(f"  [{idx}] [CONTINUOUS] Name: {s.name():<16} | Type: {stype:<8} | Spec: {spec}")
                    else:
                        print(f"  [{idx}] [0Hz MARKER] Name: {s.name():<16} | Type: {stype:<8} | Spec: {spec} (No continuous data, skipped)")

            # Select target from continuous streams (>0 Hz)
            if continuous_streams:
                if self.stream_name:
                    for s in continuous_streams:
                        if self.stream_name.lower() in s.name().lower() or self.stream_name.lower() in s.type().lower():
                            target = s
                            break
                    if target is None:
                        target = continuous_streams[0]
                else:
                    for s in continuous_streams:
                        if s.type().upper() == "EEG" and s.channel_count() >= self.channel_count:
                            target = s
                            break
                    if target is None:
                        for s in continuous_streams:
                            if s.channel_count() >= self.channel_count:
                                target = s
                                break
                    if target is None:
                        target = continuous_streams[0]

                break

            if attempt < self.max_retries:
                if zero_hz_streams:
                    print(f"[WARN] [LSLReceiver] Only 0 Hz marker streams detected so far. EEG streaming may not have started yet. Retrying in {self.retry_interval}s [Attempt {attempt + 1}/{self.max_retries}]...")
                else:
                    print(f"[INFO] [LSLReceiver] No LSL streams detected yet. Retrying in {self.retry_interval}s [Attempt {attempt + 1}/{self.max_retries}]...")
                time.sleep(self.retry_interval)

        if target is None:
            print(f"[WARN] [LSLReceiver] No continuous EEG stream (>0 Hz) found after {self.max_retries} attempts.")
            print("[HINT] Ensure your EEG acquisition software (e.g., Cygnus) has started streaming, or use --mock-eeg.")
            print("[WARN] Automatically switching to [Mock EEG Mode] for offline development.")
            self.mock = True
            self._start_thread(self._mock_worker)
            return

        # Synchronize sample rate with actual hardware stream specifications
        actual_srate = int(round(target.nominal_srate()))
        if actual_srate != self.sample_rate:
            print(f"[INFO] [LSLReceiver] Synchronizing sample rate with hardware stream: {self.sample_rate} Hz -> {actual_srate} Hz")
            self.sample_rate = actual_srate
            self.buffer_size = int(self.sample_rate * self.buffer_seconds)
            self.buffer = np.zeros((self.channel_count, self.buffer_size), dtype=np.float32)

        print(f"[OK] [LSLReceiver] Successfully locked stream: {target.name()} ({target.nominal_srate():.1f} Hz, {target.channel_count()} channels)")
        self.inlet = StreamInlet(target)
        self._start_thread(self._lsl_worker)

    def _start_thread(self, target_func):
        self.running = True
        self.thread = threading.Thread(target=target_func, daemon=True)
        self.thread.start()

    def _lsl_worker(self):
        """Worker thread for streaming LSL data using pull_chunk for zero lag."""
        while self.running:
            try:
                samples, timestamps = self.inlet.pull_chunk(timeout=0.05, max_samples=128)
                if samples:
                    chunk = []
                    for sample in samples:
                        valid_channels = [sample[i] for i in self.channel_indices if i < len(sample)]
                        if len(valid_channels) == self.channel_count:
                            chunk.append(valid_channels)
                        elif len(sample) >= self.channel_count:
                            chunk.append(sample[:self.channel_count])
                        else:
                            chunk.append(sample + [0.0] * (self.channel_count - len(sample)))

                    if chunk:
                        chunk_arr = np.array(chunk).T  # Shape: (channel_count, k)
                        k = chunk_arr.shape[1]
                        with self.lock:
                            if k >= self.buffer_size:
                                self.buffer[:, :] = chunk_arr[:, -self.buffer_size:]
                            else:
                                self.buffer[:, :-k] = self.buffer[:, k:]
                                self.buffer[:, -k:] = chunk_arr
                            self.samples_collected += k
                else:
                    time.sleep(0.005)
            except Exception:
                time.sleep(0.01)

    def _mock_worker(self):
        """
        Synthetic EEG generation worker thread.
        Generates simulated Alpha (eyes open/closed) or SSVEP (visual flicker) paradigms.
        """
        chunk_rate = 20  # 20 updates per second (50ms interval)
        chunk_size = self.sample_rate // chunk_rate
        dt = 1.0 / chunk_rate
        t_global = 0.0

        while self.running:
            t_chunk = t_global + np.arange(chunk_size) / self.sample_rate

            noise = np.random.normal(0, 1.0, size=(self.channel_count, chunk_size))
            signal = np.zeros((self.channel_count, chunk_size))

            if self.mock_paradigm == "ssvep":
                # SSVEP paradigm cycle (12 seconds per full cycle):
                # 0-3s: Stop (noise only)
                # 3-6s: 10 Hz Forward
                # 6-9s: 12 Hz Left
                # 9-12s: 15 Hz Right
                cycle_time = t_chunk % 12.0
                for i in range(chunk_size):
                    ct = cycle_time[i]
                    if 3.0 <= ct < 6.0:
                        signal[:, i] = 7.0 * np.sin(2 * np.pi * 10.0 * t_chunk[i])
                    elif 6.0 <= ct < 9.0:
                        signal[:, i] = 7.0 * np.sin(2 * np.pi * 12.0 * t_chunk[i])
                    elif 9.0 <= ct < 12.0:
                        signal[:, i] = 7.0 * np.sin(2 * np.pi * 15.0 * t_chunk[i])
            else:
                # Alpha paradigm cycle (6 seconds cycle: 3s low Beta, 3s strong 10Hz Alpha)
                cycle_time = t_chunk % 6.0
                is_alpha = (cycle_time >= 3.0)
                for i in range(chunk_size):
                    if is_alpha[i]:
                        signal[:, i] = 8.0 * np.sin(2 * np.pi * 10.0 * t_chunk[i])
                    else:
                        signal[:, i] = 2.0 * np.sin(2 * np.pi * 20.0 * t_chunk[i])

            chunk_data = noise + signal

            with self.lock:
                self.buffer[:, :-chunk_size] = self.buffer[:, chunk_size:]
                self.buffer[:, -chunk_size:] = chunk_data
                self.samples_collected += chunk_size

            t_global += chunk_size / self.sample_rate
            time.sleep(dt)

    def is_ready(self) -> bool:
        """Check if buffer has accumulated enough samples to fill the requested window."""
        return self.samples_collected >= self.buffer_size

    def get_buffer(self) -> np.ndarray:
        """Get thread-safe copy of current buffer (Shape: [Channels, Time], dtype: float32)."""
        with self.lock:
            return self.buffer.copy()

    def get_tensor(self, device: str = "cpu"):
        """
        Get PyTorch Tensor directly suitable for deep learning inference.
        
        Output Shape: (1, channels, time_samples) -> [Batch=1, Channels, Time]
        Data Type: torch.float32 (Native PyTorch single-precision float)
        :param device: Inference device ('cpu' or 'cuda')
        :return: torch.Tensor
        """
        try:
            import torch
            arr = self.get_buffer()
            return torch.from_numpy(arr).unsqueeze(0).to(device)
        except ImportError:
            raise ImportError("[LSLReceiver] PyTorch is not installed. Run 'pip install torch'.")

    def close(self):
        """Stop worker threads and release LSL stream inlet resources."""
        self.running = False
        if self.inlet:
            try:
                self.inlet.close_stream()
            except Exception:
                pass
