# BCI Mind-Controlled Car Lab — Starter Guide

Welcome to the **"BCI Mind-Controlled Car"** in-class lab for the **Brain-Computer Interface** course (offered by the **Brain and Computational Intelligence Laboratory (BCI Lab)**, College of Computer Science, National Yang Ming Chiao Tung University (NYCU), Taiwan)! In this experiment, you will design and implement a real-time EEG signal processing algorithm in **Python 3.13** (compatible with Python 3.11 ~ 3.13) to drive an Arduino robot car using your brainwaves via the **Lab Streaming Layer (LSL)**.

All low-level hardware communication (Bluetooth Serial handshaking and LSL EEG streaming) is already implemented for you inside the `core/` module. Furthermore, the framework includes a **Mock Mode** simulator so you can develop and test your code on your own laptop without needing physical hardware.

---

## Project Structure

```text
.
├── starter_car.py          # Your main entry point: Implement custom_bci_controller() here!
├── manual_test.py          # Pre-lab diagnostic tool: Test Bluetooth car (WASD) & LSL EEG stream
├── core/                   # Low-level hardware & DSP modules (No changes needed)
│   ├── __init__.py         # Exports CarController and LSLReceiver
│   ├── car_serial.py       # Bluetooth/Serial communication with the Arduino car
│   ├── dsp_utils.py        # Ready-to-use DSP helpers (bandpass filter, FFT PSD, band power)
│   └── lsl_receiver.py     # Real-time LSL EEG sliding-window receiver
├── requirements.txt        # Python 3.11~3.13 package dependencies
├── pyproject.toml          # uv project configuration (requires-python >=3.11,<3.14)
└── LICENSE                 # BSD 3-Clause License (BCI Lab, NYCU)
```

---

## Step 1: Environment Setup & Installation

We use **`uv`** for fast and reliable Python environment management (recommended: **Python 3.13**, compatible with Python 3.11 ~ 3.13).

> **OS & Hardware Note**: This Python framework is cross-platform (Windows, Linux, macOS) and works with any LSL-compatible EEG system as well as offline **Mock Mode** (`--mock-car --mock-eeg`). Note that our lab's **Cygnus** EEG acquisition software is **Windows-only** (if you use Linux / macOS, you can develop offline with Mock Mode, use another LSL-compatible EEG stream, or receive the Cygnus LSL stream over the local network from a Windows PC).

### 1. Install `uv`

**Windows (via `winget`)**:
```powershell
winget install --id=Astral-sh.uv -e
```

**Linux / macOS (via `curl` or `wget`)**:
```bash
# Using curl
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or using wget
wget -qO- https://astral.sh/uv/install.sh | sh
```

### 2. Create & Activate Virtual Environment
Run the following commands in the project root directory:
```powershell
# Create a Python 3.13 virtual environment (uv automatically downloads Python 3.13 if needed)
uv venv .venv --python 3.13

# Activate on Windows PowerShell
.venv\Scripts\Activate.ps1

# Activate on Linux / macOS
source .venv/bin/activate
```

### 3. Install Dependencies
```powershell
# Install core dependencies (NumPy, SciPy, PyLSL, PySerial)
uv pip install -r requirements.txt
# Or using uv sync:
uv sync

# (Optional) If your algorithm uses PyTorch, MNE, or Braindecode:
uv sync --extra dl
```

---

## Step 2: Pre-Lab Hardware & Stream Diagnostics (`manual_test.py`)

Before running your BCI algorithm, use `manual_test.py` to verify both your **Bluetooth robot car** and your **LSL EEG stream**:

```powershell
# --- A. One-Shot Full Hardware Check (Car Handshake + EEG Stream) ---
python manual_test.py --check-all

# --- B. Bluetooth Car Port Check & WASD Manual Control ---
python manual_test.py --list-ports          # List all detected Serial COM ports
python manual_test.py --check-auto-port     # Test automatic Bluetooth handshake
python manual_test.py                       # Launch interactive WASD car control (auto-detects port)
python manual_test.py --port COM13          # Launch WASD control on a specific COM port
python manual_test.py --mock-car            # Test WASD control offline without a physical car

# --- C. LSL EEG Stream Discovery & Live Signal Monitor ---
python manual_test.py --list-streams                # List all active LSL streams (>0Hz EEG and 0Hz Markers)
python manual_test.py --test-eeg                    # Live monitor (auto-detects active >0Hz EEG stream)
python manual_test.py --test-eeg --stream Cygnus    # Live monitor (specify a target LSL stream name)
```
* **Keyboard Controls (WASD Mode)**: Hold `W` (Forward), `S` (Backward), `A` (Turn Left), `D` (Turn Right). Release all keys to `STOP`. Press `ESC` or `Q` to quit.

---

## Step 3: Core API Reference

You **do not** need to edit any files inside `core/`. Everything you need is exposed through `LSLReceiver`, `CarController`, and `core.dsp_utils`.

### 1. EEG Stream Receiver (`LSLReceiver`)
```python
from core import LSLReceiver

# Auto-detects the active >0Hz LSL EEG stream by default (stream_name=None)
receiver = LSLReceiver(buffer_seconds=1.0, mock=False)
```

| Method / Property | Return Type & Shape | Description |
| :--- | :--- | :--- |
| `receiver.get_buffer()` | `np.ndarray`<br>Shape `(C, T)`, e.g., `(2, 1000)`<br>`dtype=float32` | Returns a thread-safe copy of the latest sliding window (`C` channels × `T` time samples). Default channels `(4, 5)` correspond to occipital electrodes (`O1`, `O2`). |
| `receiver.get_tensor(device='cpu')` | `torch.Tensor`<br>Shape `(1, C, T)`<br>`dtype=torch.float32` | Returns a `Batch=1` PyTorch tensor ready for deep learning inference (requires `torch`). |
| `receiver.sample_rate` | `int` (Hz) | Hardware sampling rate in Hz (automatically synchronized with the LSL stream, typically `1000` Hz). |
| `receiver.is_ready()` | `bool` | Returns `True` once the rolling buffer has collected a full window of samples. |

### 2. DSP Helper Functions (`core.dsp_utils`)
```python
from core.dsp_utils import design_bandpass_filter, apply_bandpass_filter, compute_psd, get_band_power
```

| Function | Signature | Description |
| :--- | :--- | :--- |
| `design_bandpass_filter` | `design_bandpass_filter(lowcut, highcut, sample_rate, order=4) -> (b, a)` | Designs a Butterworth bandpass filter. |
| `apply_bandpass_filter` | `apply_bandpass_filter(b, a, data) -> np.ndarray` | Applies zero-phase bandpass filtering along the time axis. |
| `compute_psd` | `compute_psd(data, sample_rate, apply_window=True) -> (freq_axis, avg_psd)` | Removes DC offset, applies a Hanning window, and computes normalized single-sided FFT Power Spectral Density. |
| `get_band_power` | `get_band_power(psd, freq_axis, low, high) -> float` | Sums PSD power within `[low, high]` Hz. |

### 3. Robot Car Controller (`CarController`)
```python
from core import CarController

# Auto-detects the Bluetooth COM port via active handshake by default (port=None)
car = CarController(mock=False)
```

| Command String | Action | Description |
| :---: | :--- | :--- |
| `'0'` | **STOP** | Stop all motors (`car.send_command('0')` or `car.stop()`) |
| `'1'` | **FORWARD** | Drive forward (`car.send_command('1')` or `car.forward()`) |
| `'2'` | **BACKWARD** | Drive backward (`car.send_command('2')` or `car.backward()`) |
| `'3'` | **LEFT** | Turn left (`car.send_command('3')` or `car.left()`) |
| `'4'` | **RIGHT** | Turn right (`car.send_command('4')` or `car.right()`) |

---

## Step 4: Implement Your BCI Controller (`starter_car.py`)

Open `starter_car.py` and locate the function `custom_bci_controller(eeg_data: np.ndarray, sample_rate: float) -> str`.

Your task is to analyze the incoming `eeg_data` matrix of shape `(channels, samples)` and return one of the car command strings (`'0'`, `'1'`, `'2'`, `'3'`, or `'4'`).

### Running Your Code

Both `--port` and `--stream` are **automatically detected** by default (the framework automatically handshakes with the Arduino Bluetooth port and locks onto the active `>0 Hz` LSL EEG stream):

```powershell
# 1. Offline Simulation Mode (Test your code without hardware)
python starter_car.py --mock-car --mock-eeg

# 2. Real Hardware Mode (Auto-detects both Bluetooth COM port & LSL EEG stream!)
python starter_car.py

# 3. Real Hardware Mode with optional manual overrides (COM port, stream name, or window length)
python starter_car.py --port COM13 --stream Cygnus --window 1.0
```
#   B C I C a r S t a r t e r  
 