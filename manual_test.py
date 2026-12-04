"""
====================================================================
Manual Control & Hardware Diagnostic Tool (manual_test.py)
====================================================================
Description:
  Unified pre-lab diagnostic and manual testing utility for both:
    1. Bluetooth / Serial Robot Car (Port listing, auto-handshake check, WASD drive)
    2. LSL EEG Headset Stream (Stream discovery, 0Hz filtering check, live signal monitor)

Key Controls (Default WASD Car Control Mode):
  - W : Forward (1)
  - S : Backward (2)
  - A : Left turn (3)
  - D : Right turn (4)
  - I / K : Linear speed up (5) / slow down (6)
  - O / L : Turn speed up (7) / slow down (8)
  - Release all keys : Stop (0)
  - ESC / Q : Quit

Usage Examples:
  # --- 1. Full Pre-Lab Hardware Check (Car + EEG) ---
  python manual_test.py --check-all

  # --- 2. Bluetooth / Serial Car Diagnostics & WASD Control ---
  python manual_test.py --list-ports
  python manual_test.py --check-auto-port
  python manual_test.py                       # Interactive WASD control (auto-detects port)
  python manual_test.py --port COM13          # Interactive WASD control (explicit port)
  python manual_test.py --mock-car            # Interactive WASD control (simulated car)

  # --- 3. LSL EEG Stream Diagnostics & Live Signal Monitor ---
  python manual_test.py --list-streams
  python manual_test.py --test-eeg                     # Live EEG monitor (auto-detects >0Hz stream)
  python manual_test.py --test-eeg --stream Cygnus     # Live EEG monitor (specify stream name)
====================================================================
"""

import argparse
import time
import numpy as np

from core import CarController, LSLReceiver
from core.car_serial import HAS_SERIAL
from core.lsl_receiver import HAS_PYLSL
from core.dsp_utils import compute_psd, get_band_power

try:
    import keyboard
    HAS_KEYBOARD = True
except ImportError:
    HAS_KEYBOARD = False


def cmd_list_ports():
    """List all detected serial COM ports with Bluetooth heuristic scores."""
    print("\n--- [Serial / Bluetooth COM Port Scan] ---")
    if not HAS_SERIAL:
        print("[FAIL] pyserial is not installed. Please run: uv pip install -r requirements.txt")
        return False

    ports = CarController.list_available_ports()
    if not ports:
        print("[WARN] No available COM ports currently detected.")
        return False

    print(f"[OK] Detected {len(ports)} available COM port(s):")
    for port_info in CarController.get_auto_port_candidates():
        score = CarController.score_port(port_info)
        detail = CarController.describe_port(port_info)
        print(f"  - Score={score:3d} | {detail}")
    return True


def cmd_check_auto_port(mock_car: bool = False):
    """Test automatic Bluetooth COM port handshake detection."""
    print("\n--- [Bluetooth Car Auto-Handshake Check] ---")
    if mock_car:
        print("[INFO] --mock-car mode does not test physical COM auto-connection.")
        print("[HINT] Run without --mock-car: python manual_test.py --check-auto-port")
        return False

    if not HAS_SERIAL:
        print("[FAIL] pyserial is not installed. Please run: uv pip install -r requirements.txt")
        return False

    candidates = CarController.get_auto_port_candidates()
    print(f"[INFO] Detected {len(candidates)} candidate COM port(s) prior to connection:")
    for port_info in candidates:
        score = CarController.score_port(port_info)
        detail = CarController.describe_port(port_info)
        print(f"  - Score={score:3d} | {detail}")

    car = CarController(port=None, mock=False)
    try:
        if car.mock or car.ser is None or not car.ser.is_open:
            print("[FAIL] Auto-detection did not succeed; switched to mock mode or failed to open port.")
            return False

        if car.handshake_verified:
            print(f"[OK] Auto-detection & handshake successful: Locked onto {car.port}")
            print("[INFO] Sent STOP command '0' for safety verification.")
            car.stop()
            return True
        else:
            print(f"[WARN] Opened fallback port {car.port}, but NO handshake echo was received after {car.retries} retry rounds.")
            print("[HINT] Ensure the robot car power switch is ON and Bluetooth module is paired.")
            return False
    finally:
        car.close()


def cmd_list_streams():
    """Scan and list all LSL streams on the network."""
    print("\n--- [LSL Stream Network Scan] ---")
    if not HAS_PYLSL:
        print("[FAIL] pylsl is not installed. Please run: uv pip install -r requirements.txt")
        return False

    print("[INFO] Scanning for LSL streams on the local network (waiting 1.5s)...")
    streams = LSLReceiver.list_available_streams(wait_time=1.5)
    if not streams:
        print("[WARN] No active LSL streams detected.")
        print("[HINT] Ensure your EEG acquisition software (e.g., Cygnus) has started LSL streaming.")
        return False

    cont_count = sum(1 for s in streams if s["is_continuous"])
    zero_count = len(streams) - cont_count
    print(f"[OK] Found {len(streams)} stream(s) (Continuous >0Hz: {cont_count}, 0Hz Event/Marker: {zero_count}):")
    for s in streams:
        tag = "[CONTINUOUS]" if s["is_continuous"] else "[0Hz MARKER]"
        note = "" if s["is_continuous"] else " (Skipped by LSLReceiver)"
        print(
            f"  [{s['index']}] {tag:<12} | Name: {s['name']:<16} | "
            f"Type: {s['type']:<8} | {s['sample_rate']:6.1f} Hz | {s['channel_count']} ch{note}"
        )
    return cont_count > 0


def cmd_test_eeg(stream_name=None, window: float = 1.0, mock_eeg: bool = False, duration: float = 0.0):
    """Connect to the LSL EEG stream and display real-time signal diagnostics."""
    print("\n--- [Live LSL EEG Stream & Signal Quality Monitor] ---")
    receiver = LSLReceiver(
        stream_name=stream_name,
        channel_count=2,
        channel_indices=(4, 5),
        sample_rate=1000,
        buffer_seconds=window,
        mock=mock_eeg,
    )

    try:
        if not mock_eeg and receiver.mock:
            print("[FAIL] Could not connect to a physical LSL EEG stream (receiver fell back to mock mode).")
            print("[HINT] Verify your EEG headset software is streaming, or run 'python manual_test.py --list-streams'.")
            return False

        print(f"[INFO] Waiting for {window:.1f}s EEG buffer ({receiver.buffer_size} samples @ {receiver.sample_rate} Hz)...")
        wait_start = time.time()
        while not receiver.is_ready():
            if time.time() - wait_start > 5.0:
                print("[FAIL] Timed out waiting for EEG samples. Stream may not be transmitting data.")
                return False
            time.sleep(0.1)

        print("[OK] EEG buffer ready! Streaming live metrics (Press Ctrl+C to stop):\n")
        start_t = time.time()
        while True:
            eeg_data = receiver.get_buffer()
            ch_stds = np.std(eeg_data, axis=1)
            ch_ptp = np.ptp(eeg_data, axis=1)

            freqs, psd = compute_psd(eeg_data, receiver.sample_rate, apply_window=True)
            alpha_p = get_band_power(psd, freqs, 8.0, 13.0)
            beta_p = get_band_power(psd, freqs, 13.0, 30.0)
            ratio = alpha_p / (beta_p + 1e-6)

            if np.all(ch_stds < 1e-4):
                status = "[WARN: FLAT/ZERO SIGNAL]"
            elif np.any(ch_stds > 5000.0):
                status = "[WARN: HIGH NOISE/SATURATION]"
            else:
                status = "[OK: SIGNAL ACTIVE]"

            print(
                f"{status:<28} | "
                f"Ch4(O1) std={ch_stds[0]:6.2f}, ptp={ch_ptp[0]:6.2f} | "
                f"Ch5(O2) std={ch_stds[1]:6.2f}, ptp={ch_ptp[1]:6.2f} | "
                f"Alpha={alpha_p:6.2f}, Beta={beta_p:6.2f}, Ratio={ratio:5.2f}"
            )

            if duration > 0 and (time.time() - start_t) >= duration:
                return np.all(ch_stds >= 1e-4)

            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[INFO] Stopped live EEG monitor.")
        return True
    finally:
        receiver.close()


def main():
    parser = argparse.ArgumentParser(description="Manual Control & Hardware Diagnostic Tool for BCI Car Lab")
    # Car arguments
    parser.add_argument("--port", type=str, default=None, help="Car serial port (e.g., COM13)")
    parser.add_argument("--list-ports", action="store_true", help="List detected available COM ports and exit")
    parser.add_argument("--check-auto-port", action="store_true", help="Verify automatic Bluetooth handshake and exit")
    parser.add_argument("--mock-car", action="store_true", help="Enable simulated car mode")
    # EEG arguments
    parser.add_argument("--stream", type=str, default=None, help="LSL stream name keyword (e.g., Cygnus)")
    parser.add_argument("--window", type=float, default=1.0, help="EEG window length in seconds for --test-eeg (default: 1.0)")
    parser.add_argument("--list-streams", action="store_true", help="Scan and list all LSL streams on the network and exit")
    parser.add_argument(
        "--test-eeg",
        nargs="?",
        const="",
        default=None,
        metavar="STREAM",
        help="Monitor live LSL EEG signal quality (auto-detects by default, or specify stream via --test-eeg Cygnus / --stream Cygnus)",
    )
    parser.add_argument("--mock-eeg", action="store_true", help="Use synthetic EEG generator (for offline script testing)")
    # Combined diagnostic
    parser.add_argument("--check-all", action="store_true", help="Run both Bluetooth car handshake check and LSL EEG stream check")
    args = parser.parse_args()

    print("=" * 68)
    print(">> BCI Lab Hardware Diagnostic & Manual Control Tool (manual_test.py)")
    print("=" * 68)

    if args.check_all:
        car_ok = cmd_check_auto_port(mock_car=args.mock_car)
        stream_ok = cmd_list_streams()
        if stream_ok or args.mock_eeg:
            eeg_ok = cmd_test_eeg(stream_name=args.stream, window=args.window, mock_eeg=args.mock_eeg, duration=2.0)
        else:
            eeg_ok = False
        print("\n" + "=" * 68)
        print(f">> Summary: Bluetooth Car = {'PASS' if car_ok else 'FAIL/MOCK'} | LSL EEG Stream = {'PASS' if eeg_ok else 'FAIL'}")
        print("=" * 68)
        return

    if args.list_ports:
        cmd_list_ports()
        return

    if args.check_auto_port:
        cmd_check_auto_port(mock_car=args.mock_car)
        return

    if args.list_streams:
        cmd_list_streams()
        return

    if args.test_eeg is not None:
        target_stream = args.stream if args.stream else (args.test_eeg if args.test_eeg != "" else None)
        cmd_test_eeg(stream_name=target_stream, window=args.window, mock_eeg=args.mock_eeg)
        return

    # Default mode: Interactive WASD Car Control
    car = CarController(port=args.port, mock=args.mock_car)

    if not HAS_KEYBOARD:
        print("[WARN] Note: 'keyboard' library not installed. Run 'uv pip install keyboard'.")
        print("Falling back to interactive prompt: Enter 0~8 or Q to quit.")
        try:
            while True:
                user_cmd = input("\nEnter command [0-8, Q]: ").strip().upper()
                if user_cmd == 'Q':
                    break
                if user_cmd in '012345678':
                    car.send_command(user_cmd)
                else:
                    print("Unknown command. Valid values are 0~8")
        except KeyboardInterrupt:
            pass
        finally:
            car.stop()
            car.close()
            return

    print("\n[Controls] Hold keys to drive (W: Forward, S: Backward, A: Left, D: Right, Release: Stop)")
    print("[Note] Zero-buffer deduplication enabled (50Hz polling / deduplication / immediate flush).")
    print("[Note] Tip: Run 'python manual_test.py --test-eeg' to inspect live EEG streams.")
    print("Press ESC or Q to exit.\n")

    try:
        while True:
            if keyboard.is_pressed('esc') or keyboard.is_pressed('q'):
                print("\nExiting manual control...")
                break

            if keyboard.is_pressed('w'):
                car.send_command('1')
            elif keyboard.is_pressed('s'):
                car.send_command('2')
            elif keyboard.is_pressed('a'):
                car.send_command('3')
            elif keyboard.is_pressed('d'):
                car.send_command('4')
            elif keyboard.is_pressed('i'):
                car.send_command('5', force=True)
                time.sleep(0.2)
            elif keyboard.is_pressed('k'):
                car.send_command('6', force=True)
                time.sleep(0.2)
            elif keyboard.is_pressed('o'):
                car.send_command('7', force=True)
                time.sleep(0.2)
            elif keyboard.is_pressed('l'):
                car.send_command('8', force=True)
                time.sleep(0.2)
            else:
                car.send_command('0')

            time.sleep(0.02)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        car.stop()
        car.close()


if __name__ == "__main__":
    main()
