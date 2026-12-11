import time
import re
from typing import Optional, List, Any
try:
    import serial
    import serial.tools.list_ports
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False

COMMAND_MAP = {
    '0': 'STOP',
    '1': 'FORWARD',
    '2': 'BACKWARD',
    '3': 'LEFT',
    '4': 'RIGHT',
    '5': 'SPEED_UP',
    '6': 'SPEED_DOWN',
    '7': 'TURN_SPEED_UP',
    '8': 'TURN_SPEED_DOWN',
}

class CarController:
    """
    Arduino Robot Car Serial Communication Wrapper.
    Supports physical serial hardware and simulation mode (Mock Mode).
    """
    def __init__(self, port: Optional[str] = None, baudrate: int = 9600, mock: bool = False, retries: int = 3):
        self.port = port
        self.baudrate = baudrate
        self.mock = mock
        self.retries = max(1, retries)
        self.ser: Optional[serial.Serial] = None
        self.last_command: Optional[str] = None
        self.handshake_verified: bool = False
        self.disconnected: bool = False   # set after a failed write; the program restarts on it

        if not self.mock:
            self._connect()

    @staticmethod
    def list_available_ports() -> List[str]:
        """List all currently available COM port device names in the system."""
        if not HAS_SERIAL:
            return []
        ports = serial.tools.list_ports.comports()
        return [p.device for p in ports]

    @staticmethod
    def list_port_details() -> List[Any]:
        """List detailed serial port information for auto-selection and diagnostics."""
        if not HAS_SERIAL:
            return []
        return list(serial.tools.list_ports.comports())

    @staticmethod
    def describe_port(port_info: Any) -> str:
        """Format pyserial port info into a readable diagnostic string."""
        fields = [
            getattr(port_info, "device", ""),
            getattr(port_info, "description", ""),
            getattr(port_info, "manufacturer", ""),
            getattr(port_info, "product", ""),
            getattr(port_info, "interface", ""),
            getattr(port_info, "hwid", ""),
        ]
        return " | ".join(str(v) for v in fields if v)

    @staticmethod
    def _port_number(device: str) -> int:
        match = re.search(r"COM(\d+)$", device.upper())
        return int(match.group(1)) if match else -1

    @classmethod
    def score_port(cls, port_info: Any, all_ports: Optional[List[Any]] = None) -> int:
        """
        Evaluate candidate likelihood of being the robot car based on description and keywords.
        Higher score indicates higher priority.
        """
        text = cls.describe_port(port_info).lower()
        score = 0

        strong_keywords = [
            "hc-05",
            "hc-06",
            "linvor",
            "spp",
            "serial port profile",
            "bthenum",
            "bluetooth",
            "standard serial over bluetooth",
            "藍牙",
        ]
        fallback_keywords = [
            "arduino",
            "ch340",
            "wch",
            "cp210",
            "silicon labs",
            "ftdi",
            "usb serial",
            "usb-serial",
            "usb 序列",
        ]

        is_bluetooth = False
        for keyword in strong_keywords:
            if keyword in text:
                score += 100
                is_bluetooth = True
                break

        if not is_bluetooth:
            for keyword in fallback_keywords:
                if keyword in text:
                    score += 30
                    break

        # Explicit keywords for Incoming vs Outgoing Bluetooth ports
        incoming_keywords = ["incoming", "inbound", "server", "連入", "入站", "接收"]
        outgoing_keywords = ["outgoing", "outbound", "client", "連出", "出站", "傳送"]

        for kw in incoming_keywords:
            if kw in text:
                score -= 60
                break

        for kw in outgoing_keywords:
            if kw in text:
                score += 40
                break

        return score

    @classmethod
    def get_auto_port_candidates(cls) -> List[Any]:
        """
        Get sorted list of candidate ports by likelihood.
        Sorting rules:
          1. Higher score first (-score ascending)
          2. Port number ascending for ties
        """
        ports = cls.list_port_details()
        return sorted(
            ports,
            key=lambda p: (-cls.score_port(p, all_ports=ports), cls._port_number(getattr(p, "device", "")))
        )

    @classmethod
    def _probe_handshake(cls, ser: Any, timeout_per_try: float = 0.4) -> tuple[bool, bytes]:
        """
        Send safe probe character '0' (STOP command) and verify if the car returns an echo response.
        Arduino firmware (car_arduino.ino) echoes incoming characters via BT.println(t),
        so the genuine Outgoing car control port will respond with '0' in milliseconds.
        Incoming listener ports will timeout without response.
        
        :return: (is_success: bool, response_bytes: bytes)
        """
        try:
            ser.reset_input_buffer()
            ser.reset_output_buffer()
            time.sleep(0.1)

            # Send stop command '0' (completely safe for the car)
            ser.write(b'0')
            ser.flush()

            # Read first byte with timeout
            old_timeout = ser.timeout
            ser.timeout = timeout_per_try
            first_byte = ser.read(1)

            if first_byte:
                rem = ser.read(ser.in_waiting) if ser.in_waiting else b''
                full_resp = first_byte + rem
                ser.timeout = old_timeout
                return True, full_resp

            # Light retry if not received on first attempt
            ser.write(b'0')
            ser.flush()
            first_byte = ser.read(1)
            if first_byte:
                rem = ser.read(ser.in_waiting) if ser.in_waiting else b''
                full_resp = first_byte + rem
                ser.timeout = old_timeout
                return True, full_resp

            ser.timeout = old_timeout
            return False, b''
        except Exception:
            return False, b''

    def _connect(self):
        """Connect to specified or automatically detected COM port."""
        if not HAS_SERIAL:
            print("[WARN] [CarController] pyserial is not installed. Switching to [Mock Mode].")
            self.mock = True
            return

        is_manual = bool(self.port)
        candidates = []
        if is_manual:
            candidates = [self.port]
            print(f"[INFO] [CarController] Using manually specified serial port: {self.port}")
        else:
            all_ports = self.list_port_details()
            sorted_port_objs = self.get_auto_port_candidates()
            candidates = [p.device for p in sorted_port_objs]
            if not candidates:
                print("[WARN] [CarController] No available COM ports detected. Switching to [Mock Mode].")
                self.mock = True
                return

            ranked_msgs = []
            for p in sorted_port_objs:
                s = self.score_port(p, all_ports=all_ports)
                tag = ""
                same_desc = [bp for bp in all_ports if getattr(bp, "description", "") == getattr(p, "description", "")]
                if len(same_desc) >= 2 and any(k in self.describe_port(p).lower() for k in ["bluetooth", "bthenum", "藍牙"]):
                    tag = " (Twin Bluetooth port, active handshake probing will be used)"
                ranked_msgs.append(f"{p.device} [Score: {s:3d}]{tag} - {getattr(p, 'description', '')}")

            print("[INFO] [CarController] No --port specified. Candidate ports sorted by likelihood:")
            for msg in ranked_msgs:
                print(f"  -> {msg}")

        # Actively probe candidate ports across multiple retry rounds
        fallback_openable_port = None

        for round_idx in range(1, self.retries + 1):
            if not is_manual and len(candidates) > 1:
                print(f"[INFO] [CarController] Handshake probing round {round_idx}/{self.retries} across candidate ports...")

            for candidate in candidates:
                print(f"[INFO] [CarController] Probing serial port: {candidate} ...")
                try:
                    test_ser = serial.Serial(candidate, self.baudrate, timeout=0.6, write_timeout=0.6)
                    time.sleep(0.15)  # RFCOMM link stabilization delay
                except Exception as e:
                    print(f"[FAIL] [CarController] Cannot open ({candidate}): {e}")
                    continue

                # Manual mode: use the port immediately if opened
                if is_manual:
                    self.port = candidate
                    self.ser = test_ser
                    self.ser.timeout = 1.0
                    self.ser.write_timeout = 1.0
                    echo_ok, resp = self._probe_handshake(self.ser)
                    if echo_ok:
                        self.handshake_verified = True
                        print(f"[OK] [CarController] Manual port {candidate} handshake confirmed (Echo received: {resp})!")
                    else:
                        print(f"[OK] [CarController] Manual port {candidate} opened (No echo received, proceeding as requested).")
                    return

                # Auto mode: probe with '0' to detect echo from car
                echo_ok, resp = self._probe_handshake(test_ser)
                if echo_ok:
                    self.handshake_verified = True
                    print(f"[OK] [CarController] Port {candidate} handshake confirmed (Echo received: {resp}). Connected!")
                    self.port = candidate
                    self.ser = test_ser
                    self.ser.timeout = 1.0
                    self.ser.write_timeout = 1.0
                    return
                else:
                    print(f"[INFO] [CarController] {candidate} opened but no handshake echo (likely Incoming port or car powered off).")
                    if fallback_openable_port is None:
                        fallback_openable_port = candidate
                    try:
                        test_ser.close()
                    except Exception:
                        pass
                    time.sleep(0.15)  # Allow Windows driver to release handle

            # If this round did not succeed and more rounds remain, wait before retrying
            if round_idx < self.retries:
                print(f"[WARN] [CarController] Round {round_idx} received no echo. Waiting 1.0s before round {round_idx + 1}/{self.retries} (ensure car power is ON)...")
                time.sleep(1.0)

        # Fallback: if no echo was received from any candidate
        if fallback_openable_port is not None:
            print(f"[WARN] [CarController] No handshake echo received across all candidates. Falling back to primary openable port: {fallback_openable_port}")
            try:
                self.port = fallback_openable_port
                self.ser = serial.Serial(fallback_openable_port, self.baudrate, timeout=1.0, write_timeout=1.0)
                print(f"[OK] [CarController] Connected to {fallback_openable_port} without handshake confirmation.")
                print(f"[HINT] If the car does not move, verify Bluetooth pairing/power or manually specify --port.")
                return
            except Exception as e:
                print(f"[FAIL] [CarController] Fallback connection to {fallback_openable_port} failed: {e}")

        print("[WARN] All candidate COM ports failed to connect. Switching to [Mock Mode].")
        self.mock = True


    def send_command(self, cmd: str, force: bool = False) -> bool:
        """
        Send control command to the robot car with deduplication and instant buffer flush.
        :param cmd: Command character ('0', '1', '2', '3', '4', ...)
        :param force: Whether to force resending identical commands
        :return: True if sent successfully
        """
        cmd_desc = COMMAND_MAP.get(cmd, f"CUSTOM({cmd})")
        
        # Anti-latency mechanism 1: State Deduplication
        # Arduino is a state machine (global variable 't' retains current action).
        # Duplicate consecutive commands are skipped to completely prevent buffer bloat.
        if not force and cmd == self.last_command:
            return True

        is_changed = (cmd != self.last_command)
        self.last_command = cmd

        if self.mock:
            if is_changed:
                print(f"[MOCK CAR] Action: '{cmd}' -> {cmd_desc}")
            return True

        if self.disconnected:
            return False      # link already lost: don't block on more write timeouts

        if self.ser and self.ser.is_open:
            try:
                # Anti-latency mechanism 2: Reset residual echo in RX buffer
                try:
                    if self.ser.in_waiting:
                        self.ser.reset_input_buffer()
                except Exception:
                    pass

                # Anti-latency mechanism 3: Reset output buffer to prioritize new command
                try:
                    self.ser.reset_output_buffer()
                except Exception:
                    pass

                # Write command
                self.ser.write(cmd.encode('utf-8'))
                # Anti-latency mechanism 4: Immediate flush to Bluetooth transmitter
                self.ser.flush()

                if is_changed:
                    print(f"[CAR] Command: '{cmd}' -> {cmd_desc}")
                return True
            except Exception as e:
                print(f"[FAIL] [CAR] Failed to send command: {e}")
                print("[FAIL] [CAR] Car connection lost.")
                self.disconnected = True
                return False
        return False

    def stop(self):
        """Convenience method: Send STOP ('0')"""
        return self.send_command('0')

    def forward(self):
        """Convenience method: Send FORWARD ('1')"""
        return self.send_command('1')

    def left(self):
        """Convenience method: Send LEFT ('3')"""
        return self.send_command('3')

    def right(self):
        """Convenience method: Send RIGHT ('4')"""
        return self.send_command('4')

    def close(self):
        """Safely close serial connection."""
        if self.ser and self.ser.is_open:
            try:
                if not self.disconnected:
                    self.stop()
                self.ser.close()
                print("[INFO] [CarController] Serial connection closed.")
            except Exception:
                pass
