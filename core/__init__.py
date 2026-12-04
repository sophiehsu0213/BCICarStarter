"""
BCI Core Package
Provides modular hardware communication and LSL data streaming infrastructure.
"""

from .car_serial import CarController
from .lsl_receiver import LSLReceiver

__all__ = ["CarController", "LSLReceiver"]
