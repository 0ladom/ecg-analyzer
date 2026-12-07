import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass(signal: np.ndarray, fs: float, low: float = 0.5,
             high: float = 40.0, order: int = 4) -> np.ndarray:
    """Filtr pasmowoprzepustowy Butterwortha, zerofazowy."""
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)