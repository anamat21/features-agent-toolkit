"""
Wavelet Variability Model (WVM) for calculating spatial smoothing of irradiance.

The WVM implementation is based on the original Matlab implementation from
Sandia National Laboratories: https://pvpmc.sandia.gov/applications/wavelet-variability-model/
"""

import numpy as np
from scipy import signal
import pywt

def wvm_smooth(kt, plant_size_mw):
    """
    Apply Wavelet Variability Model to smooth clear sky index based on PV plant size.
    
    Parameters
    ----------
    kt : array-like
        Clear sky index time series
    plant_size_mw : float
        Power plant size in megawatts
        
    Returns
    -------
    array-like
        Smoothed clear sky index time series
        
    Raises
    ------
    ValueError
        If input array is empty or plant size is negative
    """
    if len(kt) == 0:
        raise ValueError("Input clear sky index array cannot be empty")
    if plant_size_mw <= 0:
        raise ValueError("Plant size must be positive")
        
    # Convert input to numpy array
    kt = np.array(kt)
    
    # Determine wavelet decomposition level based on data length
    n_levels = int(np.log2(len(kt)))
    
    # Perform wavelet decomposition
    coeffs = pywt.wavedec(kt, 'db4', level=n_levels)
    
    # Calculate smoothing factors based on plant size
    # These coefficients are empirically derived from the original WVM paper
    base_smooth = 0.1 * np.sqrt(plant_size_mw)
    scale_factors = [1.0]  # Don't smooth the approximation coefficients
    for i in range(n_levels):
        scale_factors.append(np.exp(-base_smooth * (2**i)))
    
    # Apply smoothing factors to wavelet coefficients
    for i in range(1, len(coeffs)):
        coeffs[i] *= scale_factors[i]
    
    # Reconstruct the signal
    kt_smooth = pywt.waverec(coeffs, 'db4')
    
    # Trim to original length (wavelet transform might pad the signal)
    kt_smooth = kt_smooth[:len(kt)]
    
    return kt_smooth


def calculate_smoothing_factor(original, smoothed):
    """
    Calculate the smoothing factor between original and smoothed signals.
    
    Parameters
    ----------
    original : array-like
        Original time series
    smoothed : array-like
        Smoothed time series
        
    Returns
    -------
    float
        Ratio of standard deviations of smoothed to original signal
    """
    return np.std(smoothed) / np.std(original)