"""
Wavelet Variability Model (WVM) for calculating spatial smoothing of irradiance.

This module contains functions for transforming temporal and spatial characteristics
of irradiance and other variables.
"""

import numpy as np
import pywt

def wvm_smooth(kt, plant_size_mw, wavelet='haar', max_level=None):
    """
    Apply Wavelet Variability Model to smooth clear sky index based on PV plant size.
    
    Parameters
    ----------
    kt : array-like
        Clear sky index time series
    plant_size_mw : float
        Power plant size in megawatts
    wavelet : str, optional
        Wavelet to use for the decomposition (default: 'haar')
    max_level : int, optional
        Maximum level of wavelet decomposition. If None, will be calculated
        based on data length.
        
    Returns
    -------
    kt_smooth : array-like
        Smoothed clear sky index time series
        
    References
    ----------
    .. [1] M. Lave, J. Kleissl and J.S. Stein, "A Wavelet-Based Variability Model
       (WVM) for Solar PV Power Plants," IEEE Transactions on Sustainable Energy,
       vol. 4, no. 2, pp. 501-509, 2013.
    """
    # Input validation
    if len(kt) == 0:
        raise ValueError("Input clear sky index array cannot be empty")
    if plant_size_mw <= 0:
        raise ValueError("Plant size must be positive")
    
    # Convert input to numpy array
    kt = np.array(kt)
    
    # Calculate maximum decomposition level if not provided
    if max_level is None:
        max_level = int(np.log2(len(kt)))
    
    # Perform wavelet decomposition
    coeffs = pywt.wavedec(kt, wavelet, level=max_level)
    
    # Calculate VR (Variability Reduction) factors based on plant size
    # These are empirical relationships from the original WVM paper
    def calculate_vr(freq):
        # Spatial correlation scale (in meters)
        L = np.sqrt(plant_size_mw * 1e4)  # assuming 10 m2/kW
        return 1 / np.sqrt(1 + (2 * np.pi * freq * L / 200)**2)
    
    # Apply VR factors to wavelet coefficients
    freqs = [1/(2**(i+1)) for i in range(max_level)]
    vr_factors = [calculate_vr(f) for f in freqs]
    
    for i in range(1, len(coeffs)):
        coeffs[i] *= vr_factors[i-1]
    
    # Reconstruct signal
    kt_smooth = pywt.waverec(coeffs, wavelet)
    
    # Trim any edge effects to match input length
    if len(kt_smooth) > len(kt):
        kt_smooth = kt_smooth[:len(kt)]
    
    return kt_smooth

def calculate_smoothing_factor(original, smoothed):
    """
    Calculate the smoothing factor between original and smoothed time series.
    
    Parameters
    ----------
    original : array-like
        Original time series
    smoothed : array-like
        Smoothed time series
        
    Returns
    -------
    float
        Ratio of standard deviations of smoothed to original series
    """
    return np.std(smoothed) / np.std(original)