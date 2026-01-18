"""
Functions for spatial and temporal scaling of irradiance and other variables.
"""

import numpy as np
from scipy import signal
import pywt


def wvm_smooth(clearsky_index, timestep, plant_size_mw, plant_samples=None):
    """
    Calculate spatially smoothed clear sky index using Wavelet Variability Model.
    
    The Wavelet Variability Model (WVM) applies wavelet decomposition to a point
    sensor's clear sky index time series and then applies scaling coefficients
    based on the plant's size to simulate the spatial smoothing effect of a
    distributed PV system.
    
    Parameters
    ----------
    clearsky_index : array-like
        Clear sky index time series
    timestep : float
        Time step of the series in seconds
    plant_size_mw : float
        Plant size in megawatts
    plant_samples : int, optional
        Number of samples to represent plant. If None, calculated based on size
        
    Returns
    -------
    smoothed_csi : array-like
        Spatially smoothed clear sky index
        
    References
    ----------
    .. [1] M. Lave, J. Kleissl and J.S. Stein. "A Wavelet-Based Variability 
       Model (WVM) for Solar PV Power Plants." IEEE Transactions on Sustainable
       Energy, vol. 4, no. 2, pp. 501-509, 2013.
    """
    # Validate inputs
    clearsky_index = np.asarray(clearsky_index)
    if np.any(~np.isfinite(clearsky_index)):
        raise ValueError('clearsky_index contains invalid values')
    if timestep <= 0:
        raise ValueError('timestep must be positive')
    if plant_size_mw <= 0:
        raise ValueError('plant_size_mw must be positive')
        
    # Calculate number of samples if not provided
    if plant_samples is None:
        # Default relationship from WVM paper
        plant_samples = max(10, int(np.sqrt(plant_size_mw * 1e6 / 10)))
        
    # Perform wavelet decomposition
    wavelet = 'db4'  # Daubechies 4 wavelet
    level = int(np.log2(len(clearsky_index)))
    coeffs = pywt.wavedec(clearsky_index, wavelet, level=level)
    
    # Calculate smoothing factors based on plant size
    # Using empirical relationship from WVM paper
    freqs = np.array([2**(-i) for i in range(level+1)])
    spatial_factor = 1.0 / np.sqrt(plant_samples)
    smoothing = np.minimum(1.0, spatial_factor * np.sqrt(freqs))
    
    # Apply smoothing to wavelet coefficients
    for i in range(1, len(coeffs)):  # Skip approximation coefficients
        coeffs[i] *= smoothing[i]
        
    # Reconstruct signal
    smoothed_csi = pywt.waverec(coeffs, wavelet)
    
    # Ensure output length matches input
    smoothed_csi = smoothed_csi[:len(clearsky_index)]
    
    return smoothed_csi