"""
Wavelet Variability Model (WVM) and related functions for spatial/temporal
scaling transformations of solar irradiance data.

The WVM implementation is based on the original Matlab code from:
https://pvpmc.sandia.gov/applications/wavelet-variability-model/

References
----------
.. [1] M. Lave, J. Kleissl, J.S. Stein, "A Wavelet-Based Variability Model (WVM)
    for Solar PV Power Plants", IEEE Transactions on Sustainable Energy 2013.
"""

import numpy as np
from scipy import signal
import pywt


def wvm_smooth(clear_sky_index, plant_size_mw, sampling_time_s=1.0):
    """
    Apply Wavelet Variability Model to smooth clear sky index based on PV plant size.
    
    Parameters
    ----------
    clear_sky_index : array-like
        Clear sky index time series to be smoothed
    plant_size_mw : float
        Plant size in megawatts (MW)
    sampling_time_s : float, default 1.0
        Sampling time of the input data in seconds
        
    Returns
    -------
    smoothed_csi : array-like
        Spatially smoothed clear sky index
        
    Notes
    -----
    This implementation starts from a pre-calculated clear sky index, allowing
    flexibility in the choice of clear sky and transposition models used to
    derive the input data.
    """
    # Convert input to numpy array if needed
    csi = np.array(clear_sky_index)

    # Input validation
    if len(csi) == 0:
        raise ValueError("Input clear_sky_index cannot be empty")
    if plant_size_mw <= 0:
        raise ValueError("plant_size_mw must be positive")
    
    # Calculate plant length scale based on MW size
    # Using empirical relationship from Lave et al.
    length_scale = np.sqrt(plant_size_mw * 10000)  # m
    
    # Perform wavelet decomposition
    wavelet = 'haar'  # Original WVM uses Haar wavelets
    max_level = int(np.log2(len(csi)))
    coeffs = pywt.wavedec(csi, wavelet, level=max_level)
    
    # Calculate smoothing factors for each wavelet scale
    smoothing_factors = []
    for level in range(max_level + 1):
        scale = sampling_time_s * 2**level  # Time scale in seconds
        spatial_scale = scale * 10  # Approximate spatial scale (m/s)
        # VR calculation from Lave et al.
        vr = 1.0 / (1.0 + (spatial_scale / length_scale)**2)
        smoothing_factors.append(np.sqrt(vr))
    
    # Apply smoothing factors to wavelet coefficients
    for i in range(1, len(coeffs)):  # Skip approximation coefficients
        coeffs[i] *= smoothing_factors[i]
    
    # Reconstruct signal
    smoothed_csi = pywt.waverec(coeffs, wavelet)
    
    # Trim any edge effects to match input length
    if len(smoothed_csi) > len(csi):
        smoothed_csi = smoothed_csi[:len(csi)]
    
    return smoothed_csi