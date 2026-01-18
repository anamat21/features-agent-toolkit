"""
Functions for scaling irradiance data in space and time.
"""

import numpy as np
import pywt


def calculate_vr(plant_size_mw, wavelet_timescale):
    """
    Calculate the Variability Reduction (VR) factor for a given plant size
    and wavelet timescale.
    
    Parameters
    ----------
    plant_size_mw : float
        Power plant size in megawatts
    wavelet_timescale : float
        Wavelet timescale in seconds
        
    Returns
    -------
    float
        Variability reduction factor
    """
    if plant_size_mw <= 0 or wavelet_timescale <= 0:
        raise ValueError("Plant size and wavelet timescale must be positive")
        
    # Convert plant size to meters assuming 5 acres per MW
    plant_size_m = np.sqrt(plant_size_mw * 20234.3)  # 5 acres = 20234.3 m^2
    
    # Calculate VR factor based on WVM equations
    # These coefficients are from the original WVM paper
    a = 0.5
    b = 0.5
    vr = np.sqrt(1 / (1 + (plant_size_m / (wavelet_timescale * b))**a))
    return vr


def calculate_wavelet_variability(clear_sky_index, plant_size_mw, timedelta_seconds):
    """
    Calculate spatial smoothing of irradiance using Wavelet Variability Model.
    
    Parameters
    ----------
    clear_sky_index : array-like
        Clear sky index time series
    plant_size_mw : float
        Power plant size in megawatts
    timedelta_seconds : float
        Time step of the clear sky index series in seconds
        
    Returns
    -------
    if plant_size_mw <= 0:
        raise ValueError("Plant size must be positive")
    if timedelta_seconds <= 0:
        raise ValueError("Time delta must be positive")
    if len(clear_sky_index) < 2:
        raise ValueError("Clear sky index must have at least 2 points")
        
    smoothed_csi : array-like
        Spatially smoothed clear sky index
    """
    # Convert inputs to numpy arrays
    csi = np.array(clear_sky_index)
    
    # Perform wavelet decomposition
    wavelet = 'db4'  # Daubechies 4 wavelet
    level = int(np.log2(len(csi)))  # Maximum decomposition level
    coeffs = pywt.wavedec(csi, wavelet, level=level)
    
    # Calculate and apply VR factors for each wavelet level
    for i in range(1, len(coeffs)):  # Skip approximation coefficients
        # Calculate timescale for this level
        timescale = timedelta_seconds * (2**i)
        
        # Calculate VR factor
        vr = calculate_vr(plant_size_mw, timescale)
        
        # Apply VR factor to detail coefficients
        coeffs[i] *= vr
    
    # Reconstruct signal
    smoothed_csi = pywt.waverec(coeffs, wavelet)
    
    # Trim any edge effects to match input length
    smoothed_csi = smoothed_csi[:len(csi)]
    
    return smoothed_csi