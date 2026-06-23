"""Image reconstruction utilities for Bruker MRI data."""

import numpy as np
from .io import read_imaging_params


def reshape_imaging_kspace(raw, kyN=None, kzN=1, nEcho=1, nSlice=1, nDiffExp=1, method=None):
    """Reshape raw k-space data into imaging frames.
    
    Parameters
    ----------
    raw : np.ndarray
        Raw k-space data of shape (kxN, nCoil, frames).
    kyN : int, optional
        Phase encoding matrix size.
    kzN : int, optional
        Slice encoding matrix size (default 1 for 2D).
    nEcho : int, optional
        Number of echoes (default 1).
    nSlice : int, optional
        Number of slices (default 1).
    nDiffExp : int, optional
        Number of diffusion experiments (default 1).
    method : object, optional
        Bruker method parameters used to infer imaging dimensions and
        acquisition order when provided.
    
    Returns
    -------
    np.ndarray
        K-space data of shape (kxN, kyN, kzN, nEcho, nSlice, nDiffExp, nCoil).
    """
    # If a Bruker `method` object is provided, extract required params
    if method is not None:
        kyN, kzN, nEcho, enc_steps1, nSlice, nDiffExp, obj_order, _, _ = read_imaging_params(method)

    kxN, nCoil, frames = raw.shape

    # Always reshape with full diffusion-aware structure (Fortran order: nDiffExp varies fastest)
    arr = raw.reshape(kxN, nCoil, nEcho, nSlice, kyN, kzN, nDiffExp, order="F")
    arr = raw.reshape(kxN, nCoil, nEcho, nSlice, nDiffExp, kyN, kzN, order="F")
    # Transpose to (kx, ky, kz, echo, slice, diffexp, coil)
    kspace = np.transpose(arr, (0, 4, 5, 2, 3, 6, 1))
    kspace = np.transpose(arr, (0, 5, 6, 3, 2, 4, 1))

    # Apply slice acquisition order if provided (PVM_ObjOrderList)
    if 'obj_order' in locals() and getattr(obj_order, 'size', 0) > 0:
        order = np.asarray(obj_order, dtype=int)
        # if entries look 1-based, convert to 0-based
        if order.size > 0 and order.min() > 0:
            order = order - 1
        # only apply if indices are valid for the slice axis
        if order.size == kspace.shape[3] or order.max() < kspace.shape[3]:
            # 'order' contains acquisition order; invert it to obtain
            # the index mapping from real order to acquisition positions.
            inv = np.argsort(order)
            kspace = np.take(kspace, inv, axis=3)

    return kspace


def zpad_partialfourier(kspace, enc_steps1=None, method=None):
    """Zero-pad k-space for asymmetrically acquired (partial-Fourier) ky.

    Parameters
    ----------
    kspace : np.ndarray
        K-space array with shape (kx, ky, kz, ...).
    enc_steps1 : array-like, optional
        Encoding steps in ky (PVM_EncSteps1). Negative values indicate
        negative ky indices. If ``None``, ``method`` may be provided.
    method : object, optional
        Bruker `method` object from which to extract ``enc_steps1`` via
        :func:`read_imaging_params`.

    Returns
    -------
    np.ndarray
        Possibly zero-padded k-space with symmetric ky dimension.
    """
    # If a method object is provided, extract enc_steps1 from it
    if method is not None and enc_steps1 is None:
        _, _, _, enc_steps1_from_method, _, _, _, _, _ = read_imaging_params(method)
        enc_steps1 = enc_steps1_from_method

    if enc_steps1 is None:
        return kspace

    steps = np.asarray(enc_steps1, dtype=int)
    ky = kspace.shape[1]
    # align length to ky if longer
    if steps.size > ky:
        steps = steps[:ky]
    # compute counts on each side of zero
    left_count = int(np.sum(steps < 0))
    right_count = int(np.sum(steps >= 0))
    max_side = max(left_count, right_count)
    symmetric_count = 2 * max_side

    if symmetric_count > ky:
        pad_left = max_side - left_count
        pad_right = max_side - right_count
        pad_width = [(0, 0)] * kspace.ndim
        pad_width[1] = (pad_left, pad_right)
        return np.pad(kspace, pad_width, mode="constant", constant_values=0)

    return kspace


def lowpass_filter_kspace(kspace, cutoff, dims=(0, 1, 2), kernel="box"):
    """Apply a low-pass filter to selected spatial dimensions of k-space.

    Parameters
    ----------
    kspace : np.ndarray
        K-space data array.
    cutoff : float
        Cutoff frequency as a fraction of k-space extent (0 < cutoff <= 1).
    dims : int or sequence of int, optional
        Axis or axes of ``kspace`` to filter.
    kernel : {'box', 'gaussian', 'hamming', 'hanning'}, optional
        Filter shape in k-space.

    Returns
    -------
    np.ndarray
        Filtered k-space array.
    """
    if cutoff <= 0 or cutoff > 1:
        raise ValueError("cutoff must be in the interval (0, 1]")

    if isinstance(dims, int):
        dims = (dims,)
    else:
        dims = tuple(dims)

    ndim = kspace.ndim
    axes = []
    for dim in dims:
        if dim < 0:
            dim += ndim
        if dim < 0 or dim >= ndim:
            raise ValueError(f"filter axis {dim} is out of range for kspace with ndim={ndim}")
        axes.append(dim)

    kernel = kernel.lower()
    valid_kernels = {"box", "gaussian", "hamming", "hanning"}
    if kernel not in valid_kernels:
        raise ValueError(f"kernel must be one of {sorted(valid_kernels)}")

    filtered = kspace.astype(np.complex128, copy=False)
    for axis in axes:
        n = kspace.shape[axis]
        freqs = np.fft.fftshift(np.fft.fftfreq(n))
        cutoff_norm = cutoff * 0.5

        if kernel == "box":
            window = (np.abs(freqs) <= cutoff_norm).astype(np.float64)
        elif kernel == "gaussian":
            if cutoff_norm == 0:
                window = np.zeros(n, dtype=np.float64)
            else:
                sigma = cutoff_norm / np.sqrt(2 * np.log(2))
                window = np.exp(-0.5 * (freqs / sigma) ** 2).astype(np.float64)
        elif kernel == "hamming":
            window = np.hamming(n).astype(np.float64)
            if cutoff < 1.0:
                window *= (np.abs(freqs) <= cutoff_norm)
        else:  # hanning
            window = np.hanning(n).astype(np.float64)
            if cutoff < 1.0:
                window *= (np.abs(freqs) <= cutoff_norm)

        shape = [1] * ndim
        shape[axis] = n
        filtered = filtered * window.reshape(shape)

    return filtered


def apply_b0_correction(kspace, df_img, dwell):
    """Apply B0 field inhomogeneity correction in k-space.
    
    Applies frequency-dependent phase correction that varies with
    (ky, kz) position, using vectorized operations.
    
    Parameters
    ----------
    kspace : np.ndarray
        K-space data of shape (kxN, kyN, kzN, nEcho, nCoil).
    df_img : np.ndarray
        Frequency offset (Hz) for each (ky, kz) point, length kyN*kzN.
    dwell : float
        Readout dwell time in seconds.
    
    Returns
    -------
    np.ndarray
        B0-corrected k-space data, same shape as input.
    """
    kxN = kspace.shape[0]
    t = np.arange(kxN) * dwell

    # Reshape df_img to (ky, kz) for broadcasting
    ky_len = kspace.shape[1]
    kz_len = kspace.shape[2]
    df_reshaped = df_img[:ky_len * kz_len].reshape(ky_len, kz_len)

    # Vectorized phase correction: (kxN, 1, 1) * (1, ky, kz) -> (kxN, ky, kz)
    phase = np.exp(-1j * 2 * np.pi * df_reshaped[None, :, :] * t[:, None, None])

    # Apply correction across all echoes and coils via broadcasting
    out = kspace * phase[:, :, :, None, None]

    return out


def ifft3c(kspace):
    """3D inverse FFT with fftshift centering.
    
    Performs centered inverse FFT along readout, phase encoding, and
    slice encoding dimensions.
    
    Parameters
    ----------
    kspace : np.ndarray
        K-space data with any additional dimensions (e.g., echoes, coils).
        FFT applied to first 3 dimensions.
    
    Returns
    -------
    np.ndarray
        Image-space data, same shape as input.
    """
    img = np.fft.ifftshift(kspace, axes=(0, 1, 2))
    img = np.fft.ifftn(img, axes=(0, 1, 2))
    return np.fft.fftshift(img, axes=(0, 1, 2))


def ifft2c(kspace):
    """2D inverse FFT with fftshift centering.
    
    Performs centered inverse FFT along readout and phase encoding dimensions.
    This is useful for 2D acquisitions or multi-slice datasets where the
    third dimension is not part of the spatial FFT.
    
    Parameters
    ----------
    kspace : np.ndarray
        K-space data with any additional dimensions (e.g., slices, echoes, coils).
        FFT applied to first 2 dimensions.
    
    Returns
    -------
    np.ndarray
        Image-space data, same shape as input.
    """
    img = np.fft.ifftshift(kspace, axes=(0, 1))
    img = np.fft.ifftn(img, axes=(0, 1))
    return np.fft.fftshift(img, axes=(0, 1))


def sos(img):
    """Compute sum-of-squares coil combination.
    
    Parameters
    ----------
    img : np.ndarray
        Image data with coil dimension as last axis.
    
    Returns
    -------
    np.ndarray
        Combined image with coil dimension removed.
    """
    return np.sqrt(np.sum(np.abs(img) ** 2, axis=-1))
