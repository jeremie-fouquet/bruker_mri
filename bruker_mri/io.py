"""Bruker MRI data I/O utilities."""

import numpy as np
import os
import re
import nibabel as nib
from brukerapi.dataset import Dataset


def save_nifti(volume, filename, affine=None, example_nifti=None, method=None):
    """Save a volume to NIfTI, optionally copying affine from an existing NIfTI file or inferring from Bruker method."""
    if example_nifti is not None:
        if not os.path.isfile(example_nifti):
            raise FileNotFoundError(f"Example NIfTI file not found: {example_nifti}")
        affine = nib.load(example_nifti).affine
    elif method is not None:
        affine = get_bruker_affine(method)

    if affine is None:
        affine = np.eye(4)

    img = nib.Nifti1Image(volume, affine)
    nib.save(img, filename)


def get_bruker_affine(method):
    """Infer affine matrix from Bruker method parameters.
    
    Attempts to construct the affine from Bruker spatial parameters.
    Priority: PVM_SliceGeo > PVM_SPackArrGradOrient > PVM_SliceOrient
    > PVM_SpatResol > PVM_FovCm/PVM_Matrix > fallback to identity.
    Falls back to identity if parameters are missing.
    
    Parameters
    ----------
    method : dict-like
        Bruker method parameters.
    
    Returns
    -------
    np.ndarray
        4x4 affine matrix.
    """
    def _get_value(key):
        try:
            if hasattr(method, "get_value"):
                return method.get_value(key)
            return method[key]
        except Exception:
            return None

    def _flatten_values(value):
        values = []

        def _walk(item):
            if item is None:
                return
            if isinstance(item, (list, tuple, np.ndarray)):
                for child in item:
                    _walk(child)
            elif isinstance(item, (int, float, np.integer, np.floating)):
                values.append(float(item))
            elif isinstance(item, str):
                values.extend([float(x) for x in re.findall(r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?", item)])
            else:
                try:
                    values.append(float(item))
                except Exception:
                    pass

        _walk(value)
        return np.array(values, dtype=float)

    def _parse_matrix(key):
        val = _get_value(key)
        arr = _flatten_values(val)
        if arr.size == 9:
            return arr.reshape((3, 3))
        return None

    def _parse_vector(key):
        val = _get_value(key)
        arr = _flatten_values(val)
        if arr.size >= 3:
            return arr[:3]
        return None

    def _parse_slice_geo():
        val = _get_value("PVM_SliceGeo")
        arr = _flatten_values(val)
        if arr.size >= 12:
            orient = arr[:9].reshape((3, 3))
            position = arr[9:12]
            return orient, position
        return None, None

    orient, position = _parse_slice_geo()

    orient_source = None
    voxel_source = None
    position_source = None
    if orient is not None:
        orient_source = "PVM_SliceGeo"
        position_source = "PVM_SliceGeo"

    if orient is None:
        orient = _parse_matrix("PVM_SPackArrGradOrient")
        if orient is not None:
            orient_source = "PVM_SPackArrGradOrient"

    if orient is None:
        orient = _parse_matrix("PVM_SliceOrient")
        if orient is not None:
            orient_source = "PVM_SliceOrient"

    spat_dim = _get_value("PVM_SpatDimEnum")
    if spat_dim is not None:
        spat_dim = str(spat_dim).strip().upper()
    voxel_sizes = _flatten_values(_get_value("PVM_SpatResol"))
    if isinstance(spat_dim, str) and "2D" in spat_dim and "3D" not in spat_dim:
        if voxel_sizes.size == 2:
            slice_thick = _flatten_values(_get_value("PVM_SliceThick"))
            if slice_thick.size > 0:
                voxel_sizes = np.concatenate([voxel_sizes, [slice_thick[0]]])
                voxel_source = "PVM_SpatResol+PVM_SliceThick"
        elif voxel_sizes.size == 3:
            voxel_source = "PVM_SpatResol"
    else:
        if voxel_sizes.size == 3:
            voxel_source = "PVM_SpatResol"

    if voxel_sizes.size == 0:
        fov = _flatten_values(_get_value("PVM_FovCm"))
        matrix = _flatten_values(_get_value("PVM_Matrix"))
        if fov.size == 3 and matrix.size == 3 and np.all(matrix != 0):
            voxel_sizes = fov / matrix
            voxel_source = "PVM_FovCm/PVM_Matrix"

    if voxel_sizes.size != 3:
        print("[INFO] get_bruker_affine: no valid voxel size source, using identity affine")
        return np.eye(4)

    if orient is None:
        orient = np.eye(3)
        orient_source = orient_source or "identity"

    if position is None:
        position = np.zeros(3)
        position_source = position_source or "origin"

    voxel_source = voxel_source or "unknown"
    orient_source = orient_source or "identity"
    position_source = position_source or "origin"

    print(
        f"[INFO] get_bruker_affine: orient_source={orient_source}, "
        f"voxel_source={voxel_source}, position_source={position_source}"
    )

    affine = np.eye(4)
    affine[:3, :3] = orient @ np.diag(voxel_sizes)
    affine[:3, 3] = position
    return affine


def load_bruker_file(study, filename):
    """Load Bruker raw data and parameters.
    
    Parameters
    ----------
    study : str
        Path to Bruker study directory.
    filename : str
        Name of the file to load (e.g., 'rawdata.job0').
    
    Returns
    -------
    raw : np.ndarray
        Raw k-space data.
    acqp : dict-like
        Acquisition parameters.
    method : dict-like
        Method parameters.
    
    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    path = os.path.join(study, filename)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{filename} not found in {study}")

    ds = Dataset(path)
    with ds as D:
        raw = np.asarray(D.data)
        acqp = D.parameters.get("acqp", None)
        method = D.parameters.get("method", None)

    print(f"[INFO] Loaded {filename}, raw shape = {raw.shape}")
    return raw, acqp, method


def read_imaging_params(method):
    """Extract imaging parameters from method.
    
    Parameters
    ----------
    method : dict-like
        Method parameters from Bruker dataset.
    
    Returns
    -------
    kyN : int
        Phase encoding matrix size.
    kzN : int
        Slice encoding matrix size.
    nEcho : int
        Number of echoes.
    enc_steps1 : np.ndarray or None
        Phase-encoding step indices from ``PVM_EncSteps1``.
    nSlice : int
        Number of slices.
    nDiffExp : int
        Number of diffusion experiments.
    obj_order : np.ndarray
        Slice acquisition order indices from ``PVM_ObjOrderList``.
    TEs : np.ndarray
        Echo times in seconds.
    TR : float or None
        Repetition time in seconds.
    """
    def _get(key):
        try:
            return method.get_value(key) if hasattr(method, "get_value") else method[key]
        except Exception:
            return None

    def _ints(val):
        if val is None:
            return np.array([], int)
        try:
            arr = np.array(val, int)
            if arr.ndim == 0:
                arr = arr.reshape(1)
            return arr
        except Exception:
            s = str(val)
            nums = re.findall(r"-?\d+", s)
            return np.array([int(x) for x in nums], int) if nums else np.array([], int)

    def _floats(val):
        if val is None:
            return np.array([], float)
        try:
            arr = np.array(val, float)
            if arr.ndim == 0:
                arr = arr.reshape(1)
            return arr
        except Exception:
            s = str(val)
            nums = re.findall(r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?", s)
            return np.array([float(x) for x in nums], float) if nums else np.array([], float)

    enc = _ints(_get("PVM_EncMatrix"))
    if enc.size >= 3:
        kyN, kzN = int(enc[1]), int(enc[2])
    elif enc.size == 2:
        kyN, kzN = int(enc[1]), 1
    else:
        mat = _ints(_get("PVM_Matrix") or _get("PVM_DefMatrix"))
        if mat.size >= 2:
            kyN = int(mat[1])
            kzN = int(mat[2]) if mat.size >= 3 else 1
        else:
            kyN, kzN = 1, 1

    # TE: prefer EffectiveTE, else fall back to PVM_EchoTime.
    # Do not use PVM_MinEchoTime to derive echo spacings, and avoid trusting
    # PVM_NEchoImages for true echo count in mixed diffusion/echo datasets.
    te = _get("EffectiveTE")
    if te is not None:
        TEs = _floats(te) * 1e-3
    else:
        et = _get("PVM_EchoTime")
        TEs = _floats(et) * 1e-3 if et is not None else np.array([], float)

    if TEs.size > 0:
        nEcho = int(TEs.size)
    else:
        nEcho = 1

    enc_steps1 = _get("PVM_EncSteps1")
    if enc_steps1 is not None:
        enc_steps1 = _ints(enc_steps1)

    nSlice = 1
    slice_count = _ints(_get("PVM_SPackArrNSlices"))
    if slice_count.size > 0 and slice_count[0] > 0:
        nSlice = int(slice_count[0])

    nDiffExp = 1
    diff_count = _ints(_get("PVM_DwNDiffExp"))
    if diff_count.size > 0 and diff_count[0] > 0:
        nDiffExp = int(diff_count[0])

    # Slice acquisition order: PVM_ObjOrderList (if present)
    obj_order = _get("PVM_ObjOrderList")
    if obj_order is not None:
        obj_order = _ints(obj_order)
        # Convert to zero-based if entries look 1-based
        if obj_order.size > 0 and obj_order.min() > 0:
            obj_order = obj_order - 1
    else:
        obj_order = np.array([], int)

    TR = None
    tr = _get("PVM_RepetitionTime") or _get("TR")
    if tr is not None:
        try:
            TR = float(tr) * 1e-3
        except Exception:
            TR = None

    return kyN, kzN, nEcho, enc_steps1, nSlice, nDiffExp, obj_order, TEs, TR


def read_diffusion_vectors(method):
    """Extract diffusion encoding b-values and gradient vectors from method.

    Parameters
    ----------
    method : dict-like
        Bruker method parameters.

    Returns
    -------
    bvals : np.ndarray
        Diffusion b-values for each diffusion encoding.
    bvecs : np.ndarray
        Diffusion gradient directions for each encoding, shape (n, 3).
    """
    def _get(key):
        try:
            return method.get_value(key) if hasattr(method, "get_value") else method[key]
        except Exception:
            return None

    def _flatten_values(value):
        values = []

        def _walk(item):
            if item is None:
                return
            if isinstance(item, (list, tuple, np.ndarray)):
                for v in item:
                    _walk(v)
            elif isinstance(item, (int, float, np.integer, np.floating)):
                values.append(float(item))
            elif isinstance(item, str):
                values.extend([float(x) for x in re.findall(r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?", item)])
            else:
                try:
                    values.append(float(item))
                except Exception:
                    pass

        _walk(value)
        return np.array(values, dtype=float)

    def _normalize_bvecs(raw):
        if raw is None:
            return None
        arr = np.asarray(raw)
        arr = np.squeeze(arr)
        if arr.ndim == 1:
            if arr.size % 3 != 0:
                return None
            return arr.reshape(-1, 3)
        if arr.ndim == 2:
            if arr.shape[0] == 3 and arr.shape[1] != 3:
                return arr.T
            if arr.shape[1] == 3:
                return arr
        return None

    def _first_nonempty(*values):
        for val in values:
            if val is None:
                continue
            arr = np.asarray(val)
            if arr.size != 0:
                return val
        return None

    bvals = _flatten_values(
        _first_nonempty(
            _get("PVM_DwEffBval"),
            _get("PVM_DwBvalEach"),
            _get("PVM_DwBvalShell"),
            _get("PVM_DwBvalMag"),
            _get("PVM_DwBvalPat"),
            _get("PVM_DwBval")
        )
    )

    candidates = []
    for key in ["PVM_DwGradVec", "PVM_DwDir", "PVM_DwGradRead", "PVM_DwGradPhase", "PVM_DwGradSlice"]:
        cand = _normalize_bvecs(_get(key))
        if cand is not None:
            candidates.append((key, cand))

    bvecs = None
    if candidates:
        if bvals.size > 0:
            bvals_arr = bvals.reshape(-1)
            b0_mask = bvals_arr <= 50
            n_b0 = int(np.sum(b0_mask))
            n_dwi = int(np.sum(~b0_mask))

            best = None
            best_score = -1
            for name, cand in candidates:
                n = int(cand.shape[0])
                score = 0
                if n == len(bvals_arr):
                    score = 3
                elif n_dwi > 0 and n == n_dwi:
                    score = 2
                elif n_b0 > 0 and n == n_b0:
                    score = 1
                if score > best_score or (score == best_score and best is not None and n > best[1].shape[0]):
                    best_score = score
                    best = (name, cand)

            if best is not None:
                _, cand = best
                if bvals.size > 0 and n_dwi > 0 and cand.shape[0] == n_dwi:
                    full = np.zeros((len(bvals_arr), 3), dtype=float)
                    full[~b0_mask] = cand[:n_dwi]
                    bvecs = full
                elif cand.shape[0] == len(bvals_arr):
                    bvecs = cand
                elif n_b0 > 0 and cand.shape[0] == n_b0:
                    full = np.zeros((len(bvals_arr), 3), dtype=float)
                    full[b0_mask] = cand[:n_b0]
                    bvecs = full
        if bvecs is None:
            # fallback to the largest candidate
            _, cand = max(candidates, key=lambda item: item[1].shape[0])
            bvecs = cand

    if bvecs is None:
        bvecs = np.zeros((0, 3), dtype=float)

    num_dirs = bvecs.shape[0]
    if num_dirs == 0 and bvals.size > 0:
        num_dirs = bvals.size
        bvecs = np.zeros((num_dirs, 3), dtype=float)

    if bvals.size == 0:
        global_bval = _get("PVM_DwBVal") or _get("PVM_DwBval") or 0
        bvals = np.full(num_dirs, float(global_bval), dtype=float)
    else:
        bvals = np.asarray(bvals).reshape(-1)
        if bvals.size == 1 and num_dirs > 1:
            bvals = np.full(num_dirs, float(bvals[0]), dtype=float)

    if len(bvals) != num_dirs:
        if num_dirs > len(bvals) and num_dirs % len(bvals) == 0:
            rep = int(num_dirs // len(bvals))
            bvals = np.repeat(bvals, rep, axis=0)
        else:
            min_len = min(len(bvals), num_dirs)
            bvals = bvals[:min_len]
            bvecs = bvecs[:min_len]
            num_dirs = min_len

    norms = np.linalg.norm(bvecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    bvecs = bvecs / norms

    return bvals, bvecs


def get_imaging_dwell(acqp, method):
    """Get readout dwell time in seconds.
    
    Attempts to read from ACQ_RxFilterInfo in acqp, falls back to
    computing from PVM_EffSWh.
    
    Parameters
    ----------
    acqp : dict-like
        Acquisition parameters.
    method : dict-like
        Method parameters.
    
    Returns
    -------
    float
        Dwell time in seconds.
    """
    try:
        rx = acqp.get_value("ACQ_RxFilterInfo")
        if isinstance(rx, (list, tuple)) and len(rx) >= 3:
            return float(rx[2]) * 1e-6
    except Exception:
        pass

    return 1.0 / float(method.get_value("PVM_EffSWh"))


def read_navigator_params(method):
    """Extract navigator acquisition parameters from method.
    
    Parameters
    ----------
    method : dict-like
        Method parameters from Bruker dataset.
    
    Returns
    -------
    nav_points : int
        Number of readout points per navigator echo.
    nav_swh : float
        Spectral width of navigator in Hz.
    """
    return (
        int(method.get_value("PVM_DriftCompNavPoints")),
        float(method.get_value("PVM_DriftCompNavSWh")),
    )
