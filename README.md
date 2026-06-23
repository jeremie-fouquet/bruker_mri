# bruker_mri

`bruker_mri` is a lightweight Python package for working with Bruker MRI k-space data.
It supports loading raw Bruker datasets, inferring acquisition geometry, performing
image reconstruction, and saving results as NIfTI.

## Features

- Load Bruker raw k-space data and associated acquisition parameters.
- Extract imaging metadata such as matrix size, echo times, repetition time,
  and diffusion encoding.
- Infer a spatial affine transform from Bruker method parameters.
- Reconstruct multi-dimensional k-space into image-space volumes.
- Apply partial-Fourier padding, lowpass filtering, and B0 correction.
- Save reconstructed volumes to NIfTI files.

## Installation

Install from the package directory:

```bash
pip install .
```

Note on editable installs
------------------------

Legacy editable installs that relied on `setup.py develop` are being deprecated by
recent `pip` and `setuptools` releases. This repository includes a `pyproject.toml`
to enable PEP 517/518 builds. Recommended installation approaches:

- Standard install (recommended):

```bash
pip install .
```

- Editable install:

```bash
pip install -e .
```

Consult the `setuptools` and `pip` documentation for further guidance.

## Requirements

- Python 3.8+
- `numpy`
- `brukerapi`
- `nibabel`

## Usage

```python
import bruker_mri

raw, acqp, method = bruker_mri.load_bruker_file("/path/to/study", "rawdata.job0")
kspace = bruker_mri.reshape_imaging_kspace(method=method)
image = bruker_mri.ifft3c(kspace)
combined = bruker_mri.sos(image)
bruker_mri.save_nifti(combined, "output.nii.gz", method=method)
```

## API Reference

### I/O utilities

- `load_bruker_file(study, filename)`
  - Load raw Bruker k-space data and parameter dictionaries.
- `read_imaging_params(method)`
  - Extract encoding sizes, echo times, repetition time, slice order, and more.
- `read_diffusion_vectors(method)`
  - Extract diffusion b-values and gradient vectors.
- `get_imaging_dwell(acqp, method)`
  - Compute readout dwell time from acquisition or method parameters.
- `read_navigator_params(method)`
  - Read navigator acquisition parameters.
- `get_bruker_affine(method)`
  - Compute a 4×4 affine transform from Bruker spatial metadata.
- `save_nifti(volume, filename, affine=None, example_nifti=None, method=None)`
  - Save image data as NIfTI, optionally using or inferring an affine.

### Reconstruction utilities

- `reshape_imaging_kspace(raw, kyN=None, kzN=1, nEcho=1, nSlice=1, nDiffExp=1, method=None)`
  - Reshape raw k-space into imaging dimensions.
- `zpad_partialfourier(kspace, enc_steps1=None, method=None)`
  - Zero-pad partial-Fourier ky acquisitions.
- `lowpass_filter_kspace(kspace, cutoff, dims=(0, 1, 2), kernel="box")`
  - Apply a lowpass filter along selected k-space axes.
- `apply_b0_correction(kspace, df_img, dwell)`
  - Apply frequency-dependent phase correction.
- `ifft3c(kspace)`
  - Perform a centered 3D inverse FFT.
- `ifft2c(kspace)`
  - Perform a centered 2D inverse FFT.
- `sos(img)`
  - Compute sum-of-squares coil combination.

## License

This project is distributed under the MIT License.

