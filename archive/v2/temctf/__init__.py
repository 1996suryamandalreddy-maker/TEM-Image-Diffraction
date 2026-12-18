"""temctf: TEM CTF and diffraction analysis for TEM-view Hackathon 2026 Challenge 1.9 (Version 2).

Modules
    config       paths, constants, seeds
    physics      electron wavelength, aberration function chi (TEM-view conventions), envelopes, astigmatism coords
    io           microscopy file loading (npz, npy, tiff, dm3/dm4/emd via rsciio, mrc, hdf5) and metadata
    spectrum     power-spectrum estimation, Bragg-spot masking, radial background
    blind        specimen-independent CTF fitter (V2)
    twin         TEM-view image-formation model, Fisher-scoring Poisson fit, hybrid fitter, compatibility test
    diffraction  blind diffraction identification + lattice fit (V2), twin diffraction model
    calibration  defocus-bias calibration models
    simulate     TEM-view (Node.js) dumps: exit waves, diffraction intensities
    scoring      official scorer wrapper + benchmark metrics
    pipeline     end-to-end analysis of a case with automatic method selection
"""
__version__ = "2.0.0"
