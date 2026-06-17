# KRONOS
KSZ Reconstruction Of Nonlinear Observables and Suppression

Emulator for the baryonic response from measurements of the kinematic Sunyaev-Zel'dovich (kSZ) effect from the template method. The emulator was trained on simulations from the FLAMINGO suite to recover the suppression in the nonlinear matter power spectrum from barynoic feedback. This code was based on the work of [Laguë _et al._ (2026)](https://journals.aps.org/prd/abstract/10.1103/tn2r-by6b). 

We provide an example notebook to show how to go from a template kSZ measurement using a galaxy survey to a prediction for scale-dependent suppression of matter power spectrum. This includes the trained emulator weights as well as the pre and post processing steps, following Fig. 4 of the original paper.

<img width="1512" height="666" alt="network-with-arrays" src="https://github.com/user-attachments/assets/2f4926da-6951-4546-b035-d60fd6775adf" />

Note: This code is under active development and has been validated only on the FLAMINGO suite for a restricted range of redshifts and galaxy distribubtions (HOD parameters). Using the emulator outside of its training range may degrade accuracy.
