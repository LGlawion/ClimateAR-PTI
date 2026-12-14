"""
src/inference
-------------
dataset      : InferenceDataset — AWI input + ICON target for an hourly time range
sampler      : diffusion sampling of a batch (time steps or ensemble members) with temporal noise conditioning
postprocess  : residual add-back and inverse normalisation
temporal_reset : scheduled reset of the autoregressive state
"""
