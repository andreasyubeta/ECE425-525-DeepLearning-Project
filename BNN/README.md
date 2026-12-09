# BNN transformer

This variant starts from the trained FP32 SST-2 transformer and binarizes only the
query, key, and value projection weights during propagation. The underlying
parameters remain FP32 and are optimized with a clipped straight-through estimator.
All other transformer components remain FP32.

## Train

From the repository root:

```powershell
python BNN\Train.py
```

The best validation checkpoint is written to `streamlit_app/checkpoints/bnn.pt`
and can then be loaded by the Streamlit interface.

Useful options:

```powershell
python BNN\Train.py --epochs 5 --batch-size 64 --learning-rate 0.0001
```

The checkpoint records prediction metrics plus BNN-specific metadata including the
binary layers, binary-weight fraction, actual training-state size, and an estimated
1-bit Q/K/V deployment footprint.
