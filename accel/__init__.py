"""Shared library for the layer-adaptive precision and sparsity project.

Modules:
    config    - fixed experiment settings taken from the progress report
    utils     - CLI arguments, device setup, JSON helpers
    data      - SST-2 loading, disjoint calibration/sensitivity subsets, loaders
    model     - checkpoint loading and the 72 target linear layers
    sparsity  - 2:4 magnitude masks and PyTorch semi-structured conversion
    quant     - INT8 fake quantization (QuantLinear) and percentile calibration
    assign    - applying a per-layer configuration to a model
    evaluate  - accuracy and cross-entropy loss
    bench     - latency (CUDA events), memory, and power/energy measurement
"""
