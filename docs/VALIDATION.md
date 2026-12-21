# Repository preparation checks

Checked 20 December 2026:

* SHA-256 comparison confirms all 18 supplied original scripts were copied byte-for-byte; see original_script_manifest.json.
* All 16 Python files parse successfully, and all four shell launchers pass bash -n.
* New portable launcher's --help executes without importing PyTorch.
* Geometry module imports with installed NumPy/SciPy and builds the expected 171 x 331 grid.
* New learning-curve plotter runs on a temporary synthetic CSV fixture with unequal run lengths and five-epoch sampling. Both PDF/PNG pairs and the minimum-loss summary are produced; known fixture minima are reported correctly. This is functional testing only. Synthetic input/output is not distributed as research evidence.
* Local Python imports and the dynamically loaded geometry dependency have been inventoried.

Not checked in this preparation environment: importing/running the PyTorch model/trainer, portable-launcher end-to-end scientific execution, actual normalization recomputation, checkpoint state loading, GPU inference/timings, and exact reproduction of the paper figures. PyTorch, CUDA, original datasets, checkpoints, and real history CSVs were not present. Original Ursa job logs support the original workflow, not validation of the new portable launcher. Run the 16-case smoke test and full evaluation on Ursa before declaring the new path-configured workflow reproduced.

The library requirements are unpinned because the original environment export has not been supplied. Record python --version, python -m pip freeze, nvidia-smi, and hardware/driver details in a future archival release. Do not relabel this preparation environment as the training environment.
