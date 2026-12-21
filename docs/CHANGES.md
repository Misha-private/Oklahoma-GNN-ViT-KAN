# Preparation changes

Original scientific files: unchanged. All uploaded source bytes and hashes are retained, including the original absolute Ursa paths and Slurm account directives.

Added: README, data/release/validation notes, unpinned requirements inventory, .gitignore, citation metadata, original-script SHA-256 manifest, and transcribed reference metrics/provenance.

Added tools/run_experiment.py: configures state, corrected observation-bank, static, and geometry-code paths before dispatching to original routines. It enforces corrected v4 banks and archived selected checkpoint epochs, protects existing training/evaluation outputs, and exposes training-only normalization, training, evaluation, scan, and maps operations. It does not modify the model mathematics. Because it is a new execution path, Ursa end-to-end validation remains required.

Added tools/plot_learning_curves.py: plots validation RMSE and training/validation objectives from actual history columns, optionally samples every five epochs plus each run endpoint, and reports minimum validation loss over all recorded epochs. Styling is new. It is not the source of the existing manuscript PDF figures.

Not added: data, checkpoints, normalization files, real histories, a code license, or claims of GPU reproduction. No repository publication has been performed.
