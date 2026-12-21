# Remaining release work

1. Inspect repository contents while private. The manuscript/cover-letter/reviewer private drafts are intentionally not included.
2. On Ursa, capture the actual venv package versions: python -m pip freeze > requirements_ursa.txt. Capture python --version and nvidia-smi as text. These files describe the current venv; label historical versions unknown if the environment changed after training.
3. Export the three full training_history.csv files, training-only normalization NPZ, and selected best_checkpoint.pt files at epochs A1=96, A2=89, A3=75. Choose an appropriate archival/release location for large assets; data manifests should include actual sizes and SHA-256 hashes. No placeholder download links are supplied.
4. Arrange access to daily states, corrected five-variable v4 observation banks, and static grid. Document source provenance and distribution terms. Full raw-data preparation scripts are not currently included.
5. Run the portable launcher's 16-case evaluation with archived selected checkpoints. Compare to the author-provided smoke log if matching precisely the same first 16 cases, batch size, precision, and GPU setup. Then run the full 4,416 cases and compare results with results/reference/independent_test_metrics.csv. Hardware/library numerical differences may occur; investigate material discrepancies.
6. Scan independent hours and generate paper maps; plot the actual history CSVs. The final composite figure assembly and architecture/schematic source scripts have not been supplied, so this repository does not claim to regenerate every manuscript figure pixel-for-pixel.
7. Choose an appropriate code license and confirm rights/terms for redistributed assets. No license has been assigned by the assistant.
8. Complete and review the journal-required AI-use disclosure. Identify unchanged original code and new repository utilities accurately.
9. Make repository and archived assets accessible to editors/reviewers and ultimately readers; verify links outside the owner's logged-in session. A private repository URL alone is insufficient as public availability.
10. Create an immutable tagged release after validation. If a DOI archive is used, cite its actual DOI in the manuscript once minted, not an invented or planned DOI.
11. Finalize the manuscript data/code availability statement to match the release actually provided. Retain accurate funding and NOAA/URMA provenance despite personal-account hosting.
