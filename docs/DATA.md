# Data and checkpoint requirements

No raw data, normalization arrays, checkpoints, or training histories are included in this code package. Public download locations and licensing remain to be arranged by the author. A private GitHub repository is not a public data archive. Do not describe this package as a complete public reproducibility release until access is actually provided.

The portable launcher expects an external DATA_ROOT containing:

```
Multivariate_4DVAR/state_bank_v0/2022/urma_fivevar_YYYYMMDD.npz
Multivariate_4DVAR/state_bank_v0/2023/urma_fivevar_YYYYMMDD.npz
Multivariate_3DVAR/prepared_data_annette_final/fivevar_obs_bank_YYYYMM_v4.npz
dataset_temperature_2023_corrected/oklahoma_grid_static.npz
```

For fixed-checkpoint reproduction also provide:

```
Multivariate_3DVAR/prepared_data_annette_final/normalization_training_202201_202302.npz
```

Under OUTPUT_ROOT, provide these selected checkpoints and histories:

```
gnn_vit_direct_annette_final_v1/best_checkpoint.pt       # epoch 96
gnn_vit_kan_q_annette_final_v1/best_checkpoint.pt         # epoch 89
gnn_vit_kan_q_ps_annette_final_v1/best_checkpoint.pt      # epoch 75
```

Each corresponding directory should contain training_history.csv for learning curves. last_checkpoint.pt is needed only for resuming a training run, not selected-model evaluation. It contains optimizer/scheduler state. Do not substitute final checkpoints for the selected best checkpoints.

State arrays: background and analysis are hourly arrays with channel order t,q,u,v,ps; each hourly field has shape (5,171,331). Daily files also contain channels and timestamps. Units are K, kg/kg, m/s, m/s, Pa. Observation banks carry per-variable hour_index, value, lat, lon arrays, ps_alt, and optional wind_assimilation_raw_index used by the adapter. Static data require terrain, grid_lat, grid_lon of shape (171,331). Normalization requires training-period provenance and per-variable background, innovation, and target moments as saved by the trainer.

Training: January 2022–February 2023 (10,176 hours). Validation: March–June 2023 (2,928 hours). Independent evaluation: July–December 2023 (4,416 hours). Supply all monthly corrected v4 observation banks and daily states for the operation requested. The direct adapter creates virtual sample tokens; intermediate hourly NPZ samples are not required.

The supplied geometry script includes a temperature-only GRIB preprocessing workflow requiring wgrib2. Its imported geometry functions do not invoke that workflow. Scripts that produced the full corrected five-variable observation banks and daily states have not been supplied here. Accordingly, this release starts from prepared state/observation banks; it is not a complete raw-observation-to-bank pipeline.

Keep accurate URMA/NOAA provenance and the manuscript funding acknowledgement even though the repository belongs to the author's personal account. Confirm applicable permissions/licenses before selecting a repository license or redistributing source datasets. Code licensing has not been selected in this package.
