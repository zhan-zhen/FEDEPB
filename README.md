# FEDEPB

Federated Evidential Diagnosis with Embedding Prototypes and Boundary Learning
for open-set bearing fault diagnosis. The training scripts calibrate a rejection
threshold from known-class validation windows and evaluate it on a separate
test set containing both known and unknown faults.

This repository provides the FEDEPB training and evaluation implementation,
task definitions, and data preparation scripts for CWRU and Paderborn University
(PU). The six JSON files in `task_configs/` describe the reference tasks and
their sample counts. The scripts generate local NumPy archives from the original
datasets.

## Environment

Run the commands from the repository root with Python 3.10 in a virtual
environment. Install the dependencies with `python -m pip install -r requirements.txt`.
Pass `--device cpu` to a training command to run on the CPU, or `--device cuda`
with a compatible CUDA-enabled PyTorch installation.

## Prepare the data

**CWRU.** Download the normal baseline and 12 kHz drive-end fault recordings
at 1 hp from the [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter/download-data-file).
Place `98.mat`, `106.mat`, `170.mat`, `210.mat`, `131.mat`, `198.mat`, `235.mat`,
`119.mat`, `186.mat`, and `223.mat` in `data/raw/cwru/1hp/`.

```text
python export_task_os.py --known_classes 0,1,2,7 --out_dir data/processed/os_task_a_npz_1024
python export_task_os.py --known_classes 0,1,2,7,8 --out_dir data/processed/os_task_b_npz_1024
python export_task_os.py --known_classes 0,1,2,4,7,8 --out_dir data/processed/os_task_c_npz_1024
```

**PU.** Download the `N15_M07_F10` recordings from the [Paderborn University Bearing Data Center](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/data-sets-and-download).
Place repetitions `1` through `6` for `K001`, `KI21`, `KA04`, and `KB23` in
`data/raw/pu/`. Use the original filenames, for example `N15_M07_F10_K001_1.mat`.
The full file list is in `task_configs/pu-a.json` under `source_files`. Use the
data under the [provider's CC BY-NC 4.0 terms](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter),
and cite Christian Lessmeier, James Kuria Kimotho, Detmar Zimmer, and Walter
Sextro, *Condition Monitoring of Bearing Damage in Electromechanical Drive
Systems by Using Motor Current Signals of Electric Motors*, PHM Europe, 2016.
Run the three-task export in the order below to preserve the seeded sampling
sequence. The exporter resamples the vibration channel from 64 kHz to 12 kHz.

```text
python export_task_pu_os.py --tasks pu_os_i pu_os_ii pu_os_iii
```

## Train and evaluate

The commands below run one seed per task. Each writes metrics and training
artifacts to its own directory under `runs/`. For additional repetitions,
change both `--seed` and `--out_dir`.

```text
python train_edl_proto_mixup.py --client_npz_dir data/processed/os_task_a_npz_1024 --out_dir runs/cwru-os-a-42 --seed 42 --input_domain fft_mag --threshold_margin 2.0 --mixup_weight 0.05 --kl_lambda_min 0.05 --select_start_round 60
python train_edl_proto_mixup.py --client_npz_dir data/processed/os_task_b_npz_1024 --out_dir runs/cwru-os-b-42 --seed 42 --input_domain fft_mag --threshold_margin 2.0 --mixup_weight 0.05 --kl_lambda_min 0.05 --select_start_round 60
python train_edl_proto_mixup.py --client_npz_dir data/processed/os_task_c_npz_1024 --out_dir runs/cwru-os-c-42 --seed 42 --input_domain fft_mag --threshold_margin 2.0 --mixup_weight 0.05 --kl_lambda_min 0.05 --select_start_round 60
python train_edl_proto_mixup_pu.py --client_npz_dir data/processed/pu_os_task_i_npz_1024_12k --out_dir runs/pu-a-42 --seed 42 --pu_preset pu12_boundary
python train_edl_proto_mixup_pu.py --client_npz_dir data/processed/pu_os_task_ii_npz_1024_12k --out_dir runs/pu-b-42 --seed 42 --pu_preset pu12_boundary
python train_edl_proto_mixup_pu.py --client_npz_dir data/processed/pu_os_task_iii_npz_1024_12k --out_dir runs/pu-c-42 --seed 42 --pu_preset pu3_mixed
```

The CWRU commands use samplewise standardization of the log spectra. The PU
commands use the task-specific presets implemented in the PU entry point and
leave the log spectra without that extra normalization step. To check the
pipeline quickly, append `--comm_rounds 1 --epochs_local 1 --select_start_round 1 --no-save_artifacts`
to a command and choose a separate `--out_dir` for the check.
