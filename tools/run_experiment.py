#!/usr/bin/env python3
"""Configure external data paths and invoke unchanged Oklahoma research scripts."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import runpy
import sys

REPO = Path(__file__).resolve().parents[1]
CODE = REPO / 'Multivariate_3DVAR/scripts_3dvar'
PLOTS = REPO / 'Multivariate_3DVAR/scripts_plots'
RUNS = {'A1':'gnn_vit_direct_annette_final_v1', 'A2':'gnn_vit_kan_q_annette_final_v1', 'A3':'gnn_vit_kan_q_ps_annette_final_v1'}
EPOCHS = {'A1':96, 'A2':89, 'A3':75}
ENTRIES = {'A1':'train_direct_gnn_vit_v1.py', 'A2':'train_direct_gnn_vit_kan_q_v1.py', 'A3':'train_direct_gnn_vit_kan_q_ps_v1.py'}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation', choices=['inventory','normalization','train','evaluate','scan','maps'])
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output-root', type=Path, default=REPO/'outputs')
    p.add_argument('--norm-file', type=Path)
    p.add_argument('--model', choices=list(RUNS), default='A1')
    p.add_argument('--epochs', type=int, default=5, help='Total target epoch, not additional epochs')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--max-cases', type=int, default=0, help='Evaluation/scan smoke-test limit; 0 means all')
    p.add_argument('--selection-csv', type=Path)
    p.add_argument('--overwrite', action='store_true', help='Allow reusing existing scan/map output paths')
    a = p.parse_args()
    if a.batch_size < 1 or a.workers < 0 or a.max_cases < 0 or a.epochs < 1:
        p.error('Invalid batch size, workers, case limit, or total epochs')
    if a.max_cases and a.operation not in ('evaluate','scan'):
        p.error('--max-cases is supported only for evaluate/scan')
    if a.resume and a.operation != 'train':
        p.error('--resume is supported only for train')
    return a


def configure(root):
    # Imports are delayed so --help works without scientific packages installed.
    sys.path.insert(0, str(CODE))
    import train_direct_gnn_vit_v1 as direct
    direct.ROOT = root
    direct.STATE = root/'Multivariate_4DVAR/state_bank_v0'
    direct.builder.ROOT = root
    direct.builder.STATE = direct.STATE
    direct.builder.OBS = root/'Multivariate_3DVAR/prepared_data_annette_final'
    direct.builder.STATIC = root/'dataset_temperature_2023_corrected/oklahoma_grid_static.npz'
    direct.builder.TEMP_SCRIPT = REPO/'correct_temp_obs/scripts/build_corrected_temperature_dataset_2023.py'
    # Match the final evaluation's strict v4 rule; no fallback to older banks.
    def corrected_bank(month):
        path = direct.builder.OBS/f'fivevar_obs_bank_{month}_v4.npz'
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    direct.builder.find_obs_bank = corrected_bank
    direct._cache['month'] = None
    direct._cache['date'] = None
    return direct


def required(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def dispatch(path, args):
    sys.argv = [str(path), *map(str,args)]
    runpy.run_path(str(path), run_name='__main__')


def check_paper_checkpoints(out):
    import torch
    result = {}
    for model, folder in RUNS.items():
        path = required(out/folder/'best_checkpoint.pt')
        # Load only checkpoints from this trusted research workflow.
        ck = torch.load(path, map_location='cpu', weights_only=False)
        if int(ck['epoch']) != EPOCHS[model]:
            raise ValueError(f'{model}: expected paper epoch {EPOCHS[model]}, got {ck["epoch"]}')
        result[model] = path
        del ck
    return result


def main():
    a = arguments()
    root = a.data_root.expanduser().resolve()
    out = a.output_root.expanduser().resolve()
    direct = configure(root)
    trainer = direct.trainer
    static = required(direct.builder.STATIC)
    norm = (a.norm_file.expanduser().resolve() if a.norm_file else
            root/'Multivariate_3DVAR/prepared_data_annette_final/normalization_training_202201_202302.npz')
    if a.operation == 'normalization':
        if norm.exists():
            raise FileExistsError(f'Refusing to replace normalization: {norm}')
        files, missing = trainer.discover(root/'Multivariate_3DVAR/monthly_samples_v0', trainer.TRAIN_MONTHS, require_complete=True)
        if missing or len(files) != 10176:
            raise ValueError('Training-only normalization requires all 10,176 cases')
        values = direct.direct_norm(files)
        norm.parent.mkdir(parents=True, exist_ok=True)
        trainer.save_norm(norm, values)
        print('Saved training-only normalization:', norm)
        return
    if a.operation in ('inventory','train'):
        model_out = out/RUNS[a.model]
        args = ['--mode', 'inventory' if a.operation == 'inventory' else 'train',
                '--samples-root',root/'Multivariate_3DVAR/monthly_samples_v0',
                '--static-file',static,'--output-root',model_out,'--norm-file',norm,
                '--epochs',a.epochs,'--batch-size',a.batch_size,'--num-workers',a.workers,
                '--gnn-layers',4,'--hidden-dim',64,'--patch-size',16,'--vit-dim',128,
                '--vit-depth',4,'--vit-heads',4,'--lr','2e-4','--weight-decay','1e-5',
                '--patience',8,'--grad-clip','1.0','--seed',42]
        if a.operation == 'train':
            required(norm)
            last = model_out/'last_checkpoint.pt'
            if a.resume:
                required(last)
                import torch
                ck = torch.load(last, map_location='cpu', weights_only=False)
                if int(ck['epoch']) >= a.epochs:
                    raise ValueError('Target epoch must exceed saved epoch')
                del ck
                args.append('--resume')
            elif last.exists() or (model_out/'best_checkpoint.pt').exists():
                raise FileExistsError('Fresh training refused: existing checkpoint in output directory')
        if a.model == 'A1':
            sys.argv = [str(CODE/ENTRIES['A1']),*map(str,args)]
            trainer.main()
        else:
            dispatch(CODE/ENTRIES[a.model],args)
        return
    required(norm)
    checkpoints = check_paper_checkpoints(out)
    common = ['--samples-root',root/'Multivariate_3DVAR/monthly_samples_v0',
              '--static-file',static,'--norm-file',norm,
              '--baseline-checkpoint',checkpoints['A1'], '--kan-checkpoint',checkpoints['A2'],
              '--batch-size',a.batch_size]
    if a.operation == 'evaluate':
        tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        dest = out/'reproduction_evaluation'/tag
        if a.max_cases:dest = dest/'smoke_test'
        dispatch(CODE/'evaluate_direct_gnn_vit_comparison_a1_a2_a3_v1.py',
                 [*common,'--kan-q-ps-checkpoint',checkpoints['A3'],'--output-root',dest,
                  '--num-workers',a.workers,'--warmup-batches',2,'--max-cases',a.max_cases])
    else:
        dest = out/('reproduction_scan' if a.operation=='scan' else 'reproduction_maps')
        if a.max_cases:dest = dest/'smoke_test'
        if dest.exists() and not a.overwrite:
            raise FileExistsError(f'Refusing to reuse {dest}; choose another output-root or explicitly --overwrite')
        args = [*common,'--a3-checkpoint',checkpoints['A3'],'--obs-root',direct.builder.OBS,
                '--mode',a.operation,'--output-root',dest,'--dpi',220]
        if a.operation == 'scan':args += ['--max-cases',a.max_cases]
        else:
            selection = a.selection_csv or out/'reproduction_scan/selected_cases.csv'
            args += ['--selection-csv',required(selection),'--variable','all']
        dispatch(PLOTS/'visualize_annette_paper_v2.py',args)


if __name__ == '__main__':
    main()
