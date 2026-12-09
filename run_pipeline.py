"""Run data cleaning, splitting, model training, evaluation, and plotting."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'data/dataset.csv')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs')
    parser.add_argument('--sample-size', type=int, default=100_000)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--max-steps', type=int, help='Training batches per epoch; use only for smoke checks.')
    parser.add_argument('--skip-cleaning', action='store_true', help='Reuse an existing audit and cleaned CSV.')
    parser.add_argument('--skip-prepare', action='store_true', help='Reuse existing prepared partitions.')
    args = parser.parse_args()
    if args.sample_size < 20 or args.epochs < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error('Sample size must be at least 20; epochs and max-steps must be positive.')
    dataset = args.dataset.resolve()
    data = args.data_dir.resolve()
    output = args.output_dir.resolve()
    audit = data / 'audit'
    partitions = data / 'partitions'
    if not args.skip_cleaning and not dataset.is_file():
        parser.error(f'Download the dataset first and place it at {dataset}, or pass --dataset PATH.')
    if not args.skip_prepare and partitions.exists():
        parser.error('Partitions already exist. Use --skip-prepare or a new --data-dir.')
    if any((output / name).exists() for name in ('lstm', 'tfidf')):
        parser.error('Model output directories already exist. Choose a new --output-dir.')

    def run(module, *arguments):
        command = [sys.executable, '-m', module, *map(str, arguments)]
        print(f'Running {module}', flush=True)
        subprocess.run(command, cwd=ROOT, check=True)

    try:
        if not args.skip_cleaning:
            for action in ('audit', 'clean'):
                run('experiments.data.audit_data', action, '--source', dataset,
                    '--local', audit, '--summary', audit)
        if not args.skip_prepare:
            run('experiments.data.prepare_data', '--cleaned', audit / 'cleaned_reviews.csv',
                '--output-dir', partitions, '--size', args.sample_size, '--seed', 413)
        run('experiments.training.train_tfidf', '--data-dir', partitions,
            '--run-dir', output / 'tfidf')
        train_args = ['--data-dir', partitions, '--run-dir', output / 'lstm',
                      '--epochs', args.epochs, '--device', args.device]
        if args.max_steps is not None:
            train_args.extend(['--max-steps', args.max_steps])
        run('experiments.training.train_lstm', *train_args)
        run('experiments.evaluation.evaluate', '--data-dir', partitions,
            '--checkpoint', output / 'lstm/best.pt', '--tfidf-model', output / 'tfidf/model.joblib',
            '--output', output / 'test_metrics.json')
        run('experiments.evaluation.plots', '--history', output / 'lstm/history.json',
            '--output', output / 'training_curve.png')
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error
    print(f'Completed. Results are in {output}')


if __name__ == '__main__':
    main()
