"""Plot training loss, validation loss, and validation macro-F1."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def plot_history(history_path, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    history = json.loads(history_path.read_text(encoding='utf-8'))
    records = list(history['epochs'])
    if 'continuation' in history:
        records.insert(0, history['continuation']['starting_epoch'])
    if not records:
        raise ValueError('History contains no epochs.')
    epochs = [record['epoch'] for record in records]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
    axes[0].plot(epochs, [r['train']['loss'] for r in records], 'o-', label='Training')
    axes[0].plot(epochs, [r['validation']['loss'] for r in records], 's--', label='Validation')
    axes[0].set(ylabel='Binary cross-entropy loss', title='Training and validation loss')
    axes[0].legend()
    axes[1].plot(epochs, [r['validation']['macro_f1'] for r in records], 'o-')
    selected = next(r for r in records if r['epoch'] == history['best_epoch'])
    axes[1].scatter([selected['epoch']], [selected['validation']['macro_f1']],
                    s=130, facecolors='none', edgecolors='black', label='Selected checkpoint')
    axes[1].set(ylabel='Validation macro-F1', title='Checkpoint selection')
    axes[1].legend()
    for axis in axes:
        axis.set_xlabel('Epoch')
        axis.set_xticks(epochs)
        axis.grid(alpha=0.2)
        if 'continuation' in history:
            axis.axvline(epochs[0] + 0.5, color='gray', linestyle=':')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, default=ROOT / 'outputs/lstm/history.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/training_curve.png')
    args = parser.parse_args()
    try:
        plot_history(args.history, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'{error}\n')
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
