"""Train the Steam review LSTM and select checkpoints on validation macro-F1."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from experiments.evaluation.metrics import scores
from experiments.models.lstm import ReviewLSTM, collate_reviews, load_reviews


DATA = Path(__file__).resolve().parents[2] / 'data'
SEED = 413
BATCH_SIZE = 64
LEARNING_RATE = 0.001
PATIENCE = 2


def train_epoch(model, batches, loss_function, optimizer, device, max_steps):
    model.train()
    loss_sum = torch.zeros((), device=device)
    examples = 0
    steps = min(len(batches), max_steps) if max_steps else len(batches)
    start = perf_counter()
    for step, (tokens, lengths, labels) in enumerate(batches, 1):
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(tokens.to(device), lengths)
        loss = loss_function(logits, labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach() * len(labels)
        examples += len(labels)
        if step % 100 == 0 or step == steps:
            print(f'Training batch {step:,}/{steps:,}, loss {loss_sum.item() / examples:.4f}, '
                  f'{perf_counter() - start:.1f}s elapsed', flush=True)
        if step == steps:
            break
    return {'loss': loss_sum.item() / examples, 'batches': steps, 'rows': examples}


@torch.inference_mode()
def validate(model, batches, loss_function, device):
    model.eval()
    loss_sum = torch.zeros((), device=device)
    predictions, expected = [], []
    for tokens, lengths, labels in batches:
        logits = model(tokens.to(device), lengths)
        loss_sum += loss_function(logits, labels.to(device)) * len(labels)
        predictions.extend((logits >= 0).to(torch.int64).tolist())
        expected.extend(labels.to(torch.int64).tolist())
    return {'loss': loss_sum.item() / len(expected), **scores(expected, predictions)}


def load_continuation(run_dir, history):
    source = json.loads((run_dir / 'history.json').read_text(encoding='utf-8'))
    matching_keys = ('input_sha256', 'seed', 'vocabulary_size', 'trainable_parameters',
                     'batch_size', 'optimizer', 'learning_rate', 'loss', 'prediction_threshold')
    for key in matching_keys:
        if source.get(key) != history[key]:
            raise ValueError(f'Previous run has different {key}.')

    best_epoch = source.get('best_epoch')
    if not isinstance(best_epoch, int) or best_epoch < 1:
        raise ValueError('Previous run has no selected epoch.')
    candidates = source['epochs']
    if 'continuation' in source:
        candidates = [source['continuation']['starting_epoch'], *candidates]
    selected = next((result for result in candidates if result['epoch'] == best_epoch), None)
    if selected is None:
        raise ValueError('Previous run has no validation record for its selected epoch.')

    checkpoint = torch.load(run_dir / 'best.pt', weights_only=True, map_location='cpu')
    if (checkpoint.get('epoch') != best_epoch
            or checkpoint.get('validation_macro_f1') != selected['validation']['macro_f1']
            or checkpoint.get('vocabulary_size') != history['vocabulary_size']
            or checkpoint.get('vocabulary_sha256') != history['input_sha256']['vocabulary.json']):
        raise ValueError('Previous checkpoint does not match its history.')
    return checkpoint, selected


def save_checkpoint(run_dir, checkpoint):
    partial = run_dir / 'best.pt.partial'
    torch.save(checkpoint, partial)
    partial.replace(run_dir / 'best.pt')


def run(args):
    device_name = args.device
    if device_name == 'auto':
        device_name = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable in this PyTorch environment.')
    if device.type == 'cpu':
        torch.set_num_threads(2)
    torch.manual_seed(SEED)

    training_path = args.data_dir / 'train.csv'
    validation_path = args.data_dir / 'validation.csv'
    vocab_path = args.data_dir / 'vocabulary.json'
    vocabulary = json.loads(vocab_path.read_text(encoding='utf-8'))
    vocabulary_size = len(vocabulary)
    if (vocabulary.get('<PAD>') != 0 or vocabulary.get('<UNK>') != 1
            or set(vocabulary.values()) != set(range(vocabulary_size))):
        raise ValueError('Vocabulary must have consecutive IDs with PAD=0 and UNK=1.')
    train = load_reviews(training_path, vocabulary_size)
    validation = load_reviews(validation_path, vocabulary_size)
    model = ReviewLSTM(vocabulary_size).to(device)

    input_sha256 = {}
    for path in (training_path, validation_path, vocab_path):
        with path.open('rb') as source:
            input_sha256[path.name] = file_digest(source, 'sha256').hexdigest()
    history = {
        'seed': SEED,
        'device': str(device),
        'torch_version': str(torch.__version__),
        'training_rows_available': len(train),
        'validation_rows': len(validation),
        'input_sha256': input_sha256,
        'vocabulary_size': vocabulary_size,
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'batch_size': BATCH_SIZE,
        'optimizer': 'Adam',
        'learning_rate': LEARNING_RATE,
        'loss': 'BCEWithLogitsLoss',
        'prediction_threshold': 0.5,
        'requested_epochs': args.epochs,
        'max_steps_per_epoch': args.max_steps,
        'best_epoch': None,
        'epochs': [],
    }
    checkpoint = None
    start_epoch, best_f1, shuffle_seed = 0, -1.0, SEED
    if args.continue_from is not None:
        checkpoint, selected = load_continuation(args.continue_from, history)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = history['best_epoch'] = selected['epoch']
        best_f1 = selected['validation']['macro_f1']
        shuffle_seed = SEED + start_epoch
        torch.manual_seed(shuffle_seed)
        history['continuation'] = {
            'source_run': str(args.continue_from.resolve()),
            'starting_epoch': selected,
            'optimizer_state_restored': False,
            'rng_state_restored': False,
            'restart_seed': shuffle_seed,
        }
    history['shuffle_seed'] = shuffle_seed
    history['early_stopping_patience'] = PATIENCE
    train_batches = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_reviews,
                               generator=torch.Generator().manual_seed(shuffle_seed))
    validation_batches = DataLoader(validation, batch_size=BATCH_SIZE, collate_fn=collate_reviews)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.BCEWithLogitsLoss()

    args.run_dir.mkdir(parents=True, exist_ok=False)
    if checkpoint is not None:
        save_checkpoint(args.run_dir, checkpoint)
        print(f'Starting from epoch {start_epoch} (validation macro-F1 {best_f1:.4f}); '
              f'Adam state reset and training reseeded with {shuffle_seed}.', flush=True)
    print(f'{device}: {len(train):,} training rows, {len(validation):,} validation rows, '
          f'{history["trainable_parameters"]:,} trainable parameters', flush=True)
    last_epoch = start_epoch + args.epochs
    for epoch in range(start_epoch + 1, last_epoch + 1):
        start = perf_counter()
        training_result = train_epoch(model, train_batches, loss_function, optimizer, device, args.max_steps)
        validation_result = validate(model, validation_batches, loss_function, device)
        macro_f1 = validation_result['macro_f1']
        history['epochs'].append({'epoch': epoch, 'seconds': round(perf_counter() - start, 2),
                                  'train': training_result, 'validation': validation_result})
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            history['best_epoch'] = epoch
            save_checkpoint(args.run_dir, {
                'model_state_dict': model.state_dict(), 'vocabulary_size': vocabulary_size,
                'epoch': epoch, 'validation_macro_f1': macro_f1,
                'vocabulary_sha256': input_sha256[vocab_path.name],
            })
        stopped_early = epoch - history['best_epoch'] >= PATIENCE
        if stopped_early:
            history['stop_reason'] = 'patience_exhausted'
        elif epoch == last_epoch:
            history['stop_reason'] = 'epoch_limit'
        partial = args.run_dir / 'history.json.partial'
        partial.write_text(json.dumps(history, indent=2) + '\n', encoding='utf-8')
        partial.replace(args.run_dir / 'history.json')
        minority_recall = validation_result['per_class']['0']['recall']
        print(f'Epoch {epoch}: validation loss {validation_result["loss"]:.4f}, '
              f'macro-F1 {macro_f1:.4f}, not-recommended recall {minority_recall:.4f}, '
              f'accuracy {validation_result["accuracy"]:.4f}', flush=True)
        if stopped_early:
            print(f'Early stopping after {PATIENCE} epochs without higher validation macro-F1.', flush=True)
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA / 'partitions')
    parser.add_argument('--run-dir', type=Path, required=True, help='New directory for history and checkpoint.')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--epochs', type=int, default=1, help='Maximum epochs to run from the starting checkpoint.')
    parser.add_argument('--continue-from', type=Path, help='Warm start from the best checkpoint of a prior run.')
    parser.add_argument('--max-steps', type=int, help='Optional limit on training batches per epoch.')
    args = parser.parse_args()
    if args.epochs < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error('--epochs and --max-steps must be positive.')
    if args.run_dir.exists():
        parser.error('Run directory already exists. Choose a new path to preserve earlier artifacts.')
    try:
        run(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
