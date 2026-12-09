"""Evaluate the saved LSTM and TF-IDF models on one prepared partition."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import joblib
import sklearn
import torch
from torch.utils.data import DataLoader

from experiments.evaluation.metrics import scores
from experiments.inference.predict import load_lstm
from experiments.models.lstm import collate_reviews, load_reviews as load_encoded_reviews
from experiments.models.tfidf import load_reviews
from experiments.training.train_lstm import validate


ROOT = Path(__file__).resolve().parents[2]


def evaluate(data_dir, checkpoint_path, tfidf_path, split):
    vocabulary_path = data_dir / 'vocabulary.json'
    model, vocabulary, checkpoint = load_lstm(checkpoint_path, vocabulary_path)
    path = data_dir / f'{split}.csv'
    reviews = load_encoded_reviews(path, len(vocabulary))
    batches = DataLoader(reviews, batch_size=64, collate_fn=collate_reviews)
    lstm_metrics = validate(model, batches, torch.nn.BCEWithLogitsLoss(), torch.device('cpu'))
    texts, labels = load_reviews(path)
    tfidf = joblib.load(tfidf_path)
    tfidf_metrics = scores(labels, tfidf.predict(texts))
    hashes = {}
    for source in (data_dir / 'train.csv', data_dir / 'validation.csv', path, vocabulary_path):
        with source.open('rb') as stream:
            hashes[source.name] = file_digest(stream, 'sha256').hexdigest()
    with checkpoint_path.open('rb') as stream:
        checkpoint_hash = file_digest(stream, 'sha256').hexdigest()
    return {
        'split': split,
        'rows': len(labels),
        'label_meanings': {'0': 'not recommended', '1': 'recommended'},
        'confusion_matrix_labels': [0, 1],
        'input_sha256': hashes,
        'lstm': {'selected_epoch': checkpoint['epoch'], 'checkpoint_sha256': checkpoint_hash,
                 'torch_version': str(torch.__version__), 'prediction_threshold': 0.5,
                 **lstm_metrics},
        'tfidf': {'scikit_learn_version': sklearn.__version__, **tfidf_metrics},
        'lstm_minus_tfidf_macro_f1': lstm_metrics['macro_f1'] - tfidf_metrics['macro_f1'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/partitions')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'outputs/lstm/best.pt')
    parser.add_argument('--tfidf-model', type=Path, default=ROOT / 'outputs/tfidf/model.joblib')
    parser.add_argument('--split', choices=('validation', 'test'), default='test')
    parser.add_argument('--output', type=Path, help='Defaults to outputs/<split>_metrics.json.')
    args = parser.parse_args()
    output = args.output or ROOT / 'outputs' / f'{args.split}_metrics.json'
    try:
        result = evaluate(args.data_dir, args.checkpoint, args.tfidf_model, args.split)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
