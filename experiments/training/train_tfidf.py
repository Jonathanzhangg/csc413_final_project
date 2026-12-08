"""Fit the TF-IDF baseline on training reviews and score validation reviews."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import joblib
import sklearn

from experiments.data.tokenizer import MAX_TOKENS
from experiments.evaluation.metrics import scores
from experiments.models.tfidf import build_model, load_reviews


ROOT = Path(__file__).resolve().parents[2]


def train(data_dir, run_dir):
    if run_dir.exists():
        raise ValueError('Run directory already exists. Choose a new path.')
    train_texts, train_labels = load_reviews(data_dir / 'train.csv')
    validation_texts, validation_labels = load_reviews(data_dir / 'validation.csv')
    model = build_model()
    model.fit(train_texts, train_labels)
    majority_label = int(train_labels.count(1) > train_labels.count(0))
    hashes = {}
    for name in ('train.csv', 'validation.csv'):
        with (data_dir / name).open('rb') as stream:
            hashes[name] = file_digest(stream, 'sha256').hexdigest()
    result = {
        'split': 'validation',
        'training_rows': len(train_labels),
        'validation_rows': len(validation_labels),
        'max_review_tokens': MAX_TOKENS,
        'scikit_learn_version': sklearn.__version__,
        'tfidf_vocabulary_size': len(model[0].vocabulary_),
        'logistic_regression': {'solver': 'lbfgs', 'C': 1.0, 'max_iter': 1000},
        'input_sha256': hashes,
        'label_meanings': {'0': 'not recommended', '1': 'recommended'},
        'confusion_matrix_labels': [0, 1],
        'majority_baseline': {
            'predicted_label': majority_label,
            **scores(validation_labels, [majority_label] * len(validation_labels)),
        },
        'tfidf_logistic_regression': scores(validation_labels, model.predict(validation_texts)),
    }
    run_dir.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, run_dir / 'model.joblib')
    (run_dir / 'validation_metrics.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/partitions')
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'outputs/tfidf')
    args = parser.parse_args()
    try:
        result = train(args.data_dir, args.run_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
