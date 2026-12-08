"""Load a trained model and predict a recommendation from review text."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import torch

from experiments.data.tokenizer import MAX_TOKENS, PAD_ID, UNK_ID, tokenize
from experiments.models.lstm import ReviewLSTM


ROOT = Path(__file__).resolve().parents[2]
LABELS = {0: 'not recommended', 1: 'recommended'}


def load_lstm(checkpoint_path, vocabulary_path, device='cpu'):
    device = torch.device(device)
    if device.type == 'cpu':
        torch.set_num_threads(2)
    vocabulary = json.loads(vocabulary_path.read_text(encoding='utf-8'))
    if (vocabulary.get('<PAD>') != PAD_ID or vocabulary.get('<UNK>') != UNK_ID
            or any(type(value) is not int for value in vocabulary.values())
            or set(vocabulary.values()) != set(range(len(vocabulary)))):
        raise ValueError('Vocabulary must have consecutive IDs with PAD=0 and UNK=1.')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    with vocabulary_path.open('rb') as stream:
        vocabulary_hash = file_digest(stream, 'sha256').hexdigest()
    if (checkpoint['vocabulary_size'] != len(vocabulary)
            or checkpoint['vocabulary_sha256'] != vocabulary_hash):
        raise ValueError('Vocabulary does not match this checkpoint. Use its original vocabulary.json.')
    model = ReviewLSTM(len(vocabulary)).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, vocabulary, checkpoint


@torch.inference_mode()
def predict_lstm(text, model, vocabulary):
    tokens = tokenize(text)[:MAX_TOKENS]
    if not tokens:
        raise ValueError('Review text must contain at least one token.')
    device = next(model.parameters()).device
    ids = torch.tensor([[vocabulary.get(token, UNK_ID) for token in tokens]], device=device)
    lengths = torch.tensor([len(tokens)], dtype=torch.long)
    model.eval()
    logit = model(ids, lengths)
    probability = torch.sigmoid(logit).item()
    label = int(logit.item() >= 0)
    return {'recommended_probability': probability, 'predicted_label': label,
            'recommendation': LABELS[label], 'retained_tokens': len(tokens)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--text', required=True, help='Review to classify.')
    parser.add_argument('--model', choices=('lstm', 'tfidf'), default='lstm')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'outputs/lstm/best.pt')
    parser.add_argument('--vocabulary', type=Path, default=ROOT / 'data/partitions/vocabulary.json')
    parser.add_argument('--tfidf-model', type=Path, default=ROOT / 'outputs/tfidf/model.joblib')
    args = parser.parse_args()
    try:
        if not tokenize(args.text):
            raise ValueError('Review text must contain at least one token.')
        if args.model == 'lstm':
            model, vocabulary, _ = load_lstm(args.checkpoint, args.vocabulary)
            result = predict_lstm(args.text, model, vocabulary)
        else:
            import joblib
            model = joblib.load(args.tfidf_model)
            class_index = list(model.classes_).index(1)
            probability = float(model.predict_proba([args.text])[0, class_index])
            label = int(model.predict([args.text])[0])
            result = {'recommended_probability': probability, 'predicted_label': label,
                      'recommendation': LABELS[label]}
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
