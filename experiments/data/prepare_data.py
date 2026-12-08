"""Prepare reproducible, grouped partitions from the project's cleaned Steam CSV."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from experiments.data.tokenizer import MAX_TOKENS, PAD_ID, UNK_ID, VOCAB_SIZE, tokenize


ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / 'data'


@dataclass
class Review:
    source_row: int
    text: str
    label: int


def sample_reviews(cleaned, size, rng):
    reservoirs = {0: [], 1: []}
    counts = Counter()
    previous_row = 0
    csv.field_size_limit(100_000_000)
    with cleaned.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'source_row', 'review_text', 'review_score'}.issubset(reader.fieldnames or []):
            raise ValueError('Expected source_row, review_text, and review_score in the cleaned CSV.')
        for row in reader:
            source_row = int(row['source_row'])
            text = row['review_text']
            score = row['review_score']
            if source_row <= previous_row or not text or not text.strip() or score not in ('-1', '1'):
                raise ValueError(f'Invalid cleaned review at source row {source_row}.')
            previous_row = source_row
            label = int(score == '1')
            reservoir = reservoirs[label]
            counts[label] += 1
            if len(reservoir) < size:
                reservoir.append(Review(source_row, text, label))
            else:
                slot = rng.randrange(counts[label])
                if slot < size:
                    reservoir[slot] = Review(source_row, text, label)

    total = sum(counts.values())
    if total < size:
        raise ValueError(f'Requested {size:,} reviews, but the cleaned CSV contains {total:,}.')
    positive = round(size * counts[1] / total)
    quotas = {0: size - positive, 1: positive}
    if min(quotas.values()) < 10:
        raise ValueError('Increase the sample size so each class can appear in all three partitions.')

    splits = {'train': [], 'validation': [], 'test': []}
    for label, quota in quotas.items():
        sampled = rng.sample(reservoirs[label], quota)
        holdout = round(quota / 10)
        splits['train'].extend(sampled[:-2 * holdout])
        splits['validation'].extend(sampled[-2 * holdout:-holdout])
        splits['test'].extend(sampled[-holdout:])
    return splits, counts


def add_training_counts(reviews, frequencies):
    truncated = 0
    for review in reviews:
        tokens = tokenize(review.text)
        frequencies.update(tokens)
        truncated += len(tokens) > MAX_TOKENS
    return truncated


def encode(text, vocabulary):
    return tuple(vocabulary.get(token, UNK_ID) for token in tokenize(text)[:MAX_TOKENS])


def load_inspected_texts(sample_path, conflict_path):
    sample = json.loads(sample_path.read_text(encoding='utf-8'))
    texts = [row['review_text'] for row in sample]
    if conflict_path.is_file():
        conflicts = json.loads(conflict_path.read_text(encoding='utf-8'))
        texts.extend(row['review_text'] for group in conflicts for row in group['examples'].values())
    return texts


def checksum(path):
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_overlap(splits, inspected):
    frequencies = Counter()
    truncated = add_training_counts(splits['train'], frequencies)

    # Moving matching holdouts to training can change the vocabulary and introduce
    # new matches. Repeat until training membership and its vocabulary are stable.
    while True:
        ranked = sorted(frequencies, key=lambda token: (-frequencies[token], token))
        vocabulary = {'<PAD>': PAD_ID, '<UNK>': UNK_ID}
        vocabulary.update((token, index) for index, token in enumerate(ranked[:VOCAB_SIZE], 2))
        train_keys = {encode(review.text, vocabulary) for review in splits['train']}
        promoted = []
        for name in ('validation', 'test'):
            keep = []
            for review in splits[name]:
                if encode(review.text, vocabulary) in train_keys:
                    promoted.append(review)
                else:
                    keep.append(review)
            splits[name] = keep
        if not promoted:
            break
        splits['train'].extend(promoted)
        truncated += add_training_counts(promoted, frequencies)

    blocked = {encode(review.text, vocabulary) for review in splits['validation']}
    blocked.update(encode(text, vocabulary) for text in inspected)
    test = []
    for review in splits['test']:
        if encode(review.text, vocabulary) in blocked:
            splits['validation'].append(review)
        else:
            test.append(review)
    splits['test'] = test

    for name, reviews in splits.items():
        if {review.label for review in reviews} != {0, 1}:
            raise ValueError(f'The {name} partition lost a class after grouping. Try a larger sample.')
    return vocabulary, truncated


def write_outputs(output, splits, vocabulary, summary, rng):
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ('source_row', 'review_text', 'label', 'token_ids', 'length')
    with TemporaryDirectory(dir=output.parent) as staging:
        staged = Path(staging) / 'partitions'
        staged.mkdir()
        for name, reviews in splits.items():
            rng.shuffle(reviews)
            with (staged / f'{name}.csv').open('w', encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                for review in reviews:
                    ids = encode(review.text, vocabulary)
                    writer.writerow((review.source_row, review.text, review.label,
                                     json.dumps(ids, separators=(',', ':')), len(ids)))
        for name, data in (('vocabulary', vocabulary), ('summary', summary)):
            (staged / f'{name}.json').write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
            )
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cleaned', type=Path, default=LOCAL / 'audit' / 'cleaned_reviews.csv')
    parser.add_argument('--audit-sample', type=Path,
                        help='Raw review_sample.json generated by the audit beside the cleaned CSV.')
    parser.add_argument('--output-dir', type=Path, default=LOCAL / 'partitions')
    parser.add_argument('--size', type=int, default=100_000)
    parser.add_argument('--seed', type=int, default=413)
    args = parser.parse_args()
    if args.size < 20:
        parser.error('--size must be at least 20.')
    if args.output_dir.exists():
        parser.error('Output directory already exists. Use a new --output-dir to preserve saved splits.')
    sample_path = args.audit_sample or args.cleaned.with_name('review_sample.json')
    conflict_path = sample_path.with_name('conflict_examples.json')
    try:
        inspected = load_inspected_texts(sample_path, conflict_path)
        rng = Random(args.seed)
        splits, cleaned_counts = sample_reviews(args.cleaned, args.size, rng)
        vocabulary, truncated = resolve_overlap(splits, inspected)
        summary = {
            'seed': args.seed,
            'sample_size': args.size,
            'input_sha256': {path.name: checksum(path)
                             for path in (args.cleaned, sample_path, conflict_path) if path.is_file()},
            'cleaned_label_counts': dict(cleaned_counts),
            'partitions': {
                name: {'rows': len(reviews), 'label_counts': dict(Counter(r.label for r in reviews))}
                for name, reviews in splits.items()
            },
            'max_tokens': MAX_TOKENS,
            'vocabulary_size_including_special_tokens': len(vocabulary),
            'training_reviews_truncated': truncated,
            'inspected_examples_checked_for_test_overlap': len(inspected),
        }
        write_outputs(args.output_dir.absolute(), splits, vocabulary, summary, rng)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
