"""Reproducible full-data audit and conservative text-only cleaning (stdlib only).

Run `python -m experiments.data.audit_data audit`, inspect the local samples,
then run with `clean`. Raw data is never modified. All review text stays local.
"""
import argparse
import csv
import hashlib
import json
import pickle
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ['app_id', 'app_name', 'review_text', 'review_score', 'review_votes']
MASK = (1 << 32) - 1
EMITTED = 1 << 64
NORMALIZATION = 'lower-whitespace-v1'


def normalize(text):
    return ' '.join(text.lower().split())


def fingerprint(text):
    return hashlib.blake2b(text.encode('utf-8'), digest_size=16).digest()


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def records(source):
    csv.field_size_limit(100_000_000)
    with source.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f'Unexpected columns: {reader.fieldnames}')
        for number, row in enumerate(reader, 1):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f'Malformed CSV record {number}')
            yield number, row


class Stats:
    def __init__(self):
        self.rows = 0
        self.labels, self.games, self.missing = Counter(), Counter(), Counter()
        self.hist = Counter()
        self.by_label = {}

    def add(self, row):
        self.rows += 1
        label = row['review_score']
        self.labels[label] += 1
        self.games[row['app_id']] += 1
        for key, value in row.items():
            if not value.strip():
                self.missing[key] += 1
        length = len(row['review_text'].split())
        self.hist[length] += 1
        self.by_label.setdefault(label, Counter())[length] += 1

    def result(self):
        ordered = sorted(self.hist.items())

        def at(index):
            total = 0
            for length, count in ordered:
                total += count
                if total > index:
                    return length

        def quantile(percent):
            if not self.rows:
                return None
            position = (self.rows - 1) * percent / 100
            low = int(position)
            return at(low) + (at(min(low + 1, self.rows - 1)) - at(low)) * (position - low)

        return {
            'rows': self.rows, 'unique_app_ids': len(self.games),
            'label_counts': dict(self.labels),
            'missing_or_whitespace_only_by_column': dict(self.missing),
            'empty_reviews': self.hist[0],
            'word_count': {
                'definition': 'Python str.split(); whitespace-delimited words, not model tokens',
                'mean': sum(n*c for n, c in ordered) / self.rows if self.rows else None,
                'min': ordered[0][0] if ordered else None,
                'max': ordered[-1][0] if ordered else None,
                'percentiles': {str(p): quantile(p) for p in (25, 50, 75, 90, 95, 99)},
                'reviews_above_limit': {str(n): sum(c for k, c in ordered if k > n) for n in (128, 256, 512)},
                'histogram': dict(ordered),
                'histogram_by_label': {k: dict(sorted(v.items())) for k, v in self.by_label.items()},
            },
        }


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def audit(source, local, summary, seed=413, sample_size=200):
    rng = random.Random(seed)
    stats, groups, sample = Stats(), {}, []
    invalid = 0
    for number, row in records(source):
        stats.add(row)
        item = {'source_row': number, **row}
        if number <= sample_size:
            sample.append(item)
        else:
            slot = rng.randrange(number)
            if slot < sample_size:
                sample[slot] = item
        text = normalize(row['review_text'])
        label = row['review_score'].strip()
        if label not in ('1', '-1'):
            invalid += 1
        elif text:
            key = fingerprint(text)
            # Pack two 32-bit class counts into one integer to bound RAM use.
            groups[key] = groups.get(key, 0) + (1 if label == '1' else 1 << 32)
        if number % 1_000_000 == 0:
            print(f'Audited {number:,} rows', flush=True)
    duplicate_groups = duplicate_extra = conflict_groups = conflict_rows = eligible = 0
    conflicts = []
    for key, counts in groups.items():
        pos, neg = counts & MASK, counts >> 32
        n = pos + neg
        eligible += n
        duplicate_groups += n > 1
        duplicate_extra += n - 1
        if pos and neg:
            conflict_groups += 1
            conflict_rows += n
            conflicts.append((n, key, pos, neg))
    conflicts.sort(reverse=True)
    chosen = conflicts[:10]
    chosen += random.Random(seed).sample(conflicts[10:], min(10, len(conflicts[10:])))
    source_hash = sha256(source)
    result = {
        'source': str(source), 'source_sha256': source_hash,
        'normalization': NORMALIZATION,
        'seed': seed, 'sample_size': len(sample), 'raw': stats.result(),
        'invalid_label_rows': invalid,
        'duplicates': {
            'scope': 'Nonempty text with valid labels only; Python str.lower() then collapsed whitespace; BLAKE2b-128',
            'eligible_rows': eligible, 'unique_text_groups': len(groups),
            'repeated_text_groups': duplicate_groups,
            'occurrences_beyond_first': duplicate_extra,
            'conflicting_label_groups': conflict_groups, 'rows_in_conflicting_groups': conflict_rows,
            'consistent_duplicate_occurrences_beyond_first': duplicate_extra - (conflict_rows - conflict_groups),
        },
    }
    save_json(summary / 'audit_summary.json', result)
    save_json(local / 'review_sample.json', sorted(sample, key=lambda r: r['source_row']))
    save_json(local / 'conflict_selection.json', [
        {'fingerprint': key.hex(), 'rows': n, 'positive': pos, 'negative': neg}
        for n, key, pos, neg in chosen
    ])
    # Local cache only: never load an untrusted pickle or distribute it.
    with (local / 'groups.pkl').open('wb') as stream:
        pickle.dump({'source_sha256': source_hash, 'normalization': NORMALIZATION,
                     'groups': groups}, stream, protocol=5)
    print(json.dumps(result['duplicates'], indent=2), flush=True)
    return result


def clean(source, local, summary):
    source_hash = sha256(source)
    with (local / 'groups.pkl').open('rb') as stream:
        cache = pickle.load(stream)
    if cache['source_sha256'] != source_hash:
        raise ValueError('Source changed since audit; rerun audit')
    if cache.get('normalization') != NORMALIZATION:
        raise ValueError('Normalization policy changed since audit; rerun audit')
    groups = cache['groups']
    selections = json.loads((local / 'conflict_selection.json').read_text())
    examples = {x['fingerprint']: {**x, 'examples': {}} for x in selections}
    stats, removed = Stats(), Counter()
    output = local / 'cleaned_reviews.csv'
    if output.resolve() == source.resolve():
        raise ValueError('Output must differ from raw input')
    temporary = output.with_suffix('.csv.partial')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['source_row', 'text_fingerprint'] + FIELDS)
        writer.writeheader()
        total = 0
        for number, row in records(source):
            total = number
            label = row['review_score'].strip()
            text = normalize(row['review_text'])
            if label not in ('1', '-1'):
                removed['invalid_label'] += 1
                continue
            if not text:
                removed['empty_text'] += 1
                continue
            key = fingerprint(text)
            counts = groups[key]
            pos, neg = counts & MASK, (counts >> 32) & MASK
            if pos and neg:
                removed['conflicting_label_text'] += 1
                if key.hex() in examples:
                    examples[key.hex()]['examples'].setdefault(label, {'source_row': number, **row})
                continue
            if counts & EMITTED:
                removed['consistent_duplicate_beyond_first'] += 1
                continue
            groups[key] |= EMITTED
            row = {**row, 'review_text': text, 'review_score': label}
            writer.writerow({'source_row': number, 'text_fingerprint': key.hex(), **row})
            stats.add(row)
            if number % 1_000_000 == 0:
                print(f'Cleaning: reached source row {number:,}', flush=True)
    assert total == stats.rows + sum(removed.values())
    temporary.replace(output)
    result = {
        'source_sha256': source_hash, 'raw_rows': total,
        'normalization': NORMALIZATION,
        'removal_order': ['invalid_label', 'empty_text', 'conflicting_label_text', 'consistent_duplicate_beyond_first'],
        'removed_rows': {k: removed[k] for k in ('invalid_label', 'empty_text', 'conflicting_label_text', 'consistent_duplicate_beyond_first')},
        'cleaned': stats.result(), 'output_sha256': sha256(output),
        'policy': 'Lowercase with Python str.lower() and collapse whitespace before grouping. Drop invalid labels, empty text, and all conflicting-label text groups; retain first source row per remaining normalized text. Preserve punctuation and HTML entities; no language, minimum-length, or symbol filtering.',
    }
    save_json(summary / 'cleaning_summary.json', result)
    save_json(local / 'conflict_examples.json', list(examples.values()))
    print(json.dumps({'cleaned_rows': stats.rows, 'removed': dict(removed)}, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['audit', 'clean'])
    parser.add_argument('--source', type=Path, default=ROOT / 'data/dataset.csv')
    parser.add_argument('--local', type=Path, default=ROOT / 'data/audit')
    parser.add_argument('--summary', type=Path, default=ROOT / 'data/audit')
    args = parser.parse_args()
    args.local.mkdir(parents=True, exist_ok=True)
    args.summary.mkdir(parents=True, exist_ok=True)
    if args.action == 'audit':
        audit(args.source, args.local, args.summary)
    else:
        clean(args.source, args.local, args.summary)


if __name__ == '__main__':
    main()
