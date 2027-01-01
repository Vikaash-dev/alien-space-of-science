"""Test whether frozen pre-cutoff scores recover atom sets published later.

Every k-atom set of the frozen vocabulary is scored with models trained only on
papers up to the cutoff year, standardized over the whole pool and ranked for
each beta. A hit is an exact match with the atom set of a later paper. Targets
are grouped as recurring (some earlier paper has exactly this set), exact-new
(none has), strictly novel (the atoms never appear together in an earlier
paper), and the least available third of all and of exact-new targets. No LLM
calls.
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

from generation.temporal_identity import candidate_identity, load_scores, save_scores, validate_scores
from generation.vocabulary_identity import vocabulary_fingerprint, check_vocabulary


def paper_atom_sets(clusters, cutoff):
    """Atom sets of papers up to and after the cutoff year."""
    atoms, years = defaultdict(set), {}
    for row in clusters['atom_assignments']:
        paper_id, year = row['paper_id'], row.get('venue_year')
        if year is None:
            raise ValueError(f"Unknown publication year for {paper_id}")
        if paper_id in years and years[paper_id] != year:
            raise ValueError(f"Conflicting publication years for {paper_id}")
        years[paper_id] = year
        if row['cluster'] != -1:
            atoms[row['paper_id']].add(int(row['cluster']))
    earlier = {p: frozenset(a) for p, a in atoms.items() if years[p] <= cutoff}
    later = {p: frozenset(a) for p, a in atoms.items() if p not in earlier}
    return earlier, later


def find_targets(earlier, later, k):
    """Distinct k-atom sets of later papers, labelled against earlier papers."""
    exact = set(earlier.values())
    together = {frozenset(c) for s in earlier.values() for c in combinations(sorted(s), k)}
    papers = defaultdict(list)
    for paper_id, atoms in later.items():
        if len(atoms) == k:
            papers[atoms].append(paper_id)
    return [dict(atoms=sorted(s), papers=sorted(papers[s]), recurring=s in exact,
                 strictly_novel=s not in together)
            for s in sorted(papers, key=sorted)]


def score_candidates(args, candidates, vocabulary_id):
    import torch
    from generation.sample import score_sets_coherence
    from generation.scoring import load_author_embeddings, load_availability_model, load_model, score_sets_alien
    device = args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu')
    coherence_model, coherence_mapping = load_model(str(args.coherence_model))
    coherence_model.to(device).eval()
    availability_model, availability_mapping = load_availability_model(str(args.availability_model))
    availability_model.to(device).eval()
    atom_ids = {a for c in candidates for a in c}
    for mapping in (coherence_mapping, availability_mapping):
        if {int(c) for c in mapping.raw['cluster_to_token_id']} != atom_ids:
            raise ValueError('The models were not trained on this atom vocabulary')
        if not check_vocabulary(mapping.raw, vocabulary_id, allow_legacy=args.allow_legacy_vocabulary):
            print('Warning: legacy checkpoint vocabulary identity is unverified', file=sys.stderr)
    authors, _ = load_author_embeddings(str(args.availability_model))
    coherence = score_sets_coherence(candidates, coherence_model, coherence_mapping,
                                     device=device, batch_size=args.batch_size)
    unavailability = score_sets_alien(candidates, availability_model, availability_mapping,
                                      author_embeddings=authors.to(device), device=device,
                                      batch_size=args.batch_size, top_k_authors=args.tt_top_k)
    return coherence, unavailability


def _zscore(x):
    std = x.std()
    return (x - x.mean()) / std if std > 0 else np.zeros_like(x)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clusters', type=Path, default=Path('data/temporal/clusters_2024.json'))
    p.add_argument('--coherence-model', type=Path, default=Path('models/temporal_coherence_model'))
    p.add_argument('--availability-model', type=Path, default=Path('models/temporal_availability_model'))
    p.add_argument('--scores', type=Path, help='Reuse saved candidate scores instead of the models')
    p.add_argument('--allow-legacy-vocabulary', action='store_true', help='Explicitly allow checkpoints without vocabulary identity')
    p.add_argument('--allow-legacy-scores', action='store_true', help='Explicitly trust unversioned released scores')
    p.add_argument('--max-venue-year', type=int, default=2024)
    p.add_argument('--k', type=int, default=3, help='Atoms per set')
    p.add_argument('--top-k', type=int, nargs='+', default=[1000, 10000])
    p.add_argument('--betas', type=float, nargs='+', default=[round(0.1 * i, 1) for i in range(11)])
    p.add_argument('--output-dir', type=Path, default=Path('results/temporal'))
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--tt-top-k', type=int, default=10)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = p.parse_args()

    clusters = json.loads(args.clusters.read_text())
    atom_ids = sorted(int(c) for c in clusters['clusters'])
    if not 1 <= args.k <= len(atom_ids):
        p.error('--k must be between 1 and the vocabulary size')
    count = math.comb(len(atom_ids), args.k)
    if any(not 1 <= top <= count for top in args.top_k):
        p.error('--top-k must be between 1 and the candidate count')
    if any(not math.isfinite(beta) or not 0 <= beta <= 1 for beta in args.betas):
        p.error('--betas must be in [0, 1]')
    if args.tt_top_k < 1 or args.batch_size < 1:
        p.error('Batch size and author top-k must be positive')
    identity = candidate_identity(clusters, args.max_venue_year, args.k, args.tt_top_k)
    candidates = list(combinations(atom_ids, args.k))
    index = {frozenset(c): i for i, c in enumerate(candidates)}
    targets = find_targets(*paper_atom_sets(clusters, args.max_venue_year), args.k)

    if args.scores:
        try:
            coherence, unavailability, verified = load_scores(
                args.scores, identity, args.allow_legacy_scores)
        except (ValueError, KeyError, OSError) as exc:
            p.error(str(exc))
        if not verified:
            print("Warning: legacy candidate score identity is unverified", file=sys.stderr)
    else:
        coherence, unavailability = score_candidates(args, candidates,
                                                     vocabulary_fingerprint(clusters, args.max_venue_year))
        validate_scores(coherence, unavailability, count)
        verified = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_scores(args.output_dir / 'candidate_scores.npz', coherence, unavailability,
                identity if verified else None)

    def least_available_third(group):
        ordered = sorted(group, key=lambda i: (unavailability[i], candidates[i]))
        return np.array(np.array_split(ordered, 3)[2], dtype=int)

    rows = np.array([index[frozenset(t['atoms'])] for t in targets], dtype=int)
    exact_new = np.array([not t['recurring'] for t in targets], dtype=bool)
    groups = {
        'all': rows,
        'recurring': rows[~exact_new],
        'exact_new': rows[exact_new],
        'strictly_novel': rows[np.array([t['strictly_novel'] for t in targets], dtype=bool)],
        'least_available': least_available_third(rows),
        'least_available_new': least_available_third(rows[exact_new]),
    }

    n = len(candidates)
    z_coherence, z_unavailability = _zscore(coherence), _zscore(unavailability)
    results = []
    for beta in args.betas:
        order = np.argsort(-((1 - beta) * z_coherence + beta * z_unavailability), kind='stable')
        for top_k in args.top_k:
            selected = np.zeros(n, dtype=bool)
            selected[order[:top_k]] = True
            for name, group in groups.items():
                hits = int(selected[group].sum())
                expected = len(group) * top_k / n
                results.append(dict(beta=beta, top_k=top_k, group=name, targets=len(group), hits=hits,
                                    enrichment=hits / expected if expected else 0.0,
                                    p_value=float(hypergeom.sf(hits - 1, n, len(group), top_k))))

    counts = {name: len(group) for name, group in groups.items()}
    summary = dict(candidates=n, max_venue_year=args.max_venue_year, k=args.k,
                   later_papers=sum(len(t['papers']) for t in targets), targets=counts,
                   score_identity_verified=verified)
    (args.output_dir / 'targets.json').write_text(json.dumps(targets, indent=1))
    (args.output_dir / 'results.json').write_text(json.dumps(dict(summary=summary, results=results), indent=2))

    print(f"{n:,} candidate sets; {counts['all']:,} later targets ({counts['recurring']:,} recurring, "
          f"{counts['exact_new']:,} exact-new, {counts['strictly_novel']:,} strictly novel)")
    print('Hits (enrichment over random):')
    names = list(groups)
    for top_k in args.top_k:
        print(f"\nTop {top_k:,}\n{'beta':>5}" + ''.join(f'{name:>20}' for name in names))
        for beta in args.betas:
            cells = {r['group']: r for r in results if r['beta'] == beta and r['top_k'] == top_k}
            print(f'{beta:>5.1f}' + ''.join(
                f"{cells[g]['hits']:>11,} ({cells[g]['enrichment']:5.1f}x)" for g in names))
    print(f'\nSaved {args.output_dir}/results.json, targets.json and candidate_scores.npz', file=sys.stderr)


if __name__ == '__main__':
    main()
