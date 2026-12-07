"""Compare matched SISSO selections; never fits or changes a model."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
import gzip
from itertools import zip_longest
import json
import math
from pathlib import Path
import statistics

from selection_records import canonical, file_sha, leaves, normalize_tree
from feature_labels import label


def write_csv(path, rows):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def family(name):
    return 'recursion' if name.startswith(('Diff_RS_ZB_', 'Ratio_RS_ZB_')) else 'atomic'


def latex(node):
    op = node[0]
    if op == 'feature':
        return label(node[1]).strip('$')
    a = latex(node[1])
    b = latex(node[2]) if len(node) == 3 else None
    if op in {'add', 'sub'}:
        return r'\left(' + a + ('+' if op == 'add' else '-') + b + r'\right)'
    if op == 'abd':
        return r'\left|' + a + '-' + b + r'\right|'
    if op == 'mult':
        return r'\left(' + a + r'\right)\left(' + b + r'\right)'
    if op == 'div':
        return r'\frac{' + a + '}{' + b + '}'
    if op == 'inv':
        return r'\frac{1}{' + a + '}'
    if op in {'sq', 'cb'}:
        return r'\left(' + a + r'\right)^{' + ('2' if op == 'sq' else '3') + '}'
    if op in {'sqrt', 'cbrt'}:
        return (r'\sqrt{' if op == 'sqrt' else r'\sqrt[3]{') + a + '}'
    if op == 'nexp':
        return r'\exp\left(-' + a + r'\right)'
    return '\\' + op + r'\left(' + a + r'\right)'


def primary_rows(rows, arm, dataset, level, dimension, available, used, term_counts):
    case = (dataset, level, dimension)
    for name in rows:
        available[(arm,) + case][name] += 1
    feature_set = set().union(*(leaves(term) for term in term_counts))
    used[(arm,) + case].update(feature_set)
    return feature_set


def verify_published(control, term_counts, primary_counts):
    primary_checks = term_checks = 0
    for dataset in ['D1', 'D2']:
        folder = control / dataset / 'results'
        saved = {}
        with (folder / 'SISSO_PRIMARY_SELECTION_FREQUENCIES.csv').open() as stream:
            for row in csv.DictReader(stream):
                key = ('with_sfs', dataset, int(row['level']), int(row['dimension']))
                assert int(row['total']) == 3000 * int(row['dimension'])
                assert primary_counts[key][row['feature']] == int(row['count']), (key, row)
                assert math.isclose(float(row['fraction']), int(row['count']) / int(row['total']), abs_tol=1e-14)
                saved[(key, row['feature'])] = int(row['count'])
                primary_checks += 1
        for key, counter in primary_counts.items():
            if key[:2] == ('with_sfs', dataset):
                for name, count in counter.items():
                    assert saved[(key, name)] == count, (key, name)
        for dimension in [2, 3]:
            expected = Counter()
            with (folder / f'SISSO_{dimension}D_TERM_FREQUENCIES.csv').open() as stream:
                for row in csv.DictReader(stream):
                    term = normalize_tree(ast.literal_eval(row['expression_tree']))
                    expected[term] += int(row['count'])
                    term_checks += 1
            actual = Counter()
            for level in range(9):
                actual.update(term_counts[('with_sfs', dataset, level, dimension)])
            assert actual == expected, (dataset, dimension, len(actual), len(expected))
            assert sum(actual.values()) == 27000 * dimension
    return dict(published_primary_rows_reproduced=primary_checks,
                published_symbolic_rows_reproduced=term_checks,
                all_published_screened_counters_match=True)


def summarize_ensembles(output):
    """Distinguish per-member changes from shared vocabulary across many fits."""
    audit = json.loads((output / 'COMPARISON_VERIFIED.json').read_text())
    assert audit['passed']
    for name, digest in audit['output_sha256'].items():
        assert file_sha(output / name) == digest, name
    ensembles = {}
    count = 0
    with gzip.open(output / 'MATCHED_MEMBERS.csv.gz', 'rt') as stream:
        for row in csv.DictReader(stream):
            key = (row['dataset'], int(row['level']), int(row['dimension']), int(row['split']))
            if key not in ensembles:
                ensembles[key] = [set(), set(), set()]
            before = set(json.loads(row['primaries_with_sfs']))
            after = set(json.loads(row['primaries_without_sfs']))
            assert int(row['same_primary_set']) == int(before == after)
            assert math.isclose(float(row['primary_jaccard']), len(before & after) / len(before | after), abs_tol=1e-14)
            assert set(json.loads(row['gained_primaries'])) == after - before
            assert set(json.loads(row['lost_primaries'])) == before - after
            assert int(row['same_symbolic_set']) <= int(row['same_primary_set'])
            member = int(row['member'])
            assert member not in ensembles[key][2]
            ensembles[key][0].update(before)
            ensembles[key][1].update(after)
            ensembles[key][2].add(member)
            count += 1
    assert count == 108000 and len(ensembles) == 5400
    rows = []
    grouped = defaultdict(list)
    for (dataset, level, dimension, split), (before, after, members) in sorted(ensembles.items()):
        assert members == set(range(20))
        row = dict(dataset=dataset, level=level, dimension=dimension, split=split,
                   with_sfs_features=len(before), without_sfs_features=len(after), shared=len(before & after),
                   union=len(before | after), primary_jaccard=len(before & after) / len(before | after),
                   same_primary_union=int(before == after),
                   with_sfs_primary_union=canonical(sorted(before)), without_sfs_primary_union=canonical(sorted(after)))
        rows.append(row)
        grouped[(dataset, level, dimension)].append(row)
    write_csv(output / 'ENSEMBLE_PRIMARY_OVERLAP_BY_SPLIT.csv', rows)
    summary = []
    for (dataset, level, dimension), group in sorted(grouped.items()):
        assert len(group) == 150
        summary.append(dict(dataset=dataset, level=level, dimension=dimension, ensembles=150,
                            mean_primary_union_jaccard=statistics.mean(row['primary_jaccard'] for row in group),
                            SD_primary_union_jaccard=statistics.pstdev(row['primary_jaccard'] for row in group),
                            same_primary_union_fraction=statistics.mean(row['same_primary_union'] for row in group),
                            mean_with_sfs_feature_count=statistics.mean(row['with_sfs_features'] for row in group),
                            mean_without_sfs_feature_count=statistics.mean(row['without_sfs_features'] for row in group)))
    write_csv(output / 'ENSEMBLE_PRIMARY_OVERLAP_BY_LEVEL.csv', summary)
    vocabulary = []
    with (output / 'PRIMARY_FEATURE_FREQUENCIES.csv').open() as stream:
        by_case = defaultdict(lambda: [set(), set()])
        for row in csv.DictReader(stream):
            key = (row['dataset'], int(row['level']), int(row['dimension']))
            for i, arm in enumerate(['with_sfs', 'without_sfs']):
                if int(row[arm + '_term_count']):
                    by_case[key][i].add(row['feature'])
    def vocabulary_row(dataset, dimension, level, before, after):
        return dict(dataset=dataset, dimension=dimension, level=level,
                    with_sfs_features=len(before), without_sfs_features=len(after), shared=len(before & after),
                    union=len(before | after), feature_vocabulary_jaccard=len(before & after) / len(before | after),
                    only_with_sfs=canonical(sorted(before - after)), only_without_sfs=canonical(sorted(after - before)))
    for (dataset, level, dimension), (before, after) in sorted(by_case.items()):
        vocabulary.append(vocabulary_row(dataset, dimension, level, before, after))
    write_csv(output / 'FEATURE_VOCABULARY_BY_LEVEL.csv', vocabulary)
    all_nine = []
    ensemble_all_nine = []
    for dataset in ['D1', 'D2']:
        for dimension in [2, 3]:
            before = set().union(*(by_case[(dataset, level, dimension)][0] for level in range(9)))
            after = set().union(*(by_case[(dataset, level, dimension)][1] for level in range(9)))
            all_nine.append(vocabulary_row(dataset, dimension, 'all_nine', before, after))
            group = [row for row in rows if row['dataset'] == dataset and row['dimension'] == dimension]
            assert len(group) == 1350
            ensemble_all_nine.append(dict(dataset=dataset, dimension=dimension, ensembles=1350,
                mean_primary_union_jaccard=statistics.mean(row['primary_jaccard'] for row in group),
                same_primary_union_fraction=statistics.mean(row['same_primary_union'] for row in group),
                mean_with_sfs_feature_count=statistics.mean(row['with_sfs_features'] for row in group),
                mean_without_sfs_feature_count=statistics.mean(row['without_sfs_features'] for row in group)))
    write_csv(output / 'FEATURE_VOCABULARY_ALL_NINE.csv', all_nine)
    write_csv(output / 'ENSEMBLE_PRIMARY_OVERLAP_ALL_NINE.csv', ensemble_all_nine)
    filenames = ['ENSEMBLE_PRIMARY_OVERLAP_BY_SPLIT.csv','ENSEMBLE_PRIMARY_OVERLAP_BY_LEVEL.csv',
                 'FEATURE_VOCABULARY_BY_LEVEL.csv','FEATURE_VOCABULARY_ALL_NINE.csv','ENSEMBLE_PRIMARY_OVERLAP_ALL_NINE.csv']
    receipt = dict(passed=True, matched_rows_independently_checked=108000, twenty_member_ensembles_checked=5400,
                   source=file_sha(output / 'MATCHED_MEMBERS.csv.gz'), code_sha256=file_sha(__file__),
                   outputs={name:file_sha(output / name) for name in filenames},
                   scope='Set union across20 members, and vocabulary used anywhere across3000 or27000 models; unweighted selection, not predictive attribution')
    (output / 'ENSEMBLE_SUMMARIES_VERIFIED.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('Ensemble unions and global feature vocabularies verified.', flush=True)


def run(with_path, without_path, specification, control, output):
    output.mkdir(parents=True, exist_ok=True)
    spec = json.loads(specification.read_text())
    for path in [with_path, without_path]:
        audit = json.loads(path.with_suffix('.audit.json').read_text())
        assert audit['passed'] and audit['models'] == 108000 and audit['archives'] == 18
        assert audit['records_sha256'] == file_sha(path)
        assert audit['specification_sha256'] == file_sha(specification)
        assert audit['extractor_sha256'] == file_sha(Path(__file__).with_name('selection_records.py'))
    headers = {}
    terms = defaultdict(Counter)
    counts = defaultdict(Counter)
    available = defaultdict(Counter)
    used = defaultdict(Counter)
    categories = defaultdict(Counter)
    per_split = defaultdict(list)
    cases = Counter()
    checked_archives = []
    fieldnames = ['dataset', 'level', 'dimension', 'split', 'member',
                  'available_with_sfs', 'available_without_sfs',
                  'primaries_with_sfs', 'primaries_without_sfs', 'gained_primaries', 'lost_primaries',
                  'gained_primaries_excluded_by_sfs', 'gained_primaries_available_before',
                  'full_pool_uses_feature_excluded_by_sfs',
                  'primary_jaccard', 'same_primary_set', 'shared_symbolic_terms',
                  'symbolic_term_overlap', 'symbolic_jaccard', 'same_symbolic_set']
    models = 0
    with gzip.open(with_path, 'rt') as before, gzip.open(without_path, 'rt') as after, \
            gzip.open(output / 'MATCHED_MEMBERS.csv.gz', 'wt', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator='\n')
        writer.writeheader()
        for raw_a, raw_b in zip_longest(before, after):
            assert raw_a is not None and raw_b is not None
            a, b = json.loads(raw_a), json.loads(raw_b)
            assert a['type'] == b['type']
            for key in ['dataset', 'level']:
                assert a[key] == b[key]
            dataset, level = a['dataset'], a['level']
            if a['type'] == 'archive':
                for key in ['compound_ids', 'feature_names', 'raw_values_sha256', 'targets_sha256', 'native']:
                    assert a[key] == b[key], (dataset, level, key, a[key], b[key])
                assert a['protocol_sha256'] == spec['protocol_sha256']['with_sfs']
                assert b['protocol_sha256'] == spec['protocol_sha256']['without_sfs']
                headers[(dataset, level)] = a['feature_names']
                checked_archives.append(dict(dataset=dataset, level=level,
                                             with_sfs_sha256=a['archive_sha256'],
                                             without_sfs_sha256=b['archive_sha256'],
                                             raw_values_sha256=a['raw_values_sha256'],
                                             targets_sha256=a['targets_sha256'], native=a['native']))
                continue
            if a['type'] == 'audit':
                assert a['models_per_dimension'] == b['models_per_dimension'] == {'2': 3000, '3': 3000}
                assert a['outer_tests_sha256'] == b['outer_tests_sha256']
                assert all(b['units'][name] == unit for name, unit in a['units'].items())
                print('Matched all model identities, values and units:', dataset, level, flush=True)
                continue
            assert a['type'] == 'model'
            for key in ['dimension', 'split', 'member', 'fit', 'validation', 'test']:
                assert a[key] == b[key], (dataset, level, key, a[key], b[key])
            dimension = a['dimension']
            case = (dataset, level, dimension)
            cases[case] += 1
            names = headers[(dataset, level)]
            primary_sets = []
            symbolic_sets = []
            sizes = []
            pools = []
            for arm, row in [('with_sfs', a), ('without_sfs', b)]:
                key = (arm,) + case
                mask = int(row['available'], 16)
                assert mask >> len(names) == 0
                pool = [name for i, name in enumerate(names) if mask & (1 << i)]
                pools.append(set(pool))
                basis = [normalize_tree(term) for term in row['terms']]
                assert len(basis) == len(set(basis)) == dimension
                symbolic_sets.append(set(basis))
                feature_set = primary_rows(pool, arm, dataset, level, dimension, available, used, basis)
                assert feature_set <= set(pool)
                primary_sets.append(feature_set)
                sizes.append(len(pool))
                for term in basis:
                    selected = leaves(term)
                    terms[key][term] += 1
                    counts[key].update(selected)
                    kinds = {family(name) for name in selected}
                    category = 'mixed' if len(kinds) == 2 else ('atomic_only' if 'atomic' in kinds else 'recursion_only')
                    categories[key][category] += 1
            common_features = primary_sets[0] & primary_sets[1]
            union_features = primary_sets[0] | primary_sets[1]
            common_terms = symbolic_sets[0] & symbolic_sets[1]
            row = dict(dataset=dataset, level=level, dimension=dimension, split=a['split'], member=a['member'],
                       available_with_sfs=sizes[0], available_without_sfs=sizes[1],
                       primaries_with_sfs=canonical(sorted(primary_sets[0])),
                       primaries_without_sfs=canonical(sorted(primary_sets[1])),
                       gained_primaries=canonical(sorted(primary_sets[1] - primary_sets[0])),
                       lost_primaries=canonical(sorted(primary_sets[0] - primary_sets[1])),
                       gained_primaries_excluded_by_sfs=canonical(sorted(primary_sets[1] - pools[0])),
                       gained_primaries_available_before=canonical(sorted((primary_sets[1] - primary_sets[0]) & pools[0])),
                       full_pool_uses_feature_excluded_by_sfs=int(bool(primary_sets[1] - pools[0])),
                       primary_jaccard=len(common_features) / len(union_features),
                       same_primary_set=int(primary_sets[0] == primary_sets[1]),
                       shared_symbolic_terms=len(common_terms), symbolic_term_overlap=len(common_terms) / dimension,
                       symbolic_jaccard=len(common_terms) / len(symbolic_sets[0] | symbolic_sets[1]),
                       same_symbolic_set=int(symbolic_sets[0] == symbolic_sets[1]))
            writer.writerow(row)
            per_split[case + (a['split'],)].append({k:v for k,v in row.items() if k not in
                ['primaries_with_sfs', 'primaries_without_sfs', 'gained_primaries', 'lost_primaries',
                 'gained_primaries_excluded_by_sfs', 'gained_primaries_available_before']})
            models += 1
    assert len(checked_archives) == 18 and models == 108000 and len(cases) == 36
    assert set(cases.values()) == {3000} and len(per_split) == 5400
    publication = verify_published(control, terms, counts)
    print('All existing screened feature/formula counters reproduced exactly.', flush=True)
    summaries = []
    split_rows = []
    averaged = ['primary_jaccard', 'same_primary_set', 'symbolic_term_overlap', 'symbolic_jaccard', 'same_symbolic_set',
                'available_with_sfs', 'available_without_sfs', 'full_pool_uses_feature_excluded_by_sfs']
    for case in sorted(cases):
        split_values = []
        for split in range(150):
            rows = per_split[case + (split,)]
            assert len(rows) == 20 and {row['member'] for row in rows} == set(range(20))
            value = dict(dataset=case[0], level=case[1], dimension=case[2], split=split)
            value.update({key:statistics.mean(row[key] for row in rows) for key in averaged})
            split_rows.append(value)
            split_values.append(value)
        row = dict(dataset=case[0], level=case[1], dimension=case[2], members=3000, outer_splits=150)
        for key in averaged:
            row['mean_' + key] = statistics.mean(value[key] for value in split_values)
            row['SD_split_mean_' + key] = statistics.pstdev(value[key] for value in split_values)
        summaries.append(row)
    write_csv(output / 'OVERLAP_BY_LEVEL.csv', summaries)
    write_csv(output / 'OVERLAP_BY_SPLIT.csv', split_rows)
    primary = []
    pooled = []
    usage = []
    for dataset in ['D1', 'D2']:
        for dimension in [2, 3]:
            for level in range(9):
                names = headers[(dataset, level)]
                left = ('with_sfs', dataset, level, dimension)
                right = ('without_sfs', dataset, level, dimension)
                for name in names:
                    assert available[right][name] == 3000
                    row = dict(dataset=dataset, level=level, dimension=dimension, feature=name, family=family(name),
                               terms_per_arm=3000 * dimension, members_per_arm=3000)
                    for arm, key in [('with_sfs', left), ('without_sfs', right)]:
                        n_available = available[key][name]
                        row[arm + '_available_members'] = n_available
                        row[arm + '_members_using'] = used[key][name]
                        row[arm + '_term_count'] = counts[key][name]
                        row[arm + '_term_fraction'] = counts[key][name] / (3000 * dimension)
                        row[arm + '_member_fraction'] = used[key][name] / 3000
                        row[arm + '_term_fraction_when_available'] = None if not n_available else counts[key][name] / (n_available * dimension)
                    row['term_fraction_change'] = row['without_sfs_term_fraction'] - row['with_sfs_term_fraction']
                    primary.append(row)
                for arm, key in [('with_sfs', left), ('without_sfs', right)]:
                    assert sum(terms[key].values()) == sum(categories[key].values()) == 3000 * dimension
                    for category in ['atomic_only', 'recursion_only', 'mixed']:
                        usage.append(dict(dataset=dataset, level=level, dimension=dimension, arm=arm,
                                          category=category, count=categories[key][category],
                                          total=3000 * dimension, fraction=categories[key][category] / (3000 * dimension)))
            for name in headers[(dataset, 8)]:
                eligible = sum(name in headers[(dataset, level)] for level in range(9))
                row = dict(dataset=dataset, dimension=dimension, feature=name, family=family(name), eligible_levels=eligible,
                           denominator=27000 * dimension, averaging='All9 levels; zero for ineligible levels')
                for arm in ['with_sfs', 'without_sfs']:
                    total = sum(counts[(arm, dataset, level, dimension)][name] for level in range(9))
                    row[arm + '_count'] = total
                    row[arm + '_fraction'] = total / (27000 * dimension)
                    row[arm + '_fraction_over_eligible_levels'] = total / (3000 * dimension * eligible)
                row['fraction_change'] = row['without_sfs_fraction'] - row['with_sfs_fraction']
                pooled.append(row)
    write_csv(output / 'PRIMARY_FEATURE_FREQUENCIES.csv', primary)
    write_csv(output / 'PRIMARY_NINE_LEVEL_COMPARISON.csv', pooled)
    write_csv(output / 'ATOMIC_RECURSION_TERM_USAGE.csv', usage)
    term_rows = []
    top_rows = []
    for case in sorted(cases):
        left = terms[('with_sfs',) + case]
        right = terms[('without_sfs',) + case]
        ordered = sorted(set(left) | set(right), key=lambda term: (-max(left[term], right[term]), repr(term)))
        for position, term in enumerate(ordered):
            row = dict(dataset=case[0], level=case[1], dimension=case[2],
                       expression_tree=repr(term), latex=latex(term), primary_features=canonical(sorted(leaves(term))),
                       with_sfs_count=left[term], without_sfs_count=right[term],
                       denominator=3000 * case[2], with_sfs_fraction=left[term] / (3000 * case[2]),
                       without_sfs_fraction=right[term] / (3000 * case[2]),
                       fraction_change=(right[term] - left[term]) / (3000 * case[2]))
            term_rows.append(row)
            if position < 20:
                top_rows.append(row)
    write_csv(output / 'SYMBOLIC_TERM_COMPARISON.csv.gz', term_rows)
    write_csv(output / 'TOP_SYMBOLIC_TERMS.csv', top_rows)
    core_tables = ['MATCHED_MEMBERS.csv.gz', 'OVERLAP_BY_LEVEL.csv', 'OVERLAP_BY_SPLIT.csv',
                   'PRIMARY_FEATURE_FREQUENCIES.csv', 'PRIMARY_NINE_LEVEL_COMPARISON.csv',
                   'ATOMIC_RECURSION_TERM_USAGE.csv', 'SYMBOLIC_TERM_COMPARISON.csv.gz', 'TOP_SYMBOLIC_TERMS.csv']
    outputs = {name:file_sha(output / name) for name in core_tables}
    report = dict(passed=True, matched_model_pairs=models, dataset_level_dimension_groups=36,
                  verified_archive_pairs=18, identical_raw_inputs_targets_and_native_build=True,
                  identical_ordered_fitting_and_validation_memberships=True, identical_test_memberships=True,
                  matching_units_for_every_screened_available_feature=True, native_parameters_match_specification=True,
                  source_archives=checked_archives, counts=publication,
                  comparison_code_sha256=file_sha(__file__),
                  record_sha256={'with_sfs':file_sha(with_path), 'without_sfs':file_sha(without_path)},
                  output_sha256=outputs, new_native_searches=0, new_SFS=0, new_permutations=0,
                  existing_models_and_paper_assets_modified=False,
                  primary_frequency='One count per primary per selected symbolic term; per-level denominator3000*dimension',
                  overlap_SD='Population SD of150 split means, each over20 paired members; not independent-sample uncertainty',
                  weighting='Unweighted selection statistics; no claim of query-dependent ensemble contribution',
                  canonicalization='Normalize operator spellings; sort commutative operands; no broader algebraic equivalence',
                  limitation='Descriptive paired selection/stability analysis. Does not measure predictive or causal feature importance or independent-sample significance.')
    (output / 'COMPARISON_VERIFIED.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['source_archives','output_sha256']}, indent=2), flush=True)
    summarize_ensembles(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-sfs', type=Path, required=True)
    parser.add_argument('--without-sfs', type=Path, required=True)
    parser.add_argument('--specification', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.with_sfs, args.without_sfs, args.specification, args.control, args.output)
