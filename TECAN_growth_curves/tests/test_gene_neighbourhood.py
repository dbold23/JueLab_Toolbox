"""Tests for the gene-neighbourhood check (scripts/13_gene_neighbourhood.py)."""

import importlib.util
from pathlib import Path

import pandas as pd

_path = Path(__file__).parent.parent / 'scripts' / '13_gene_neighbourhood.py'
_spec = importlib.util.spec_from_file_location('gene_neighbourhood', _path)
gn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gn)


def _hits(rows):
    d = pd.DataFrame(rows, columns=['strain', 'sseqid', 'qseqid', 'start', 'end',
                                    'pident', 'qcov', 'bitscore', 'tier'])
    d['family'] = 'x'
    d['strand'] = '+'
    return d


def test_overlapping_hits_merge_into_one_locus():
    hits = _hits([
        ('S1', 'c1', 'A', 100, 1000, 40, 0.9, 200, 'superfamily'),
        ('S1', 'c1', 'B', 500, 1200, 35, 0.9, 150, 'superfamily'),
        ('S1', 'c1', 'C', 5000, 6000, 40, 0.9, 150, 'superfamily'),
    ])
    loci = gn.merge_loci(hits)
    assert len(loci) == 2
    first = loci.sort_values('start').iloc[0]
    assert (first.start, first.end) == (100, 1200)
    assert first.best_reference == 'A'
    assert first.n_references_hitting == 2


def test_orthologue_needs_characterised_identity_and_coverage():
    hits = _hits([
        ('S1', 'c1', 'A', 100, 1000, 95, 0.9, 500, 'characterised'),
        ('S1', 'c1', 'B', 9000, 9900, 95, 0.3, 100, 'characterised'),
        ('S1', 'c1', 'C', 20000, 20900, 95, 0.9, 500, 'superfamily'),
        ('S1', 'c1', 'D', 40000, 40900, 45, 0.9, 200, 'characterised'),
    ])
    loci = gn.merge_loci(hits).sort_values('start')
    assert loci.probable_orthologue.tolist() == [True, False, False, False]


def test_clusters_use_gap_between_loci():
    hits = _hits([
        ('S1', 'c1', 'A', 100, 1000, 40, 0.9, 200, 'superfamily'),
        ('S1', 'c1', 'B', 8000, 9000, 40, 0.9, 200, 'superfamily'),   # gap 7000
        ('S1', 'c1', 'C', 30000, 31000, 40, 0.9, 200, 'superfamily'), # gap 21000
        ('S1', 'c2', 'D', 9500, 9900, 40, 0.9, 200, 'superfamily'),   # other contig
    ])
    loci = gn.find_clusters(gn.merge_loci(hits), window=10000)
    clustered = loci[loci.cluster_id != '']
    assert sorted(clustered.best_reference) == ['A', 'B']


def test_tiers():
    assert gn.tier_of('sp|P0A433.1|OPD_SPHSA', '') == 'characterised'
    assert gn.tier_of('WEF25989.1', 'DNA mismatch repair protein MutT') == 'unrelated'
    assert gn.tier_of('QXF13303.1', 'carboxylesterase family protein') == 'superfamily'
