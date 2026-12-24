"""
Gene-neighbourhood check for the degradation-gene BLAST hits.

Asks, for each of the 30 sequenced strains: does a hit to a reference
degradation protein sit next to other degradation hits (a candidate gene
cluster), or alone? And is the hit close enough to a characterised enzyme
to be called an orthologue, or is it only a distant member of a large
enzyme superfamily?

Works only from the BLAST tables (format 6, which keep contig coordinates).
The assemblies themselves are not in the repository, so flanking genes that
are not among the 76 reference proteins (transposases, regulators,
transporters) cannot be seen. A "lone" hit here means "no other reference
hit within the window", not "no cluster".

Outputs (results/tables/Genomic_Analysis/):
  neighbourhood_loci.csv      one row per locus (overlapping hits merged)
  neighbourhood_clusters.csv  loci that sit within --window bp of another
  reference_protein_tiers.csv each reference protein, its tier, best hit
  neighbourhood_summary.csv   one row per strain

Usage:
    python scripts/13_gene_neighbourhood.py [--window 10000]
"""

import argparse
import glob
import json
import os

import pandas as pd

BLAST_COLS = ['qseqid', 'sseqid', 'pident', 'length', 'mismatch', 'gapopen',
              'qstart', 'qend', 'sstart', 'send', 'evalue', 'bitscore']

# Same filter as genomic_features.py, so loci match the April feature table.
EVALUE_MAX = 1e-10
PIDENT_MIN = 30.0

# Identity above which a hit to a characterised enzyme is treated as a
# probable functional orthologue. Enzyme function is rarely conserved below
# ~40% identity; 60% is a conservative call for hydrolases.
ORTHOLOGUE_PIDENT = 60.0
ORTHOLOGUE_QCOV = 0.70

# Each reference protein put in one tier by its own description.
#   characterised: an enzyme shown to act on a pesticide
#   superfamily:   a broad hydrolase family; a hit says little on its own
#   unrelated:     housekeeping or unrelated proteins that ended up in the
#                  reference set (e.g. a genome's whole protein list)
CHARACTERISED = {
    'sp|P0A433.1|OPD_SPHSA': 'OPD phosphotriesterase (organophosphates)',
    'pdb|3A4J|A': 'phosphotriesterase (organophosphates)',
    'pdb|3A3X|A': 'phosphotriesterase (organophosphates)',
    'pdb|3A3W|A': 'phosphotriesterase (organophosphates)',
    'pdb|1P9E|A': 'MPH methyl parathion hydrolase (organophosphates)',
    'pdb|1P9E|B': 'MPH methyl parathion hydrolase (organophosphates)',
    'pdb|8ZXG|A': 'paraoxonase (organophosphates)',
    'WP_015063462.1': 'OPH organophosphate hydrolase (organophosphates)',
    'PYD02464.1': 'aryldialkylphosphatase (organophosphates)',
    'OCC22257.1': 'aryldialkylphosphatase (organophosphates)',
    'OCC21814.1': 'phosphotriesterase (organophosphates)',
    'sp|C0LA90.1|PYRHY_SPHWJ': 'PytH pyrethroid hydrolase (pyrethroids)',
    'sp|Q52NW7.1|PYRHY_KLESP': 'EstP pyrethroid hydrolase (pyrethroids)',
    'ODP27570.1': 'pyrethroid hydrolase (pyrethroids)',
    'XXQ42250.1': 'cypermethrin hydrolase (pyrethroids)',
    'PQM27397.1': 'nitrilase (neonicotinoids)',
    'PQM29507.1': 'nitrilase (neonicotinoids)',
    'TFF53494.1': 'nitrile hydratase (neonicotinoids)',
    'sp|Q6XBH1.1|GPDQ_KLEAE': 'GpdQ phosphodiesterase (promiscuous on organophosphates)',
}
UNRELATED_KEYWORDS = [
    'MutT', 'aminoacyl-tRNA', 'heavy metal', 'glycoside hydrolase',
    'hydroxyisourate', 'phosphoglycolate', 'P1 family peptidase',
    'FixH', 'xanthine dehydrogenase', 'Serine/threonine phosphatase',
    'endonuclease', 'VOC family', 'hypothetical protein',
    'PHB depolymerase', 'dienelactone',
]


def read_fasta_lengths(path):
    lengths, name, n = {}, None, 0
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith('>'):
                if name:
                    lengths[name] = n
                name, n = line[1:].split()[0], 0
            else:
                n += len(line)
    if name:
        lengths[name] = n
    return lengths


def tier_of(acc, description):
    if acc in CHARACTERISED:
        return 'characterised'
    if any(k.lower() in description.lower() for k in UNRELATED_KEYWORDS):
        return 'unrelated'
    return 'superfamily'


def load_hits(blast_dir, qlen):
    frames = []
    for path in sorted(glob.glob(os.path.join(blast_dir, '*_blast.txt'))):
        d = pd.read_csv(path, sep='\t', names=BLAST_COLS)
        d['strain'] = os.path.basename(path).replace('_blast.txt', '')
        frames.append(d)
    hits = pd.concat(frames, ignore_index=True)
    hits = hits[(hits.evalue <= EVALUE_MAX) & (hits.pident >= PIDENT_MIN)].copy()
    hits['start'] = hits[['sstart', 'send']].min(axis=1)
    hits['end'] = hits[['sstart', 'send']].max(axis=1)
    hits['strand'] = (hits.send >= hits.sstart).map({True: '+', False: '-'})
    hits['qlen'] = hits.qseqid.map(qlen)
    hits['qcov'] = (hits.qend - hits.qstart + 1) / hits.qlen
    return hits


def merge_loci(hits):
    """Merge hits that overlap on the same contig of the same strain into one
    locus (one gene region hit by several related reference proteins)."""
    loci = []
    for (strain, contig), g in hits.sort_values('start').groupby(['strain', 'sseqid']):
        cur = None
        for _, h in g.iterrows():
            if cur is not None and h.start <= cur['end']:
                cur['end'] = max(cur['end'], h.end)
                cur['members'].append(h)
            else:
                if cur is not None:
                    loci.append(cur)
                cur = {'strain': strain, 'contig': contig,
                       'start': h.start, 'end': h.end, 'members': [h]}
        if cur is not None:
            loci.append(cur)

    rows = []
    for loc in loci:
        m = pd.DataFrame(loc['members'])
        best = m.sort_values('bitscore', ascending=False).iloc[0]
        rows.append({
            'strain': loc['strain'], 'contig': loc['contig'],
            'start': int(loc['start']), 'end': int(loc['end']),
            'strand': best.strand,
            'best_reference': best.qseqid, 'best_family': best.family,
            'best_tier': best.tier, 'best_pident': best.pident,
            'best_qcov': round(best.qcov, 2), 'best_bitscore': best.bitscore,
            'n_references_hitting': m.qseqid.nunique(),
            'tiers_hitting': ';'.join(sorted(m.tier.unique())),
            'probable_orthologue': bool((
                (m.tier == 'characterised')
                & (m.pident >= ORTHOLOGUE_PIDENT)
                & (m.qcov >= ORTHOLOGUE_QCOV)).any()),
        })
    return pd.DataFrame(rows)


def find_clusters(loci, window):
    """Group loci on the same contig whose gaps are all <= window bp."""
    loci = loci.sort_values(['strain', 'contig', 'start']).reset_index(drop=True)
    loci['cluster_id'] = ''
    for (strain, contig), g in loci.groupby(['strain', 'contig']):
        idx = list(g.index)
        groups, cur = [], [idx[0]]
        for prev, nxt in zip(idx, idx[1:]):
            if loci.at[nxt, 'start'] - loci.at[prev, 'end'] <= window:
                cur.append(nxt)
            else:
                groups.append(cur)
                cur = [nxt]
        groups.append(cur)
        for k, grp in enumerate(groups):
            if len(grp) > 1:
                cid = f'{strain}:{contig}:{k}'
                loci.loc[grp, 'cluster_id'] = cid
    return loci


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    p.add_argument('--genomic-dir', default='data/genomic')
    p.add_argument('--out-dir', default='results/tables/Genomic_Analysis')
    p.add_argument('--window', type=int, default=10000,
                   help='max gap in bp between loci in one cluster (default 10 kb)')
    args = p.parse_args()

    ref_dir = os.path.join(args.genomic_dir, 'reference_databases')
    with open(os.path.join(ref_dir, 'accession_to_family.json')) as fh:
        acc_info = json.load(fh)
    qlen = read_fasta_lengths(os.path.join(ref_dir, 'all_degradation_genes_ncbi.fasta'))

    hits = load_hits(os.path.join(args.genomic_dir, 'blast_results'), qlen)
    hits['family'] = hits.qseqid.map(lambda a: acc_info.get(a, {}).get('family', 'unknown'))
    hits['tier'] = hits.qseqid.map(
        lambda a: tier_of(a, acc_info.get(a, {}).get('description', '')))

    # Reference table: what each reference protein is and how well it is hit.
    ref_rows = []
    for acc, info in acc_info.items():
        h = hits[hits.qseqid == acc]
        ref_rows.append({
            'reference': acc, 'family_label': info['family'],
            'tier': tier_of(acc, info['description']),
            'what_it_is': CHARACTERISED.get(acc, info['description'].split(' [family')[0]),
            'length_aa': qlen.get(acc),
            'strains_hit': h.strain.nunique(),
            'max_pident': h.pident.max() if len(h) else None,
            'strains_hit_as_orthologue': h[(h.pident >= ORTHOLOGUE_PIDENT)
                                           & (h.qcov >= ORTHOLOGUE_QCOV)].strain.nunique(),
        })
    refs = pd.DataFrame(ref_rows).sort_values(['tier', 'strains_hit'], ascending=[True, False])

    loci = find_clusters(merge_loci(hits), args.window)

    clustered = loci[loci.cluster_id != '']
    clusters = (clustered.groupby('cluster_id')
                .agg(strain=('strain', 'first'), contig=('contig', 'first'),
                     start=('start', 'min'), end=('end', 'max'),
                     n_loci=('start', 'size'),
                     references=('best_reference', lambda s: ';'.join(s)),
                     tiers=('best_tier', lambda s: ';'.join(s)),
                     has_characterised=('best_tier', lambda s: (s == 'characterised').any()),
                     has_orthologue=('probable_orthologue', 'any'))
                .reset_index())
    clusters['span_bp'] = clusters.end - clusters.start

    summ = (loci.groupby('strain')
            .agg(n_loci=('start', 'size'),
                 n_loci_characterised=('best_tier', lambda s: (s == 'characterised').sum()),
                 n_probable_orthologues=('probable_orthologue', 'sum'),
                 n_loci_in_clusters=('cluster_id', lambda s: (s != '').sum()))
            .reset_index())
    summ['n_clusters'] = summ.strain.map(clusters.groupby('strain').size()).fillna(0).astype(int)
    summ['n_clusters_with_characterised'] = summ.strain.map(
        clusters[clusters.has_characterised].groupby('strain').size()).fillna(0).astype(int)
    orth = loci[loci.probable_orthologue]
    summ['orthologues'] = summ.strain.map(
        orth.groupby('strain').best_reference.apply(lambda s: ';'.join(sorted(set(s))))).fillna('')

    os.makedirs(args.out_dir, exist_ok=True)
    loci.to_csv(os.path.join(args.out_dir, 'neighbourhood_loci.csv'), index=False)
    clusters.to_csv(os.path.join(args.out_dir, 'neighbourhood_clusters.csv'), index=False)
    refs.to_csv(os.path.join(args.out_dir, 'reference_protein_tiers.csv'), index=False)
    summ.to_csv(os.path.join(args.out_dir, 'neighbourhood_summary.csv'), index=False)

    print(f'{len(hits)} hits kept -> {len(loci)} loci in {loci.strain.nunique()} strains')
    print(f'{len(clusters)} clusters (gap <= {args.window} bp); '
          f'{int(clusters.has_characterised.sum())} contain a characterised-enzyme hit')
    print(refs.groupby('tier').size().to_string())
    print(summ.to_string(index=False))


if __name__ == '__main__':
    main()
