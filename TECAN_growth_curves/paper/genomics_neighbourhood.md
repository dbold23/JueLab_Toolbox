# Gene neighbourhoods of the degradation-gene hits (Dec 2026)

**Result: no BLAST hit in any of the 30 genomes sits in a known pesticide-degradation gene cluster, and no strain carries a close copy of a characterised organophosphate or pyrethroid enzyme.** The hits that do cluster are housekeeping operons. A second finding changes how the malathion isolates should be grouped: Mal2 is not a near-clone of the other seven.

Script: `scripts/13_gene_neighbourhood.py` (tests: `tests/test_gene_neighbourhood.py`).
Tables: `results/tables/Genomic_Analysis/neighbourhood_*.csv`, `reference_protein_tiers.csv`.

## Method

- Input: the 30 `blast_results/*_blast.txt` tables (BLAST format 6, protein queries against each assembly, with contig coordinates). Same filter as `genomic_features.py`: e-value ≤ 1e-10, identity ≥ 30%. 987 hits kept.
- Overlapping hits on one contig merged into one locus (several related references hitting one gene): 597 loci.
- Loci on the same contig with a gap ≤ 10 kb grouped as a candidate cluster: 42 clusters.
- Each of the 75 distinct reference proteins put in one tier from its own description: characterised pesticide enzyme (19), broad hydrolase superfamily (31), unrelated or housekeeping (25).
- A probable orthologue = a characterised enzyme hit at ≥ 60% identity over ≥ 70% of its length.

**Limit:** without the assemblies, only the 75 reference proteins are visible. Transposases, regulators and transporters that mark real degradation islands (for example the IS elements around *opd*) cannot be seen. "Lone hit" means no other reference hit within 10 kb, not that no cluster exists.

## Findings

1. **A third of the reference set is not degradation genes.** 25 of the 75 references are housekeeping proteins, mostly from one *Paracoccus* genome: aminoacyl-tRNA hydrolase, heavy-metal P-type ATPase, MutT, phosphoglycolate phosphatase, hydroxyisourate hydrolase, glycoside hydrolase 25, and ten FixH proteins. The "pyrethroid hydrolase" family label covers 24 of these *Paracoccus* proteins. This is why all 30 genomes have hits in the same three families: every bacterium carries these genes.

2. **Characterised organophosphate and pyrethroid enzymes are only distantly matched.** Best identities across all 30 genomes: OPD/PTE phosphotriesterases 32%, MPH methyl parathion hydrolase 55%, paraoxonase 49%, cypermethrin hydrolase 36%, the *Paenibacillus* pyrethroid hydrolase 38%. PytH and EstP pyrethroid hydrolases have no hit at all. At these identities the hits are members of the same enzyme superfamilies, not evidence of the activity.

3. **The only near-identical hits are species markers, not acquired genes.** Three neonicotinoid references come from one *Pseudomonas putida* genome (TFF50418, TFF53494, TFF53969). Seven malathion isolates match all three at 99–100%, which says they are the same species as that reference strain. FixH proteins at 95–100% in the Dimeth strains and GpdQ at 91% in Chlorp8 are the same kind of species match.

4. **The clusters found are housekeeping operons.** The most common pair (xanthine dehydrogenase + hydroxyisourate hydrolase, ~10 kb apart in 14 genomes) is the purine-degradation pathway. Its consistent spacing across strains shows the method works. The 15 clusters that include a characterised-enzyme hit all pair a distant (≤ 49%) hit with a superfamily or housekeeping protein:
   - Chlorp2, 3, 5, 7, 10, 11: cypermethrin hydrolase (36%) + an α/β hydrolase, 6.9 kb apart.
   - Dimeth2, 3, 7, 9: paraoxonase (≤ 49%) + glycoside hydrolase 25, about 5 kb apart.
   - Dimeth4, 8 and Diaz28: nitrile hydratase (≤ 39%) + a carbon–nitrogen hydrolase.
   - Chlorp8: nitrilase (36%) + a serine hydrolase.
   None reaches orthologue level, and none matches a published degradation island layout.

5. **Mal2 belongs to a different lineage from Mal1 and Mal3–8.** Mal2 matches the *P. putida* references at 84% and 37%, the same as Diaz11 and Diaz21, while the other seven match at 99–100%. Mal2 also has 6,112 predicted genes against 5,071–5,302 for the others. GC content (62.7%) hid this because the lineages overlap at 62–63%. Within the seven, two subgroups show up: Mal1, 3, 4, 5 (5,264–5,302 genes) and Mal6, 7, 8 (5,071–5,113 genes, 99% on TFF53494). Hit profiles inside each subgroup are identical except one identity value in Mal4.

## What this means

- The April "degradation gene" features mostly measure lineage and genome size, which fits the genomic model's R² of 0.000.
- For the malathion growth comparison, Mal2 should not be treated as a replicate clone of the others. The real near-clone set is Mal1, 3, 4, 5, 6, 7, 8, possibly as two subgroups.
- The existing plates cannot test the near-clone question either way. The variance analysis (TECAN pipeline PR 9) found that on the 2022 plates the malathion isolates grow only weakly in glucose medium, every difference between them sits inside day-to-day noise, and only MAL3 and MAL7 were repeated across dates. A near-clone comparison therefore needs new plates (all seven near-clones plus Mal2, same plate, at least three dates), not only the missing assemblies.
- No gene-to-growth claim is made here. With 15 strains in about three lineages, there is not enough independent data.
- Finding real degradation loci needs the assemblies, an annotation (Bakta or Prokka), and a search against curated enzyme sets rather than whole-genome protein lists. See `paper/data_request_for_lab.md`.
