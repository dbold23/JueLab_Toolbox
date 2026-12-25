# Files and facts needed from the lab (Dec 2026)

Short version, ready to send:

> Hi, could you help me find a few things for the TECAN / genome analysis?
>
> 1. **Genome assemblies.** The 30 RagTag scaffold files, named like `Mal1.ragtag.scaffolds.fasta` (Mal1–8, Diaz8/11/18/21/23/26/28, Dimeth1/2/3/4/7/8/9, Chlorp2/3/4/5/7/8/10/11). Also the reference genome(s) RagTag scaffolded them against.
> 2. **Raw reads**, if the assemblies can't be found: the sequencing FASTQ files for the same 30 strains (Illumina, plus Nanopore if any were run), or SRA accession numbers if they were uploaded. The contig names say the assemblies were polished with Pilon, so there should be short reads somewhere.
> 3. **Any annotation** already made (Prokka or Bakta `.gff`), and the command used to make the BLAST tables.
> 4. **Pesticide doses**, for each of malathion, diazinon, imidacloprid, flupyradifurone, bifenthrin, lambda-cyhalothrin and permethrin:
>    - stock concentration and what it was dissolved in (water, DMSO, acetone, ethanol, methanol?);
>    - the volume of stock added per well and the final well volume, or the final concentration in the well;
>    - whether the 20–100 mg/L figures in the notes are the stock or the final well concentration;
>    - for bifenthrin, which runs used 50 mg/L and which 100 mg/L.
> 5. Whether any plate had a **solvent-only** control well (solvent, no pesticide).
>
> Thanks!

## Why each item

| Item | What it unlocks | Where it is now |
| --- | --- | --- |
| 30 RagTag scaffolds | Species calls, direct Mal1–8 comparison (single-base changes, missing genes, plasmids), real gene neighbourhoods with transposases and regulators | `strain_mapping.csv` points to `data/genomic/assemblies/`, which is in no repository |
| RagTag reference genome | Checks that scaffold order, and so neighbourhoods, are not copied from the reference | Not recorded anywhere |
| Raw reads (FASTQ or SRA) | Re-assembly if the scaffolds are lost; variant calls between near-clones, which are more reliable from reads than from separate assemblies | Unknown; contig names (`*_pilon_pilon`) show two rounds of Pilon polishing |
| Annotation (GFF) and BLAST command | Avoids re-annotating; confirms the BLAST type (tblastn) and settings | Unknown |
| Stock, solvent, final dose | Dose-normalised comparisons; tells whether "growth on pesticide" is growth on the carrier solvent | Notes give 20–100 mg/L with no solvent and no stock/final distinction (`cross_operator_experiment.md` §2.6) |
| Solvent-only control | Separates solvent use from pesticide use | None seen in the plate keys |

The solvent question matters most for the pyrethroids: permethrin and bifenthrin dissolve in water at well under 1 mg/L, so 50–100 mg/L can only be reached with an organic carrier, which many soil bacteria can grow on.

## What can run as soon as files arrive

- Assemblies: `scripts/13_gene_neighbourhood.py` keeps working unchanged; add Bakta annotation and a whole-genome comparison of Mal1, 3, 4, 5, 6, 7, 8 (Mal2 is a different lineage, see `paper/genomics_neighbourhood.md`).
- Doses and solvent: add mg/L and solvent columns to the plate keys and re-run the pesticide-vs-water comparisons.
