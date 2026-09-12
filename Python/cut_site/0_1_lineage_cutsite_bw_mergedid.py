#!/usr/bin/env python
# coding: utf-8

# # Lineage-Merged Cut-Site CREsted Pipeline
# 
# This notebook does four things:
# 
# 1. Merge biological clusters into lineage-level labels.
# 2. Export lineage pseudobulk fragments with pycisTopic.
# 3. Convert lineage pseudobulk fragments to cut-site bigWigs.
# 4. Import cut-site bigWigs into CREsted and run basic QC.
# 
# Note: if pycisTopic and CREsted/scatac_fragment_tools are installed in different conda environments, run sections 1-2 in the pycisTopic environment, then sections 3-4 in the CREsted environment.

# In[1]:


# Parameters
from pathlib import Path

base_dir = Path("/home/users/z/zhouji/mouse_multiome/P1_multiome")

meta_path = "/home/users/z/zhouji/mouse_multiome/P1_multiome/annotated_mergedid/meta_P1_multiome_mergedid.csv"
fragments_path = base_dir / "atac_fragments.tsv.gz"
chromsizes_path = base_dir / "mm39.chrom.sizes"
genome_fasta = base_dir / "cistarget_database/mm39.fa"

original_consensus_regions = base_dir / "out/consensus_peak_calling_lineage_cutsite_mergedid/consensus_regions.bed"

lineage_out_dir = base_dir / "out/consensus_peak_calling_lineage_cutsite_mergedid"

lineage_out_dir.mkdir(parents=True, exist_ok=True)

print("base_dir:", base_dir)
print("lineage_out_dir:", lineage_out_dir)


# In[2]:


import pandas as pd

cell_data = pd.read_csv(meta_path, index_col=0)
cell_data["predicted.id"] = cell_data["predicted.id"].astype(str).str.strip()

merge_map = {
    "3": "S100a11_lineage",
    "1_2_7": "S100a11_lineage",

    "4": "Olig2_lineage",
    "5_6": "Olig2_lineage",

    "OPC": "OPC_Progenitor",
    "Progenitor_Olig2+": "OPC_Progenitor",

    "SCPN": "SCPN",
    "CPN_2&3": "CPN_2_3",              
    "CThPN": "CThPN",
    
}
exclude_clusters = {"8_9", "Interneuron"}

cell_data["crested_lineage"] = cell_data["predicted.id"].map(merge_map)

unmapped = set(cell_data.loc[cell_data["crested_lineage"].isna(), "predicted.id"].unique())
unexpected = sorted(unmapped - exclude_clusters)
if unexpected:
    raise ValueError(f"These predicted.id values are missing from merge_map: {unexpected}")

excluded_counts = cell_data.loc[cell_data["predicted.id"].isin(exclude_clusters), "predicted.id"].value_counts()
print("Excluded clusters:")
print(excluded_counts if len(excluded_counts) else "None")

cell_data = cell_data.loc[cell_data["crested_lineage"].notna()].copy()

print(cell_data["crested_lineage"].value_counts())

lineage_meta_path = lineage_out_dir / "meta_P1_multiome_crested_lineage.csv"
cell_data.to_csv(lineage_meta_path)
print("Saved:", lineage_meta_path)


# ## 2. Export lineage pseudobulk fragments
# 
# Run this section in an environment with `pycisTopic` installed. The pycisTopic coverage bigWigs will also be produced, but for CREsted cut-site training we will use the `.fragments.tsv.gz` files generated here.

# In[ ]:


import os
import pandas as pd
from pycisTopic.pseudobulk_peak_calling import export_pseudobulk

tmp_dir = Path(os.environ.get("TMPDIR", "/home/users/z/zhouji/tmp"))
tmp_dir.mkdir(parents=True, exist_ok=True)

bed_dir = lineage_out_dir / "pseudobulk_bed_files"
coverage_bw_dir = lineage_out_dir / "pseudobulk_coverage_bw_files"
bed_dir.mkdir(parents=True, exist_ok=True)
coverage_bw_dir.mkdir(parents=True, exist_ok=True)

chromsizes = pd.read_table(
    chromsizes_path,
    header=None,
    names=["Chromosome", "End"],
)
chromsizes.insert(1, "Start", 0)


cell_data["orig.ident"] = "SeuratProject"
fragments_dict = {
    "SeuratProject": str(fragments_path),
}

bw_paths, bed_paths = export_pseudobulk(
    input_data=cell_data,
    variable="crested_lineage",
    sample_id_col="orig.ident",
    chromsizes=chromsizes,
    bed_path=str(bed_dir),
    bigwig_path=str(coverage_bw_dir),
    path_to_fragments=fragments_dict,
    n_cpu=4,
    normalize_bigwig=True,
    temp_dir=str(tmp_dir),
    split_pattern="-",
)

with open(lineage_out_dir / "coverage_bw_paths.tsv", "wt") as f:
    for k, v in bw_paths.items():
        f.write(f"{k}\t{v}\n")

with open(lineage_out_dir / "bed_paths.tsv", "wt") as f:
    for k, v in bed_paths.items():
        f.write(f"{k}\t{v}\n")

print("Coverage BW paths:", bw_paths)
print("Fragment/BED paths:", bed_paths)


# In[ ]:





# ## 3. Check pseudobulk fragment files
# 
# This makes sure the generated `.fragments.tsv.gz` files are valid gzip files and counts the fragments per lineage.

# In[ ]:


import gzip
import pandas as pd

rows = []

for frag_path in sorted(bed_dir.glob("*.fragments.tsv.gz")):
    name = frag_path.name.replace(".fragments.tsv.gz", "")
    n_fragments = 0

    with gzip.open(frag_path, "rt") as handle:
        for _ in handle:
            n_fragments += 1

    rows.append({"cell_type": name, "n_fragments": n_fragments})

frag_qc = pd.DataFrame(rows).sort_values("n_fragments")
print(frag_qc.to_string(index=False))

ax = frag_qc.plot.barh(
    x="cell_type",
    y="n_fragments",
    figsize=(7, 4),
    title="Fragments per lineage pseudobulk",
)
ax.set_xscale("log")


# ## 4. Convert lineage fragments to cut-site bigWigs
# 
# Run this section in the CREsted environment if `scatac_fragment_tools` is installed there.

# In[ ]:


import pandas as pd
from scatac_fragment_tools.library.bigwig.fragments_to_bigwig import (
    fragments_to_bw,
    read_fragments_to_polars_df,
)

cutsite_bw_dir = lineage_out_dir / "pseudobulk_cutsite_bw_files"
cutsite_bw_dir.mkdir(parents=True, exist_ok=True)

chromsizes_df = pd.read_table(
    chromsizes_path,
    header=None,
    names=["Chromosome", "End"],
)
chromsizes_dict = dict(zip(chromsizes_df["Chromosome"], chromsizes_df["End"]))

for frag_path in sorted(bed_dir.glob("*.fragments.tsv.gz")):
    name = frag_path.name.replace(".fragments.tsv.gz", "")
    bw_path = cutsite_bw_dir / f"{name}.bw"

    if bw_path.exists():
        print(f"Skipping existing {bw_path}")
        continue

    print(f"Generating cut-site bigWig: {bw_path}")
    fragments_df = read_fragments_to_polars_df(str(frag_path))

    fragments_to_bw(
        fragments_df=fragments_df,
        chrom_sizes=chromsizes_dict,
        bw_filename=str(bw_path),
        normalize=True,
        scaling_factor=1,
        cut_sites=True,
    )

print("Done:", cutsite_bw_dir)