from pathlib import Path
import pandas as pd

from scatac_fragment_tools.library.bigwig.fragments_to_bigwig import (
    fragments_to_bw,
    read_fragments_to_polars_df,
)

base = Path("/home/users/z/zhouji/mouse_multiome/P1_multiome/out/consensus_peak_calling")
frag_dir = base / "pseudobulk_bed_files"
out_dir = base / "pseudobulk_cutsite_bw_files"
out_dir.mkdir(exist_ok=True)

chromsizes_df = pd.read_table(
    "/home/users/z/zhouji/mouse_multiome/P1_multiome/mm39.chrom.sizes",
    header=None,
    names=["Chromosome", "End"],
)
chromsizes = dict(zip(chromsizes_df["Chromosome"], chromsizes_df["End"]))

for frag_path in sorted(frag_dir.glob("*.fragments.tsv.gz")):
    name = frag_path.name.replace(".fragments.tsv.gz", "")
    bw_path = out_dir / f"{name}.bw"

    print(f"Generating {bw_path}")
    fragments_df = read_fragments_to_polars_df(str(frag_path))

    fragments_to_bw(
        fragments_df=fragments_df,
        chrom_sizes=chromsizes,
        bw_filename=str(bw_path),
        normalize=True,
        scaling_factor=1,
        cut_sites=True,
    )