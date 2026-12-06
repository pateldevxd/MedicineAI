#!/usr/bin/env python3
"""Map each ePillID pill type to its drug name using the FDA's National Drug Code directory.

ePillID labels pill types by NDC (labeler + product code) only. The FDA publishes the NDC
directory as public data: current listings (ndctext.zip) and discontinued or excluded
listings (ndc_excluded.zip). Most ePillID products are in the second file, because the
dataset is older than the current listings.
NDC product codes come in 4-4, 5-3 and 5-4 forms; both sides are normalized to the 11-digit
5-4 form (zero-padded labeler and product), which is unambiguous.

Usage:
    python scripts/build_ndc_names.py [--download]
Reads  datasets/external/fda_ndc/{ndctext,ndc_excluded}/   (fetched with --download)
Writes data/pill_names.csv: one row per NDC product used by ePillID.
"""
import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
FDA_DIR = PROJECT / "datasets/external/fda_ndc"
SOURCES = {
    "ndctext": ("https://www.accessdata.fda.gov/cder/ndctext.zip", "product.txt", "current"),
    "ndc_excluded": ("https://www.accessdata.fda.gov/cder/ndc_excluded.zip", "Products_excluded.txt", "excluded"),
}
ALL_CSV = PROJECT / "datasets/ePillID/ePillID_data/folds/pilltypeid_nih_sidelbls0.01_metric_5folds/base/" \
                    "pilltypeid_nih_sidelbls0.01_metric_5folds_all.csv"
OUT = PROJECT / "data/pill_names.csv"


def normalize_ndc(product_ndc):
    parts = str(product_ndc).split("-")
    if len(parts) < 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        return None
    return f"{int(parts[0]):05d}-{int(parts[1]):04d}"


def format_strength(amounts, units):
    """'5; 325' + 'mg/1; mg/1' -> '5 mg; 325 mg'."""
    if pd.isna(amounts) or pd.isna(units):
        return ""
    out = []
    for a, u in zip(str(amounts).split(";"), str(units).split(";")):
        u = u.strip()
        u = u[:-2] if u.endswith("/1") else u
        out.append(f"{a.strip()} {u}".strip())
    return "; ".join(out)


def download():
    FDA_DIR.mkdir(parents=True, exist_ok=True)
    for name, (url, _, _) in SOURCES.items():
        print(f"downloading {url}")
        with urllib.request.urlopen(url, timeout=300) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(FDA_DIR / name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="fetch the FDA NDC files first")
    args = ap.parse_args()
    if args.download:
        download()

    frames = []
    for name, (_, fname, listing) in SOURCES.items():
        path = FDA_DIR / name / fname
        if not path.exists():
            sys.exit(f"missing {path}: run with --download")
        df = pd.read_csv(path, sep="\t", dtype=str, encoding="latin-1")
        df["ndc_product"] = df["PRODUCTNDC"].map(normalize_ndc)
        df["fda_listing"] = listing
        frames.append(df)
    fda = pd.concat(frames, ignore_index=True).dropna(subset=["ndc_product"])

    pill = pd.read_csv(ALL_CSV)
    pill["ndc_product"] = [f"{int(a):05d}-{int(b):04d}" for a, b in zip(pill["label_code_id"], pill["prod_code_id"])]
    wanted = set(pill["ndc_product"])
    fda = fda[fda["ndc_product"].isin(wanted)].copy()

    # one row per product: prefer current listings, then the most complete record
    fda["completeness"] = fda[["NONPROPRIETARYNAME", "ACTIVE_NUMERATOR_STRENGTH", "DOSAGEFORMNAME"]].notna().sum(axis=1)
    fda["is_current"] = fda["fda_listing"] == "current"
    fda = fda.sort_values(["ndc_product", "is_current", "completeness"], ascending=[True, False, False])
    best = fda.drop_duplicates("ndc_product")

    out = pd.DataFrame({
        "ndc_product": best["ndc_product"],
        "name": best["PROPRIETARYNAME"].fillna("").str.strip(),
        "generic_name": best["NONPROPRIETARYNAME"].fillna("").str.strip(),
        "strength": [format_strength(a, u) for a, u in zip(best["ACTIVE_NUMERATOR_STRENGTH"], best["ACTIVE_INGRED_UNIT"])],
        "dosage_form": best["DOSAGEFORMNAME"].fillna("").str.strip(),
        "labeler": best["LABELERNAME"].fillna("").str.strip(),
        "fda_listing": best["fda_listing"],
    }).sort_values("ndc_product")
    OUT.parent.mkdir(exist_ok=True)
    out.to_csv(OUT, index=False)

    types = pill.groupby("pilltype_id")["ndc_product"].first()
    named = types.isin(set(out["ndc_product"]))
    print(f"{len(out)} of {len(wanted)} NDC products named "
          f"({(out['fda_listing'] == 'current').sum()} current, {(out['fda_listing'] == 'excluded').sum()} discontinued)")
    print(f"pill types with a name: {named.sum()} of {len(types)} ({named.mean():.1%})")
    print(f"written: {OUT.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
