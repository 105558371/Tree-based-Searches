"""Turn the assignment's dataset (Scats Data October 2006.xls) into one total per site per 15 minutes,
in the same layout as site_totals_15min_2014_2026.csv.gz, so both datasets go through the same pipeline
(research/prepare_data.py --dataset oct2006).

The "Data" sheet has one row per site approach (detector group) per day: the SCATS site, a location
such as "WARRIGAL_RD N of HIGH STREET_RD", its latitude/longitude, the date and V00-V95 = vehicles in each
15-minute interval. Rules:
- the approaches of a site are summed, so the value is the total flow through the intersection,
  as in the 2014-2026 data (N_APPROACHES says how many approaches were counted that day)
- dates carry a stray 00:15 time and are cut to the day
- a (0, 0) position is a missing value: one approach of site 4266 has it, which otherwise drags the site's
  average position into the Indian Ocean
- the file has no negative or blank counts, so no fault handling is needed (checked below)
It also writes site_names.csv: each site's intersection name from its approach descriptions, e.g.
"WARRIGAL_RD N of TOORAK_RD" + "TOORAK_RD W of WARRIGAL_RD" -> "WARRIGAL_RD/TOORAK_RD" (used by the GUI).

Usage (from Assignment_2B/): python data/make_oct2006.py "data/Scats Data October 2006.xls" data/site_totals_15min_oct2006.csv.gz
"""
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

VCOLS = [f"V{i:02d}" for i in range(96)]


def site_totals(xls_path):
    d = pd.read_excel(xls_path, sheet_name="Data", header=1)      # row 0 holds the interval start times
    d["SCATS Number"] = d["SCATS Number"].astype(int)
    d["Date"] = pd.to_datetime(d["Date"]).dt.normalize()
    if d[VCOLS].isna().any().any() or (d[VCOLS] < 0).any().any():
        raise ValueError("unexpected blank or negative counts in the October 2006 data")
    pos = (d[["SCATS Number", "NB_LATITUDE", "NB_LONGITUDE"]].replace(0, np.nan)
             .groupby("SCATS Number").mean())
    days = d.groupby(["SCATS Number", "Date"])
    out = days[VCOLS].sum().join(days.size().rename("N_APPROACHES")).reset_index().join(pos, on="SCATS Number")
    return out[["SCATS Number", "Date", "NB_LATITUDE", "NB_LONGITUDE", "N_APPROACHES"] + VCOLS]


def site_names(xls_path):
    """Site -> "ROAD_A/ROAD_B": the two roads named most often in the site's approach descriptions."""
    d = pd.read_excel(xls_path, sheet_name="Data", header=1)
    names = {}
    for site, locations in d.groupby(d["SCATS Number"].astype(int)).Location:
        roads = Counter()
        for loc in locations.unique():
            m = re.match(r"(.+?) (?:N|S|E|W|NE|NW|SE|SW) OF (.+)", str(loc).upper())
            if m:
                roads.update([m.group(1).strip(), m.group(2).strip()])
        names[site] = "/".join(r for r, _ in roads.most_common(2))
    return pd.DataFrame({"site": list(names), "name": list(names.values())})


if __name__ == "__main__":
    xls, out_path = sys.argv[1:3]
    out = site_totals(xls)
    out.to_csv(out_path, index=False, date_format="%Y-%m-%d", compression="gzip")
    site_names(xls).to_csv(Path(out_path).parent / "site_names.csv", index=False)
    print(f"{out_path}: {len(out)} site-days, {out['SCATS Number'].nunique()} sites, "
          f"{out.Date.min():%Y-%m-%d} to {out.Date.max():%Y-%m-%d}")
