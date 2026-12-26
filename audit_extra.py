"""Supplementary audit of CICIoV2024 (decimal release), used to compare with Le & Alsmadi (2026).

Writes results/e0_supplementary_audit.csv with, per class:
  unique (ID+payload) signatures, unique payload-only signatures,
  attack signatures that also occur in benign traffic (exact ID+payload match),
  and whether the class's CAN IDs occur in benign traffic.
"""
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
SRC = BASE / "dataset" / "CICIoV2024" / "decimal"
FILES = ["benign", "DoS", "spoofing-GAS", "spoofing-RPM", "spoofing-SPEED", "spoofing-STEERING_WHEEL"]
PAY = [f"DATA_{i}" for i in range(8)]
FULL = ["ID"] + PAY

df = pd.concat([pd.read_csv(SRC / f"decimal_{f}.csv").assign(file=f) for f in FILES], ignore_index=True)
ben = df[df.file == "benign"]
ben_sigs = set(map(tuple, ben[FULL].drop_duplicates().to_numpy()))
ben_ids = set(ben.ID.unique())

rows = []
for f in FILES:
    d = df[df.file == f]
    u = d[FULL].drop_duplicates()
    rows.append(dict(
        Class=f, Raw_Frames=len(d), Unique_ID_Payload=len(u), Unique_Payload_Only=len(d[PAY].drop_duplicates()),
        Signatures_Also_In_Benign=0 if f == "benign" else int(sum(tuple(r) in ben_sigs for r in u.to_numpy())),
        CAN_IDs=" ".join(map(str, sorted(d.ID.unique()))) if f != "benign" else f"{d.ID.nunique()} IDs",
        IDs_Seen_In_Benign="" if f == "benign" else int(len(set(d.ID.unique()) & ben_ids)),
    ))
rows.append(dict(Class="Total (global dedup, first occurrence)", Raw_Frames=len(df),
                 Unique_ID_Payload=len(df.drop_duplicates(subset=FULL)),
                 Unique_Payload_Only=len(df.drop_duplicates(subset=PAY))))
out = pd.DataFrame(rows)
(BASE / "results").mkdir(exist_ok=True)
out.to_csv(BASE / "results" / "e0_supplementary_audit.csv", index=False)
print(out.to_string(index=False))
