#!/usr/bin/env python3
"""Repair malformed CSVs where fields contain newlines/commas and some physical lines
have unbalanced quotes or were split incorrectly.
Writes a fixed CSV to the same folder with suffix `.fixed.csv` and a `.bad` file
for buffers that couldn't be parsed.
"""

import csv
from io import StringIO
from pathlib import Path

p = Path("data/processed/active_learning_batch.csv")
out = p.with_name(p.stem + ".fixed.csv")
bad = p.with_name(p.stem + ".bad")

text = p.read_text()
lines = text.splitlines()
if not lines:
    raise SystemExit("Empty file")
header = lines[0]
expected = len(header.split(","))

with out.open("w", newline="") as fout, bad.open("w") as fbad:
    fout.write(header + "\n")
    buf = ""
    for i, phys in enumerate(lines[1:], start=2):
        if buf:
            buf += "\n" + phys
        else:
            buf = phys
        # try parse buffer
        try:
            sio = StringIO(buf)
            reader = csv.reader(sio)
            rows = list(reader)
        except Exception:
            rows = None
        accepted = False
        if rows:
            # if any complete rows parsed, accept those with correct field count
            to_accept = [r for r in rows if len(r) == expected]
            if to_accept:
                # write accepted rows
                for r in to_accept:
                    fout.write(
                        ",".join(
                            '"' + v.replace('"', '""') + '"'
                            if ("," in v or "\n" in v or '"' in v)
                            else v
                            for v in r
                        )
                        + "\n"
                    )
                # reset buffer to remainder after last accepted row
                # build string of accepted rows joined by newlines as csv.reader would have consumed
                # simplest approach: remove the accepted portion by re-serializing accepted rows and removing from start
                # but safer: if more than one row parsed, and last parsed row had correct length, clear buffer
                # we'll reset buffer to empty and continue
                buf = ""
                accepted = True
        # keep accumulating if not accepted
        if not accepted:
            # continue to next physical line
            continue
    # after loop
    if buf:
        # final try
        try:
            sio = StringIO(buf)
            reader = csv.reader(sio)
            rows = list(reader)
        except Exception:
            rows = None
        if rows:
            to_accept = [r for r in rows if len(r) == expected]
            if to_accept:
                for r in to_accept:
                    fout.write(
                        ",".join(
                            '"' + v.replace('"', '""') + '"'
                            if ("," in v or "\n" in v or '"' in v)
                            else v
                            for v in r
                        )
                        + "\n"
                    )
                buf = ""
        if buf:
            fbad.write(buf)

print("Wrote fixed CSV:", out)
print("Any leftovers written to:", bad)
