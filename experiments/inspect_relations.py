"""
inspect_relations.py - Print the sentences behind extracted relations,
to check (and later hand-label) relation precision.

Examples:
  python experiments/inspect_relations.py NVIDIA supplied_by
  python experiments/inspect_relations.py NVIDIA supplied_by "Advanced Micro Devices" Intel
"""

import sqlite3
import sys

subject, relation, objects = sys.argv[1], sys.argv[2], sys.argv[3:]
con = sqlite3.connect("data/processed/store.db")
sql = "SELECT DISTINCT object, sentence FROM relations WHERE subject=? AND relation=?"
params = [subject, relation]
if objects:
    sql += f" AND object IN ({','.join('?' * len(objects))})"
    params += objects
rows = con.execute(sql + " LIMIT 6", params).fetchall()
for obj, sentence in rows:
    print(f"[{obj}]\n  {sentence[:500]}\n")
print(f"{len(rows)} rows shown")
