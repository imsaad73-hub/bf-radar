"""Recomputes every number quoted in the paper from results/*.csv and compares it with paper_values.json. Exit code 1 on any difference."""
import json, sys
from paper_values import values
a, b = json.load(open("paper_values.json")), {k: v for k, v in json.loads(json.dumps(values())).items()}
bad = [(k, a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
for x in bad: print("DIFFERENT", *x)
print(f"{len(a) - len(bad)} of {len(a)} values reproduced"); sys.exit(bool(bad))
