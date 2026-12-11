import sqlite3, pathlib, json, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import pandas as pd
from gen_raw import build

here = pathlib.Path(__file__).parent
db = here / "warehouse.db"
raw = build(db)
con = sqlite3.connect(db)
for f in sorted((here / "sql").glob("*.sql")):
    con.executescript(f.read_text())
q = lambda s: pd.read_sql(s, con)

report = {
  "raw_rows": int(q("SELECT COUNT(*) c FROM raw_events").c[0]),
  "stg_rows": int(q("SELECT COUNT(*) c FROM stg_events").c[0]),
  "duplicates_removed": int(q("SELECT COUNT(*) - COUNT(DISTINCT event_id) c FROM raw_events").c[0]),
  "rejected_by_reason": q("SELECT reason, COUNT(*) n FROM rejected_events GROUP BY reason").set_index("reason").n.to_dict(),
}
# the row arithmetic must close: raw = staged + duplicates removed + rejected unique rows
rej_unique = int(q("SELECT COUNT(DISTINCT event_id) c FROM rejected_events").c[0])
report["rows_reconcile"] = bool(report["raw_rows"] - report["duplicates_removed"] == report["stg_rows"] + rej_unique)
(here / "report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print(q("SELECT * FROM retention LIMIT 5").to_string(index=False))
print(q("SELECT * FROM daily_metrics ORDER BY day LIMIT 3").to_string(index=False))
