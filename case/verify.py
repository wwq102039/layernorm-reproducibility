"""Compare all transition and example rows with the published tables."""
from pathlib import Path
import csv, json, tempfile
import check_cases

ROOT=Path(__file__).resolve().parent

def main():
    with tempfile.TemporaryDirectory() as tmp:
        check_cases.main(ROOT.parent/"network",Path(tmp))
        for n in ("results.json","example.csv","transitions.csv"):
            def read(folder):
                with (folder/n).open(encoding="utf-8-sig",newline="") as f:
                    return json.load(f) if n.endswith(".json") else list(csv.reader(f))
            if read(ROOT/"results")!=read(Path(tmp)):
                raise ValueError(n)
    print("PASS: 85 transitions, 66 additional localizations, 25 example layers.")

if __name__=="__main__":
    main()
