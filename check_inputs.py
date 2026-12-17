"""Check the original input files and saved results."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

BASE = Path(__file__).resolve().parent

def check(test, message):
    if not test:
        raise ValueError(message)

def check_files(manifest, count):
    lines = (BASE / manifest).read_text(encoding="utf8").splitlines()
    check(len(lines) == count, "Wrong number of entries in " + manifest)
    for line in lines:
        digest, path = line.split("  ", 1)
        check(sha256((BASE / path).read_bytes()).hexdigest() == digest, "Digest mismatch for " + path)
    print(f"{manifest}  {count}/{count} exact matches")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", action="store_true", help="Also compare all 62 output CSVs")
    a = p.parse_args()
    check_files("RAW_SHA256.txt", 5)
    with (BASE / "RAW_MANIFEST.csv").open(encoding="utf8", newline="") as f:
        meta = list(csv.DictReader(f))
    check(len(meta) == 5, "Expected five raw inputs")
    full = {}
    for m in meta:
        name = m['filename']
        path = BASE / m["replication_path"]
        check(path.stat().st_size == int(m["bytes"]), name)
        check(sha256(path.read_bytes()).hexdigest() == m['sha256'], name)
        with path.open(encoding='utf8', newline='') as f:
            reader = csv.DictReader(f, delimiter='\t' if m['separator']=='tab' else ',')
            check(len(reader.fieldnames) == int(m['columns']), name)
            rows = list(reader)
        key = 'subject' if name == 'data2.csv' else 'subjectID'
        n = lambda a: len({r[key] for r in a})
        check(len(rows)==int(m['rows']) and n(rows)==int(m['raw_IDs']), name)
        sample = rows if name != 'wang.csv' else [r for r in rows if float(r['age']) >= 18]
        check(len(sample)==int(m['analysis_rows']) and n(sample)==int(m['analysis_IDs']), name)
        if name == 'data2.csv':
            pairs = {(r['subject'],r['block'],r['trial']):r['choice'] for r in rows}
            games = {(s,b) for s,b,t in pairs}
            check(len(pairs)==8800 and len(games)==880, "Game or trial count")
            switches = sum(pairs[s,b,'1']!=pairs[s,b,'2'] for s,b in games)
            check(switches==714, "Second-choice switch count")
            print(f"{name}  {len(rows)} choices, {n(rows)} IDs, {switches} switches in {len(games)} games")
            continue
        if name == 'wang.csv':
            check(len({r['filename'] for r in rows})==84 and len({r['filename'] for r in sample})==80, name)
        if name in ('lifespan.csv','age.csv'):
            index = {(r['subjectID'],r['game']): r for r in rows}
            check(len(index)==len(rows), "Repeated Mizell key")
            if name=='lifespan.csv':
                full = index
            else:
                check(set(index).issubset(full), "Mizell game keys differ")
                check(sum(r["subjectNumber"]!=full[k]["subjectNumber"] for k,r in index.items())==10749, "Mizell numbering")
                for k,r in index.items():
                    for field in r:
                        if field == 'subjectNumber':
                            continue
                        x,y = r[field],full[k][field]
                        check(x==y or float(x)==float(y), "Mizell mismatch " + field)
        c = 'choice_' if name=='wang.csv' else 'c'
        histories = [[int(float(r[c+str(t)])) for t in (1,2,3,4)] for r in sample]
        unequal = [h for h in histories if h.count(1) in (1,3)]
        conflict = sum(h.count(h[-1])==1 for h in unequal)
        expected={'lifespan.csv':(7231,1692),'age.csv':(5503,1254),'wang.csv':(6350,1501),'TMS.tab':(4800,1140)}
        check((len(unequal),conflict)==expected[name], "History counts "+name)
        print(f"{name}  {len(rows)} raw games, {n(rows)} IDs. Analysis includes {len(sample)} games, {n(sample)} IDs, {len(unequal)} unequal and {conflict} conflict histories.")
    if a.results:
        # Check the saved results against their manifest.
        manifest = BASE / 'Individual_and_Design' / 'CSV_SHA256.txt'
        lines = manifest.read_text(encoding='utf8').splitlines()
        check(len(lines)==62, 'Wrong output manifest count')
        for line in lines:
            digest, path = line.split('  ',1)
            check(sha256((BASE/'Individual_and_Design'/path).read_bytes()).hexdigest()==digest, 'Digest mismatch for '+path)
        print('Individual_and_Design/CSV_SHA256.txt  62/62 exact matches')

if __name__=='__main__':
    main()
