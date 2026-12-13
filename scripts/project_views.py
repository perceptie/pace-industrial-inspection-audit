"""Export only counts and fitting status from the pinned RGB ledger."""
from collections import Counter
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import io

from replay_case import LEDGER_SHA, require
import json


def project(path):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == LEDGER_SHA, 'Unrecognized input ledger')
    views = Counter((r['unit'], r['split'], r['label'], int(r['fit_eligible']))
                    for r in map(json.loads,data.splitlines()))
    require(len(views) == len(set(i[0] for i in views)), 'Inconsistent views in a unit')
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['unit','split','label','fit_eligible','views'])
    writer.writerows([*key,views[key]] for key in sorted(views))
    return out.getvalue().encode()


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('ledger', type=Path)
    cli.add_argument('--out', type=Path, help='Write a new gzip file instead of comparing CSV bytes')
    args = cli.parse_args()
    rows = project(args.ledger)
    if args.out:
        with args.out.open('xb') as dest:
            dest.write(gzip.compress(rows,mtime=0))
    else:
        source = Path(__file__).resolve().parents[1]/'results/suite_b_vision/causal/staged_views.csv.gz'
        require(rows == gzip.decompress(source.read_bytes()), 'Projection differs')
        photos=source.parents[3]/'supplementary/figures/thumbnails/source.csv'
        with photos.open(newline='') as stream:
            frame_rows=list(csv.DictReader(stream))
        raw={Path(r['path']).name:r for r in map(json.loads,args.ledger.read_bytes().splitlines())}
        require(len(frame_rows)==8 and all(all(str(raw[r['file']][k])==v for k,v in r.items() if k!='file')
                for r in frame_rows),'Incorrect projection of photographic metadata')
        print('All staged unit counts, fitting flags and eight photographic records match the pinned input.')
