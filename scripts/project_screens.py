"""Regenerate view-level screening evidence from staged ledgers, images and embeddings.

The default check_screens.py does not need any external files. For regeneration,
each ledger and tensor must match the exact published input digests. The tensor
reader accepts only the pinned, contiguous, single-storage CPU float32 files.
It neither loads a pickle nor needs a PyTorch installation.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import zipfile

import numpy as np
from PIL import Image

SOURCES = {
    "inspec": ("acb0eae5ece8c553c453865fb5b70f3fe3411a61a6ae033388850ea0d0dce1b6",
               "2f5086cc5f79c00873d5ec2381e331a75e54e8fb88fc6759ca9248f2051f740e"),
    "MPDD": ("a9264786f2643f9cf7d6bb7ec3084428aaaf21938fd7bc26478cec47c76dc048",
             "4b4079e297bbe35528be54dbb95c5b8a74ec8aa26d95b07db6d963cd1e56e8f4"),
    "AeBAD": ("7eb14107c039c9e866217c9ca5bd46817b5639c7f508a14a6a8326ff399482cd",
              "4f965f94227e38555ee151fef4e28c90e5d3755b92f5f58b283b3b449aba8689"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def tensor(path, digest, n):
    binary = path.read_bytes()
    require(hashlib.sha256(binary).hexdigest() == digest, "Unrecognized feature tensor")
    with zipfile.ZipFile(io.BytesIO(binary)) as archive:
        base, = [k[:-len("byteorder")] for k in archive.namelist() if k.endswith("/byteorder")]
        require(archive.read(base + "byteorder") == b"little", "Unsupported tensor byte order")
        x = np.frombuffer(archive.read(base + "data/0"), dtype="<f4").reshape(n,3584).astype(np.float64)
    lengths = np.linalg.norm(x,axis=1)
    require(np.all(np.isfinite(lengths) & (lengths>0)), "Invalid features")
    return x / lengths[:,None]


def dhashes(tar, rows):
    keys = {row["path"]: i for i,row in enumerate(rows)}
    require(len(keys)==len(rows), "Duplicate staged image name")
    out = [None]*len(rows)
    with tarfile.open(tar,mode="r:") as bundle:
        for entry in bundle:
            if entry.name not in keys:
                continue
            i=keys[entry.name]
            require(entry.isfile() and out[i] is None, "Invalid staged image entry")
            data=bundle.extractfile(entry).read()
            require(hashlib.sha256(data).hexdigest()==rows[i]["clean_sha256"], "Image digest")
            with Image.open(io.BytesIO(data)) as im:
                a=np.asarray(im.convert("L").resize((9,8),Image.Resampling.LANCZOS))
            out[i]=np.packbits(a[:,1:]>a[:,:-1]).tobytes().hex()
    require(all(out), "Missing staged views")
    return out


def project(ledgers, images, cache, out):
    catalog, edges = io.StringIO(), io.StringIO()
    views = csv.writer(catalog, lineterminator="\n")
    pairs = csv.writer(edges, lineterminator="\n")
    views.writerow(["dataset","row","unit","split","label","fit","raw_sha256","dhash"])
    pairs.writerow(["dataset","train_row","test_row","cosine","hamming","raw_equal"])
    for ds,(ledger_sha,feature_sha) in SOURCES.items():
        raw = (ledgers / (ds+"_ledger.jsonl")).read_bytes()
        require(hashlib.sha256(raw).hexdigest()==ledger_sha, "Unrecognized ledger")
        rows = list(map(json.loads,raw.splitlines()))
        x = tensor(cache / f"{ds}_{ledger_sha[:16]}_r50_224.pt", feature_sha, len(rows))
        hashes = dhashes(images/(ds+".tar"),rows)
        tr,te=[],[]
        for i,r in enumerate(rows):
            split=r["split"] if ds=="inspec" else r["split_original"]
            fit=r["fit_eligible"] if ds=="inspec" else split=="train"
            views.writerow([ds,i,r["unit"],split,int(r["label"]),int(fit),r["raw_sha256"],hashes[i]])
            if fit:
                tr.append(i)
            if split=="test":
                te.append(i)
        cos=x[tr] @ x[te].T
        radius=float(min(np.min(np.abs(cos-t)) for t in (.97,.99)))
        require(radius>1e-10, "Values near a threshold need separate precision review")
        a,b=np.where(cos>=.97)
        for ii,jj in zip(a,b):
            i,j=tr[ii],te[jj]
            same=rows[i]["raw_sha256"]==rows[j]["raw_sha256"]
            distance=(int(hashes[i],16)^int(hashes[j],16)).bit_count()
            pairs.writerow([ds,i,j,format(cos[ii,jj],".12f"),distance,int(same)])
        print(ds,len(rows),"views,",len(tr)*len(te),"pairs scanned,",len(a),
              "at or above 0.97, closest threshold distance",format(radius,".8g"),flush=True)
    out.mkdir(exist_ok=True,parents=True)
    for name,table in [("views",catalog),("pairs",edges)]:
        with (out/(name+".csv.gz")).open("xb") as fh:
            with gzip.GzipFile(filename="",mode="wb",fileobj=fh,mtime=0) as stream:
                stream.write(table.getvalue().encode("utf-8"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("ledgers","images","cache","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    project(**vars(parser.parse_args()))
