# Reconstructing the visual screens

A test unit is flagged if at least one of its views and one view eligible for training meet the screen **together**. Equal raw file digests disqualify a pair. The normal and anomalous labels play no part in computing the similarity. An eligible pair identifies a candidate for inspection. It does not establish a common site.

## Offline replay

Run `python -B scripts/check_screens.py` from the repository root. The script uses two projections.

* [views.csv.gz](results/suite_b_vision/screens/views.csv.gz) contains the 8,348 staged image records. Within each dataset, `row` is the zero-based position in the pinned ledger. Each row records the unit identifier, original split, label, fitting eligibility, SHA-256 of the original image bytes and a 64-bit difference hash. The hash encodes the eight left-to-right intensity increases in each of eight rows of a LANCZOS-resized 9 by 8 greyscale image, in row-major order with the high bit first.
* [pairs.csv.gz](results/suite_b_vision/screens/pairs.csv.gz) gives both ledger indices, cosine, Hamming distance and digest equality for every fitting-to-test view pair with cosine at least 0.97. It stores 31,388 rows. The verifier checks both endpoint types, derives digest equality and computes Hamming distances by XOR and population count. It then compares the six sets of three screen masks against the canonical and expanded panels and checks the InspecSafe-V1 training removals against the [intervention design](results/suite_b_vision/causal/design.json.gz).

| Release | Fit views × test views | Pairs scanned | S1 pairs | S2 pairs | S3 pairs | Distinct flagged units S1 / S2 / S3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| InspecSafe-V1 | 3,585 × 1,250 | 4,481,250 | 172 | 460 | 4,809 | 84 / 149 / 383 |
| MPDD | 888 × 458 | 406,704 | 207 | 2,533 | 25,802 | 83 / 306 / 424 |
| AeBAD | 521 × 1,639 | 853,919 | 0 | 42 | 777 | 0 / 29 / 286 |

S1 requires cosine at least 0.99 and a Hamming distance of at most six. S2 lowers the cosine threshold to 0.97. S3 keeps 0.97 and removes the hash constraint. On InspecSafe-V1 the maximum cosine and minimum Hamming distance can come from different image pairs. Applying the thresholds to those two extrema would flag 86 and 155 units at S1 and S2, respectively. The offline check also reproduces that difference.

The similarity prior in the observation simulations uses a separate inventory of all 2,341 staged training units, excluding byte-identical view pairs. The selection and targeted-removal screens here use only the 2,334 training units eligible for fitting.

## Repeating the pair search

The compact files permit a replay of the screen decisions. To check for pairs missing from the projection, the search must be rerun on all eligible training and test views. The [projection script](scripts/project_screens.py) takes the staged ledgers, the image tar files and the original frozen ResNet-50 feature tensors. These large intermediate inputs are external to this repository. See the [input manifest](INPUT_MANIFEST.md) and [experimental workflow](EXPERIMENTS.md). For each of `inspec`, `MPDD` and `AeBAD`, the input files are `NAME_ledger.jsonl`, `NAME.tar` and `NAME_DIGEST_r50_224.pt`, where DIGEST is the first 16 hexadecimal characters of the ledger SHA-256.

```sh
python -B scripts/project_screens.py --ledgers "$LEDGERS" --images "$IMAGE_TARS" --cache "$FEATURES" --out "$NEW_DIRECTORY"
```

The script checks the ledger and tensor digests and the SHA-256 of every staged image before using it. It reads the 3,584 feature coordinates as stored float32, normalizes the rows in float64 and computes the full cross-split dot products in float64. The CSV records 12 decimal places. The closest cosine to either threshold over 5,741,873 pairs is more than 0.00000023 away. Floating-point libraries can differ in their final digits. Compare pair indices, decisions and score precision separately from byte-level checks of the frozen files.

The InspecSafe-V1 data are credited to Liu et al. The MPDD and AeBAD unit metadata are adapted from the [Unified-IAD records](INPUT_MANIFEST.md) by L. Milani and collaborators under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Original dataset citations and terms are in the input manifest.
