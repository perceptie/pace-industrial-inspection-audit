# External Public Datasets, Pretrained Weights, and Staged Media Manifest

Underlying raw inspection image archives and third-party pretrained model checkpoints are not redistributed due to upstream licenses and file size. All downstream evaluation panels (`results/suite_b_vision/panels/`), 195 deterministic SQL replay witness bundles (`results/suite_a_engine/exp1/replay_witnesses.jsonl.gz`), 15 W3C PROV-O/SHACL instance graphs & manifests (`results/suite_a_engine/a2/datasets/`), and exact minimax/MILP/active certificates are included for checking the archived results. The audit replays the conveyor example from the released predictions. It does not retrain networks or rerun every archived solver job.

The [dispatch metadata](results/suite_cde_calculus/E/dispatch/) comprise two compressed tables derived from InspecSafe-V1 by Liu and colleagues, [Scientific Data](https://doi.org/10.1038/s41597-026-07796-x), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We grouped the release by folder, counted frames and linked sensor file headers. The fields describing synchronization and payload validation remain unknown. These derived tables retain the original attribution and license. Their uncompressed digests are listed in the [ecosystem audit](results/suite_a_engine/exp1/exp1_ecosystem_audit.json).

## Public Industrial Visual Inspection Releases (9 Audited Projections, 8 Dataset Families)

Seven of the nine release projections (`MPDD`, `AeBAD`, `VisA-Unified`, `DAGM2007`, `BSData`, `LSWD`, `SODM`) are projected from the pinned `Unified-IAD` metadata export (`inputs/unified_iad_metadata.csv`, SHA-256 `2b7a74d45cec8be3e3a0fa56c5a6f7b763361512d644b544870e09b5853495b6`, Hugging Face commit `87f18eb2f0f39d4f649a5f07eb264178fb3c0c33`). The [Unified-IAD benchmark by L. Milani and collaborators](https://huggingface.co/datasets/it4lia/Unified-IAD/blob/87f18eb2f0f39d4f649a5f07eb264178fb3c0c33/README.md) is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The seven metadata projections and the MPDD and AeBAD metadata derived from that export retain these terms. We selected release fields, mapped identifiers and splits to the common schema, and added derived counts and audit results. Original images remain subject to their individual dataset terms.

`VisA-Publisher` is projected from publisher `split_csv/1cls.csv` (SHA-256 `a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995`). The `InspecSafe-V1` snapshot is projected from its five recorded release audit files (digests recorded in `results/suite_a_engine/a2/datasets/InspecSafe-V1/graph_manifest.json`). In Suite B vision retraining/forensics, the three staged image benchmarks (`InspecSafe-V1`, `MPDD`, `AeBAD`) use the pinned Hugging Face commits and derived staged-image ledger SHA-256 digests listed below.

1. **InspecSafe-V1** (`3,234` units, `5,013` views; official split `2,424` train / `810` test units; Liu et al., *Scientific Data* 13(1), Art. no. 1198, 2026, `doi:10.1038/s41597-026-07796-x`; CC-BY-4.0).
   - Upstream dataset repository: https://huggingface.co/datasets/Tetrabot2026/InspecSafe-V1 (pinned revision `f3cb7d3e7827c1afc1c5bfd0524257984bba46ab`).
   - Derived ledgers/projections: Suite B `inspec_ledger.jsonl` SHA-256 `acb0eae5ece8c553c453865fb5b70f3fe3411a61a6ae033388850ea0d0dce1b6`; Suite A2 `graph_sha256 = 727296eb5d5d27dd13b9ae7fcdf3240f17246c85a2fd3bf32ebe1c44bc50c898`.
2. **MPDD** (`1,346` units; `888` train / `458` test; Jezek et al., ICUMT 2021, `doi:10.1109/icumt54235.2021.9631567`).
   - Upstream snapshot source: `Unified-IAD` commit `87f18eb2f0f39d4f649a5f07eb264178fb3c0c33` (`unified_iad_metadata.csv`).
   - Derived ledgers/projections: Suite B `MPDD_ledger.jsonl` SHA-256 `a9264786f2643f9cf7d6bb7ec3084428aaaf21938fd7bc26478cec47c76dc048`; Suite A2 `graph_sha256 = 3212a324615e769e9a2b11fa5049e44e327661db0d766ae6f6a88fdaf68eb29a`.
3. **AeBAD** (`2,160` units; `521` train / `1,639` test; Zhang et al., *Computers in Industry* 151, Art. no. 103990, 2023, `doi:10.1016/j.compind.2023.103990`).
   - Upstream snapshot source: `Unified-IAD` commit `87f18eb2f0f39d4f649a5f07eb264178fb3c0c33` (`unified_iad_metadata.csv`).
   - Derived ledgers/projections: Suite B `AeBAD_ledger.jsonl` SHA-256 `7eb14107c039c9e866217c9ca5bd46817b5639c7f508a14a6a8326ff399482cd`; Suite A2 `graph_sha256 = a0c777e0b613ca0862e31d9cb658fb01d853deff37c5cae87f51b58f096eb0b2`.
4. **VisA-Publisher** (`10,821` units; Zou et al., ECCV 2022, `doi:10.1007/978-3-031-20056-4_23`).
   - Upstream split table: publisher `split_csv/1cls.csv` (SHA-256 `a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995`); Suite A2 `graph_sha256 = 29b1ab7f566f11b771da439367adaa29924d6520b0c151602dcacba3bb0da36d`.
5. **VisA-Unified** (`10,821` units; Unified-IAD Hugging Face card pinned at exact 40-character commit `87f18eb2f0f39d4f649a5f07eb264178fb3c0c33`: https://huggingface.co/datasets/it4lia/Unified-IAD/commit/87f18eb2f0f39d4f649a5f07eb264178fb3c0c33).
   - Audited from `unified_iad_metadata.csv` + `split_csv/1cls.csv`; Suite A2 `graph_sha256 = eea30b59d3fa5778a761c49e00fb16ed47251ca8d58b11981e590527841db598`.
6. **DAGM2007** (`6,900` units; Wieler et al., Zenodo dataset version 2, 2007, `doi:10.5281/zenodo.12750201`).
   - Audited via `Unified-IAD` commit `87f18eb2f0f39d4f649a5f07eb264178fb3c0c33` (`unified_iad_metadata.csv`); Suite A2 `graph_sha256 = 9d2d15aeed4e52abfedcadea817c66ba9f5ba14b0cfa3b9aa293959a39b92ada`.
7. **BSData** (`394` units; Schlagenhauf & Landwehr, *Data in Brief* 39, Art. no. 107643, 2021, `doi:10.1016/j.dib.2021.107643`; CC-BY-4.0).
   - Audited via `Unified-IAD` commit `87f18eb2f0f39d4f649a5f07eb264178fb3c0c33` (`unified_iad_metadata.csv`); Suite A2 `graph_sha256 = 3f21a927ba923bb5df274807a24fb5ed1b30037cae54d622a0b3e15ea866fb0e`.
8. **LSWD** (`3,999` units; Kodytek et al., *F1000Research* 10, Art. no. 581, 2022, `doi:10.12688/f1000research.52903.2`; CC-BY-4.0).
   - Audited via `Unified-IAD` commit `87f18eb2f0f39d4f649a5f07eb264178fb3c0c33` (`unified_iad_metadata.csv`); Suite A2 `graph_sha256 = 59482a12016bdd6637212943eee9e274a812132dda79c1c0670747c9d808cfe9`.
9. **SODM** (`3,650` units; Jonas Werheid, *Simplified Object Detection for Manufacturing: Introducing a Low-Resolution Dataset*, Zenodo version 1.0, 2024, `doi:10.5281/zenodo.10731976`: https://zenodo.org/records/10731976).
   - Audited via `Unified-IAD` commit `87f18eb2f0f39d4f649a5f07eb264178fb3c0c33` (`unified_iad_metadata.csv`); Suite A2 `graph_sha256 = 02aaf1db723891d3e0f80ab01f9fc7f3f9125722a4b7cc9c872f7ac8a3bbdd24`.

## Case reconstruction and photographic sources

The source article reports 2,239 inspection points. The audited projection groups 5,013 images by 3,234 distinct folder identifiers, with 2,424 training and 810 test units. A folder identifier defines the unit of analysis. The projection supplies no key that maps each identifier to a persistent installation. The difference in counts does not measure overlap. The RGB input ledger includes 2,341 training units, which define the site audit scope. Comparing it with the release accounts for all 171 unstaged views. There are 170 training views across 83 absent units and one more in the partially represented normal training unit `power-Level04-Wheeled-001875`. The 810 test units retain all 1,250 views. A separate completion stress test adds up to 171 hypothetical test units.

The [per-unit projection](results/suite_b_vision/causal/staged_views.csv.gz) records the staged split, label, fit flag and view count. Given the pinned ledger, `python -B scripts/project_views.py path/to/inspec_ledger.jsonl` recomputes those rows. The site replay uses the 83 absent suffixes in [replay_case.py](scripts/replay_case.py). Seven staged training units have byte-identical test counterparts, leaving 2,334 training units and 3,585 views eligible for fitting. The [removal design](results/suite_b_vision/causal/design.json.gz) matches the digest stored in [the retraining record](results/suite_b_vision/causal/exp10_causal_retrain_expanded.json). The [population checks](scripts/check_selection.py) compare all removal lists and fit receipts with these inventories.

The [view-pair projection](SCREENS.md) reconstructs all nine screens from qualifying pairs. The archived InspecSafe-V1 design in `causal/design.json.gz` and the panel masks record their results. Combining per-unit similarity and hash extrema from different pairs would yield different selections.

Training intervention predictions are supplied in [the probability archive](results/suite_b_vision/causal/unit_predictions_expanded.json.gz). These cover all 810 test units, 15 RGB configurations, five training seeds and seven arms. The similarity ordering and prior for the active simulation use all 2,341 staged training units, excluding identically hashed view pairs. The fit pool and training intervention use 2,334. The broad candidate set agrees, but the cosine for test unit 002472 and hence the simulated mask at index 12 depend on this distinction.

The simulated site response for test unit 002314 selects the first staged training identifier in the same scene and class, 002486. The distinct byte-identical training counterpart, 002589, was withheld from fitting. The alternative analysis removes the seven test counterparts before deriving plans on 803 units.

The eight original [JPEGs](supplementary/figures/thumbnails/) are the four tunnel views of training record 002059 and test record 000489 (`tunnel-Level04-SuspendedRail`). The fourth views appear in Figure 1 and the graphical abstract. Figure 2 shows all eight. Source photographs by Liu et al., [InspecSafe-V1](https://doi.org/10.1038/s41597-026-07796-x), [dataset revision f3cb7d3](https://huggingface.co/datasets/Tetrabot2026/InspecSafe-V1/tree/f3cb7d3e7827c1afc1c5bfd0524257984bba46ab), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The 1920 × 1080 JPEG files retain their original bytes. The [photograph manifest](supplementary/figures/thumbnails/source.csv) contains the corresponding ledger digests. The rendered 3D rail cutaways in Figure 1 illustrate two possible site arrangements rather than field surveys; the physical identity of either installation is unknown.

## Official Pretrained Vision Backbones (`torchvision 0.21.0`)
All seven ImageNet-1K checkpoints were loaded with strict key-and-shape verification (`strict=True`). Exact `torchvision 0.21.0` weight enumerations (note `IMAGENET1K_V2` for ResNet-50 and MobileNetV3-Large), official checkpoint filenames, and SHA-256 digests:

| `torchvision 0.21.0` Weights Enum | Official Checkpoint File | SHA-256 Digest |
|---|---|---|
| `ResNet18_Weights.IMAGENET1K_V1` | `resnet18-f37072fd.pth` | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
| `ResNet34_Weights.IMAGENET1K_V1` | `resnet34-b627a593.pth` | `b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f` |
| `ResNet50_Weights.IMAGENET1K_V2` | `resnet50-11ad3fa6.pth` | `11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca` |
| `MobileNet_V3_Large_Weights.IMAGENET1K_V2` | `mobilenet_v3_large-5c1a4163.pth` | `5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997` |
| `ConvNeXt_Tiny_Weights.IMAGENET1K_V1` | `convnext_tiny-983f1562.pth` | `983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d` |
| `Swin_T_Weights.IMAGENET1K_V1` | `swin_t-704ceda3.pth` | `704ceda373461b0a224fcdddd75cd2a5e9f8064512ed47adbddef7f343fd147b` |
| `ViT_B_16_Weights.IMAGENET1K_V1` | `vit_b_16-c867db91.pth` | `c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9` |

### Checkpoint Retrieval & Fail-Closed SHA-256 Verification Command
The command below downloads the exact seven `torchvision 0.21.0` checkpoints and raises an explicit `RuntimeError` (non-zero exit, enforced unconditionally even under `PYTHONOPTIMIZE=1` / `-O`) if any resolved filename, cached file, or SHA-256 digest differs from the recorded table:

```bash
python3 - <<'PY'
import hashlib, pathlib, urllib.parse, torch, torchvision.models as m
expected = [
    (m.ResNet18_Weights.IMAGENET1K_V1,           'resnet18-f37072fd.pth',           'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'),
    (m.ResNet34_Weights.IMAGENET1K_V1,           'resnet34-b627a593.pth',           'b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f'),
    (m.ResNet50_Weights.IMAGENET1K_V2,           'resnet50-11ad3fa6.pth',           '11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca'),
    (m.MobileNet_V3_Large_Weights.IMAGENET1K_V2, 'mobilenet_v3_large-5c1a4163.pth', '5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997'),
    (m.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,      'convnext_tiny-983f1562.pth',      '983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d'),
    (m.Swin_T_Weights.IMAGENET1K_V1,             'swin_t-704ceda3.pth',             '704ceda373461b0a224fcdddd75cd2a5e9f8064512ed47adbddef7f343fd147b'),
    (m.ViT_B_16_Weights.IMAGENET1K_V1,           'vit_b_16-c867db91.pth',           'c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9'),
]
cdir = pathlib.Path(torch.hub.get_dir()) / 'checkpoints'
for enum, fname, want_sha in expected:
    got_name = pathlib.Path(urllib.parse.urlparse(enum.url).path).name
    if got_name != fname:
        raise RuntimeError(f'Enum {enum} resolved to {got_name}, expected {fname}')
    enum.get_state_dict(progress=False)
    p = cdir / fname
    if not p.is_file():
        raise RuntimeError(f'Missing downloaded checkpoint: {p}')
    got_sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if got_sha != want_sha:
        raise RuntimeError(f'SHA-256 mismatch for {fname}: got {got_sha}, expected {want_sha}')
    print(f'[PASS] {fname}  {got_sha}')
print('ALL 7 OFFICIAL CHECKPOINTS VERIFIED!')
PY
```
