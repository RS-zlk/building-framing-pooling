"""Evaluate all 9 existing M1_star (centroid/fixed-center trained) checkpoints on TR + VE with prior/center/contour readouts."""
import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))

from moving32 import classify, protocol
from shape import prepare

OUT = ROOT / "outputs/r2_grsl_rev_stage2a_20261204"
OUT.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def main():
    frames, sensors, _ = protocol.load_cohort_frames(protocol.read_json(protocol.DEFAULT_ADDENDUM_FILE))
    ckpt_hashes = {}
    all_rows = []
    for cohort, frame in frames.items():
        frame = frame.copy()
        for key in ("image_path", "mask_path"):
            if key in frame.columns and not all((protocol.DATA_ROOT / p).is_file() for p in frame[key]):
                archived = frame[key].str.replace("07_model_ready_dataset/", "07_model_ready_dataset_archive/", n=1, regex=False)
                assert all((protocol.DATA_ROOT / p).is_file() for p in archived), f"Missing paths in {cohort} {key}"
                frame[key] = archived
        for fold in protocol.routing_for_cohort(cohort):
            models = {}
            for seed in protocol.SEEDS:
                p = protocol.DEFAULT_MODELS_DIR / "M1_star" / fold / f"seed_{seed}" / "best.pt"
                ckpt_hashes[f"M1_star/{fold}/seed_{seed}"] = sha256(p)
                models[seed] = protocol.load_model(p, sensors[cohort], torch.device("cuda"))
            collected = []
            for batch in protocol.DataLoader(protocol.BaseRobustnessDataset(frame), batch_size=64, num_workers=4):
                ids = batch["building_id"]
                images = batch["image"].cuda(non_blocking=True)
                pairs = [prepare(mask.numpy(), (0, 0)) for mask in batch["mask"]]
                supports = torch.as_tensor(np.stack([pair[0] for pair in pairs])).cuda(non_blocking=True)
                for seed, model in models.items():
                    with torch.autocast("cuda"):
                        spatial = model.backbone.forward_spatial_stage3(model.adapter(images, sensors[cohort]))
                        scores = [classify(model, spatial, supports[:, ch]).float().cpu().numpy() for ch in range(3)]
                    collected.append(pd.DataFrame(dict(
                        cohort=cohort, fold=fold, seed=seed, building_id=ids,
                        label=batch["label"].numpy(),
                        prior=scores[0], center=scores[1], contour=scores[2],
                    )))
            table = pd.concat(collected, ignore_index=True)
            assert len(table) == len(frame) * 3 and not table.duplicated(["building_id", "seed"]).any()
            all_rows.append(table)
            print(f"done M1_star {cohort} {fold}: {len(table)}", flush=True)
    full = pd.concat(all_rows, ignore_index=True)
    full.to_parquet(OUT / "m1_star_tr_ve_0px.parquet", index=False)
    (OUT / "m1_star_hashes.json").write_text(json.dumps(ckpt_hashes, indent=2))
    print("SAVED", len(full), flush=True)


if __name__ == "__main__":
    main()
