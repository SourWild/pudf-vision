"""
Phase 1 – Step 3: Fit 1PL IRT model and extract per-sample difficulty.

Pipeline:
  1. Merge all per-model response JSON files into a single .jsonlines file
     (format required by py-irt).
  2. Train the IRT model with py-irt's IrtModelTrainer.
  3. Extract `diff` (difficulty) per item_id from best_parameters.
  4. Save  {sample_id: difficulty}  as  difficulty_map.json.

Usage:
  cd /home/students/code/pudf_vision
  python phase1_difficulty/fit_irt.py --config config.yaml
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import get_logger, load_config, load_json, save_json

logger = get_logger("fit_irt")


# ── Step 1: merge per-model JSONs → single .jsonlines ────────────────────────

def merge_responses(response_dir: Path, output_jsonl: Path) -> int:
    """
    Read every <subject_id>.json in *response_dir* and write them as
    newline-delimited JSON to *output_jsonl*.

    Each input file has the structure:
        {"subject_id": "...", "responses": {"sample_id": 0/1, ...}}

    The merged .jsonlines has one line per subject with the same format.
    """
    files = sorted(response_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No response JSON files found in {response_dir}")

    count = 0
    with open(output_jsonl, "w") as out:
        for fpath in files:
            with open(fpath) as f:
                data = json.load(f)

            subject_id = data.get("subject_id")
            responses  = data.get("responses", {})

            if not subject_id or not responses:
                logger.warning(f"Skipping malformed file: {fpath}")
                continue

            # py-irt expects 0/1 integer responses
            clean = {k: int(v) for k, v in responses.items()}
            line  = {"subject_id": subject_id, "responses": clean}
            out.write(json.dumps(line) + "\n")
            count += 1
            logger.info(f"  Added subject '{subject_id}'  ({len(clean)} items)")

    logger.info(f"Merged {count} subjects → {output_jsonl}")
    return count


# ── Step 2: fit IRT model ─────────────────────────────────────────────────────

def fit_irt(jsonl_path: Path, irt_output_dir: Path, cfg_irt: dict) -> dict:
    """
    Fit a 1PL IRT model with py-irt and return the best_params dict.

    best_params keys (from OneParamLog.export()):
        "diff"        : List[float]  – one value per item
        "ability"     : List[float]  – one value per subject
        "item_ids"    : List[str]    – parallel to diff
        "subject_ids" : List[str]    – parallel to ability
        "irt_model"   : str
    """
    from py_irt.config import IrtConfig
    from py_irt.training import IrtModelTrainer

    model_type = cfg_irt.get("model_type", "1pl")
    epochs     = cfg_irt.get("epochs", 2000)
    device     = cfg_irt.get("device", "cpu")
    lr         = cfg_irt.get("lr", 0.1)
    seed       = cfg_irt.get("seed", 42)

    irt_output_dir.mkdir(parents=True, exist_ok=True)

    config = IrtConfig(
        model_type=model_type,
        epochs=epochs,
        lr=lr,
        seed=seed,
    )

    logger.info(f"Fitting {model_type.upper()} IRT model  "
                f"(epochs={epochs}, device={device}) …")

    trainer = IrtModelTrainer(
        data_path=jsonl_path,
        config=config,
        verbose=True,
    )
    trainer.train(device=device)

    best_params = trainer.best_params
    if best_params is None:
        logger.warning("best_params is None – using last_params instead")
        best_params = trainer.last_params

    # Persist raw best_params for inspection / reuse
    raw_path = irt_output_dir / "best_parameters.json"
    save_json(best_params, str(raw_path))
    logger.info(f"Raw IRT parameters saved → {raw_path}")

    return best_params


# ── Step 3: extract difficulty map ───────────────────────────────────────────

def extract_difficulty_map(best_params: dict) -> Dict[str, float]:
    """
    Convert IRT best_params to {sample_id: difficulty} dict.

    best_params["item_ids"] is the list of sample IDs in the same order as
    best_params["diff"].
    """
    item_ids   = best_params["item_ids"]
    diff_vals  = best_params["diff"]

    if len(item_ids) != len(diff_vals):
        raise ValueError(
            f"Mismatch: {len(item_ids)} item_ids vs {len(diff_vals)} diff values"
        )

    diff_map = {sid: float(d) for sid, d in zip(item_ids, diff_vals)}
    logger.info(f"Extracted difficulty for {len(diff_map)} items")

    # Quick stats
    import statistics
    vals = list(diff_map.values())
    logger.info(f"  diff  min={min(vals):.3f}  max={max(vals):.3f}  "
                f"mean={statistics.mean(vals):.3f}  "
                f"stdev={statistics.stdev(vals):.3f}")
    return diff_map


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Merge responses, fit IRT model, extract difficulty map"
    )
    parser.add_argument("--config",       default="config.yaml")
    parser.add_argument("--output-dir",   default=None)
    parser.add_argument("--skip-merge",   action="store_true",
                        help="Skip merge step if merged.jsonlines already exists")
    parser.add_argument("--skip-fit",     action="store_true",
                        help="Skip IRT fitting if best_parameters.json already exists")
    args = parser.parse_args()

    cfg      = load_config(args.config)
    base_dir = Path(args.output_dir or cfg["output_dir"])
    resp_dir = base_dir / "responses"
    irt_dir  = base_dir / "irt"
    irt_dir.mkdir(parents=True, exist_ok=True)

    log_file = str(irt_dir / "fit_irt.log")
    global logger
    logger = get_logger("fit_irt", log_file=log_file)

    # ── Step 1: Merge ────────────────────────────────────────────────────────
    merged_jsonl = irt_dir / "merged_responses.jsonlines"
    if merged_jsonl.exists() and args.skip_merge:
        logger.info(f"[SKIP] Using existing {merged_jsonl}")
    else:
        n = merge_responses(resp_dir, merged_jsonl)
        logger.info(f"Merge complete: {n} subjects written")

    # ── Step 2: Fit IRT ──────────────────────────────────────────────────────
    raw_params_path = irt_dir / "best_parameters.json"
    if raw_params_path.exists() and args.skip_fit:
        logger.info(f"[SKIP] Loading existing IRT params from {raw_params_path}")
        best_params = load_json(str(raw_params_path))
    else:
        best_params = fit_irt(merged_jsonl, irt_dir, cfg["irt"])

    # ── Step 3: Extract difficulty map ───────────────────────────────────────
    diff_map = extract_difficulty_map(best_params)

    diff_map_path = base_dir / "difficulty_map.json"
    save_json(diff_map, str(diff_map_path))
    logger.info(f"Difficulty map saved → {diff_map_path}  ({len(diff_map)} entries)")

    # Also save subject abilities for reference
    subject_abilities = {
        sid: float(a)
        for sid, a in zip(best_params["subject_ids"], best_params["ability"])
    }
    save_json(subject_abilities, str(irt_dir / "subject_abilities.json"))
    logger.info("Subject abilities saved → irt/subject_abilities.json")


if __name__ == "__main__":
    main()
