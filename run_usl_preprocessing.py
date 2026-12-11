from pathlib import Path
import time
import joblib
import usl_ids_common
import pandas as pd

# Base workspace paths
TP_ROOT = Path(r"C:\Users\PC\Documents\tp_ai_cyber")
DATASETS_ROOT = TP_ROOT / "datasets"
PREPARED_ROOT = TP_ROOT / "prepared_data_usl"


def save_artifacts(part_a_res: dict, feature_sets: dict, output_dir: Path) -> None:
    """Save preprocessed splits (Parquet) and metadata/feature sets (joblib)."""
    # Create the dataset subfolder automatically if it does not exist yet
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, df_split in part_a_res["splits"].items():
        df_split.to_parquet(output_dir / f"{split_name}.parquet", index=False)

    metadata = {
        "feature_cols": part_a_res["feature_cols"],
        "drop_cols": part_a_res["drop_cols"],
        "scaler_bundle": part_a_res["scaler_bundle"],
        "feature_sets": feature_sets,
    }
    joblib.dump(metadata, output_dir / "part_a_metadata.joblib")

def artifacts_exist(artifact_dir: Path) -> bool:
    """Check whether all expected output artifacts already exist."""
    expected_files = [
        "B_train.parquet",
        "B_val.parquet",
        "B_test.parquet",
        "A_sel.parquet",
        "A_test.parquet",
        "part_a_metadata.joblib",
    ]
    return artifact_dir.exists() and all((artifact_dir / f).exists() for f in expected_files)


def load_artifacts(artifact_dir: Path) -> tuple[dict, dict]:
    """Load precomputed splits and metadata from disk."""
    split_names = ["B_train", "B_val", "B_test", "A_sel", "A_test"]
    splits = {
        name: pd.read_parquet(artifact_dir / f"{name}.parquet")
        for name in split_names
    }
    meta = joblib.load(artifact_dir / "part_a_metadata.joblib")
    part_a_res = {
        "splits": splits,
        "feature_cols": meta["feature_cols"],
        "drop_cols": meta["drop_cols"],
        "scaler_bundle": meta["scaler_bundle"],
    }
    return part_a_res, meta["feature_sets"]


def print_results(dataset_name: str, res: dict, feature_sets: dict) -> None:
    """Print Part A summary statistics, sample rows, and selected feature sets."""
    splits = res["splits"]
    feature_cols = res["feature_cols"]
    top8_2a = feature_sets["way_2a"]
    top8_2b = feature_sets["way_2b"]

    print(f"\n=== Part A Results ({dataset_name}) ===", flush=True)
    print(f"Kept features ({len(feature_cols)}):", feature_cols, flush=True)
    print(f"Dropped columns ({len(res['drop_cols'])}):", res["drop_cols"], flush=True)

    for name, df_split in splits.items():
        print(f"  {name:8s} -> {df_split.shape[0]} rows | {df_split.shape[1]} columns", flush=True)

    print("\nAttack family counts in A_test:", flush=True)
    print(splits["A_test"]["attack_family"].value_counts(), flush=True)

    print("\nFirst rows of B_train (sample features):", flush=True)
    print(splits["B_train"][feature_cols[:6]].head(), flush=True)

    print("\nTop 8 (Way 2A - label-informed):", top8_2a, flush=True)
    print("Top 8 (Way 2B - unsupervised)  :", top8_2b, flush=True)

# 1. Choose dataset ("ciciomt2024", "cicids2017", or "unsw_nb15") #  /// preprocessing pour la dataset : 
DATASET = "cicids2017"

if DATASET == "ciciomt2024":
    PATHS = [
        str(DATASETS_ROOT / "ciciomt2024" / "attacks_csv_train"),
        str(DATASETS_ROOT / "ciciomt2024" / "attacks_csv_test"),
    ]
    SPLIT_NAMES = ["train", "test"]
elif DATASET == "cicids2017":
    PATHS = [str(DATASETS_ROOT / "cicids2017")]
    SPLIT_NAMES = ["all_days"]
elif DATASET == "unsw_nb15":
    PATHS = [
        str(DATASETS_ROOT / "unsw_nb15" / "UNSW_NB15_training-set.csv"),
        str(DATASETS_ROOT / "unsw_nb15" / "UNSW_NB15_testing-set.csv"),
    ]
    SPLIT_NAMES = ["train", "test"]
else:
    raise ValueError(f"Unsupported dataset: {DATASET}")

# Verify input paths exist before running
for p in PATHS:
    if not Path(p).exists():
        raise FileNotFoundError(f"Input path not found: {p}")


FORCE_RECOMPUTE = False  # True = refaire le calcul complet, False = extraire depuis prepared_data_usl
out_dir = PREPARED_ROOT / DATASET

if not FORCE_RECOMPUTE and artifacts_exist(out_dir):
    t0 = time.time()
    print(f"[CACHE] Artifacts found in '{out_dir}'. Loading from disk...", flush=True)
    res, feature_sets = load_artifacts(out_dir)
    print(f"      Loaded in {time.time() - t0:.2f}s", flush=True)

    splits = res["splits"]
    feature_cols = res["feature_cols"]
    random_sets = feature_sets["random_8"]
    top8_2a = feature_sets["way_2a"]
    top8_2b = feature_sets["way_2b"]

    print_results(DATASET, res, feature_sets)
else:

  # 2. Run the Part A preprocessing pipeline
  t0 = time.time()
  print(f"[1/4] Loading, cleaning, splitting & scaling '{DATASET}'...", flush=True)
  res = usl_ids_common.run_part_a_pipeline(
      dataset_name=DATASET,
      paths=PATHS,
      split_names=SPLIT_NAMES,
      scaler_method="robust",
      use_log1p=True,
      clip_range=10.0,
  )

  print(f"      Done in {time.time() - t0:.1f}s", flush=True)

  splits = res["splits"]
  feature_cols = res["feature_cols"]

  # 3. Print summary statistics and sample rows
  print(f"=== Part A Results ({DATASET}) ===")
  print(f"Kept features ({len(feature_cols)}):", feature_cols)
  print(f"Dropped columns ({len(res['drop_cols'])}):", res["drop_cols"])

  for name, df_split in splits.items():
      print(f"  {name:8s} -> {df_split.shape[0]} rows | {df_split.shape[1]} columns")

  print("\nAttack family counts in A_test:")
  print(splits["A_test"]["attack_family"].value_counts())

  print("\nFirst rows of B_train (sample features):")
  print(splits["B_train"][feature_cols[:6]].head())

  # 4. Run feature selection protocols (Way 1, Way 2A, Way 2B)

  t1 = time.time()
  print("\n[2/4] Selecting feature subsets (Way 1, Way 2A, Way 2B)...", flush=True)

  random_sets = usl_ids_common.select_random_feature_sets(
      feature_cols, dataset_name=DATASET, k=8
  )
  top8_2a, _ = usl_ids_common.select_top_k_label_informed(
      splits["B_train"],
      splits["A_sel"],
      splits["B_val"],
      feature_cols,
      dataset_name=DATASET,
      k=8,
  )
  top8_2b, _ = usl_ids_common.select_top_k_unsupervised(
      splits["B_train"], feature_cols, dataset_name=DATASET, k=8
  )

  print("\nTop 8 (Way 2A - label-informed):", top8_2a)
  print("Top 8 (Way 2B - unsupervised)  :", top8_2b)

  # 5. Save artifacts into C:\Users\PC\Documents\tp_ai_cyber\prepared_data_usl\<dataset>

  t2 = time.time()
  print("\n[3/4] Saving artifacts...", flush=True)

  out_dir = PREPARED_ROOT / DATASET
  save_artifacts(
      res,
      feature_sets={"random_8": random_sets, "way_2a": top8_2a, "way_2b": top8_2b},
      output_dir=out_dir,
  )
  print(f"\nSaved artifacts to: {out_dir}")