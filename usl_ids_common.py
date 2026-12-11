from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

SUPPORTED_DATASETS = {"ciciomt2024", "cicids2017", "unsw_nb15"}

META_AND_LABEL_COLS = {
    "is_attack",
    "attack_family",
    "label",
    "Label",
    "attack_cat",
    "_source_file",
    "_source_split",
    "_dataset",
}


def _infer_ciciomt_label_from_filename(filename: str) -> tuple[int, str]:
    """Infer (is_attack, attack_family) from a CICIoMT2024 CSV filename."""
    name = filename.strip()
    lower = name.lower()
    if lower.startswith("benign"):
        return 0, "Benign"
    if "ddos" in lower:
        return 1, "DDoS"
    if "dos" in lower:
        return 1, "DoS"
    if "recon" in lower:
        return 1, "Recon"
    if "mqtt" in lower:
        return 1, "MQTT"
    if "spoofing" in lower or "arp" in lower:
        return 1, "Spoofing"
    return 1, "Other"


def _normalize_family_name(raw_family: str) -> str:
    """Clean whitespace and standardize common attack family labels."""
    cleaned = str(raw_family).strip()
    lower = cleaned.lower()
    if lower in {"benign", "normal", ""}:
        return "Benign"
    if "ddos" in lower:
        return "DDoS"
    if lower == "dos" or lower.startswith("dos "):
        return "DoS"
    if "recon" in lower or "portscan" in lower or "scan" in lower:
        return "Recon"
    if "mqtt" in lower:
        return "MQTT"
    if "spoof" in lower or "arp" in lower:
        return "Spoofing"
    if "brute" in lower or "ftp-patator" in lower or "ssh-patator" in lower:
        return "BruteForce"
    if "web" in lower or "xss" in lower or "sql" in lower:
        return "Web"
    return cleaned


def load_and_label_dataset(
    dataset_name: str,
    paths: list[str],
    split_names: list[str] | None = None,
) -> pd.DataFrame:
    """Load CSV files/folders for CICIoMT2024, CICIDS2017, or UNSW-NB15 and attach labels."""
    dataset_key = dataset_name.strip().lower()
    if dataset_key not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")

    if split_names is not None and len(split_names) != len(paths):
        raise ValueError("split_names must have the same length as paths.")

    frames = []

    for idx, raw_path in enumerate(paths):
        p = Path(raw_path)
        split_label = split_names[idx] if split_names is not None else f"part_{idx}"

        if p.is_dir():
            csv_files = sorted(p.glob("*.csv"))
        else:
            csv_files = [p]

        for file_path in csv_files:
            df = pd.read_csv(file_path, low_memory=False)
            df.columns = [col.strip() for col in df.columns]
            df["_source_file"] = file_path.name
            df["_source_split"] = split_label
            df["_dataset"] = dataset_key

            if dataset_key == "ciciomt2024":
                if "is_attack" in df.columns and "attack_family" in df.columns:
                    df["is_attack"] = df["is_attack"].astype(int)
                    df["attack_family"] = df["attack_family"].astype(str).str.strip()
                elif "label" in df.columns or "Label" in df.columns:
                    lbl_col = "label" if "label" in df.columns else "Label"
                    raw_lbl = df[lbl_col].astype(str).str.strip()
                    df["is_attack"] = (raw_lbl.str.lower() != "benign").astype(int)
                    df["attack_family"] = raw_lbl.apply(_normalize_family_name)
                else:
                    is_att, fam = _infer_ciciomt_label_from_filename(file_path.name)
                    df["is_attack"] = is_att
                    df["attack_family"] = fam

            elif dataset_key == "cicids2017":
                label_col = next(
                    (c for c in df.columns if c.strip().lower() == "label"), None
                )
                if label_col is None:
                    raise ValueError(f"No 'Label' column found in {file_path.name}")
                raw_lbl = df[label_col].astype(str).str.strip()
                df["is_attack"] = (raw_lbl.str.upper() != "BENIGN").astype(int)
                df["attack_family"] = raw_lbl.apply(_normalize_family_name)

            elif dataset_key == "unsw_nb15":
                if "label" not in df.columns:
                    raise ValueError(f"No 'label' column found in {file_path.name}")
                df["is_attack"] = df["label"].astype(int)
                if "attack_cat" in df.columns:
                    cats = (
                        df["attack_cat"]
                        .fillna("Normal")
                        .astype(str)
                        .str.strip()
                        .replace("", "Normal")
                    )
                    df["attack_family"] = np.where(
                        df["is_attack"] == 0,
                        "Benign",
                        cats.apply(_normalize_family_name),
                    )
                else:
                    df["attack_family"] = np.where(
                        df["is_attack"] == 0, "Benign", "Attack"
                    )

            frames.append(df)

    if not frames:
        raise ValueError(f"No CSV files loaded for dataset '{dataset_name}'.")

    return pd.concat(frames, ignore_index=True)


def clean_flows(
    df: pd.DataFrame,
    dataset_name: str = "ciciomt2024",
    min_family_count: int = 100,
    rare_label: str = "Other_Rare",
) -> pd.DataFrame:
    """Replace +/-inf with NaN, drop missing/duplicate rows, and group rare attack families."""
    dataset_key = dataset_name.strip().lower()
    if dataset_key not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")

    cleaned = df.copy()

    # Replace infinite values with NaN on numeric columns
    numeric_cols = cleaned.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        cleaned[numeric_cols] = cleaned[numeric_cols].replace([np.inf, -np.inf], np.nan)

    # Drop rows with missing values and duplicate flows
    cleaned = cleaned.dropna().reset_index(drop=True)
    cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)

    # Group attack families with fewer than min_family_count rows
    attack_mask = cleaned["is_attack"] == 1
    if attack_mask.any() and "attack_family" in cleaned.columns:
        family_counts = cleaned.loc[attack_mask, "attack_family"].value_counts()
        rare_families = family_counts[family_counts < min_family_count].index.tolist()
        if rare_families:
            cleaned.loc[
                attack_mask & cleaned["attack_family"].isin(rare_families),
                "attack_family",
            ] = rare_label

    return cleaned


def get_dataset_preset_drop_cols(
    dataset_name: str, keep_dst_port: bool = False
) -> list[str]:
    """Return dataset-specific columns to drop before fitting statistical drop rules."""
    dataset_key = dataset_name.strip().lower()
    if dataset_key not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")

    if dataset_key == "ciciomt2024":
        return [
            "Telnet",
            "SMTP",
            "IRC",
            "DHCP",
        ]

    elif dataset_key == "cicids2017":
        cols = [
            "Flow ID",
            "Source IP",
            "Destination IP",
            "Source Port",
            "Timestamp",
            "Fwd Header Length.1",
            "Bwd PSH Flags",
            "Bwd URG Flags",
            "Fwd Avg Bytes/Bulk",
            "Fwd Avg Packets/Bulk",
            "Fwd Avg Bulk Rate",
            "Bwd Avg Bytes/Bulk",
            "Bwd Avg Packets/Bulk",
            "Bwd Avg Bulk Rate",
            "Subflow Fwd Packets",
            "Subflow Fwd Bytes",
            "Subflow Bwd Packets",
            "Subflow Bwd Bytes",
            "Avg Fwd Segment Size",
            "Avg Bwd Segment Size",
        ]
        if not keep_dst_port:
            cols.append("Destination Port")
        return cols

    else:  # unsw_nb15
        return [
            "id",
            "srcip",
            "dstip",
            "sport",
            "dsport",
            "stime",
            "ltime",
            "stcpb",
            "dtcpb",
            "tcprtt",
            "is_ftp_login",
            "ct_ftp_cmd",
            "ct_flw_http_mthd",
            "is_sm_ips_ports",
        ]


def fit_feature_drop_list(
    b_train_df: pd.DataFrame,
    dataset_name: str,
    keep_dst_port: bool = False,
    max_missing_ratio: float = 0.95,
    corr_threshold: float = 0.95,
) -> tuple[list[str], list[str]]:
    """Fit column drop list on B_train only and return (drop_cols, kept_numeric_features)."""
    dataset_key = dataset_name.strip().lower()
    if dataset_key not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")

    numeric_candidates = [
        col
        for col in b_train_df.select_dtypes(include=[np.number]).columns
        if col not in META_AND_LABEL_COLS
    ]

    preset_drops = [
        col
        for col in get_dataset_preset_drop_cols(dataset_key, keep_dst_port=keep_dst_port)
        if col in numeric_candidates
    ]

    drop_cols = list(dict.fromkeys(preset_drops))

    # 1. Drop columns with more than max_missing_ratio missing values on B_train
    remaining = [c for c in numeric_candidates if c not in drop_cols]
    if remaining:
        na_ratios = b_train_df[remaining].isna().mean()
        high_na = na_ratios[na_ratios > max_missing_ratio].index.tolist()
        for col in high_na:
            if col not in drop_cols:
                drop_cols.append(col)

    # 2. Drop zero-variance (constant) columns on B_train
    remaining = [c for c in numeric_candidates if c not in drop_cols]
    if remaining:
        variances = b_train_df[remaining].var(numeric_only=True)
        zero_var = variances[variances <= 0.0].index.tolist()
        for col in zero_var:
            if col not in drop_cols:
                drop_cols.append(col)

    # 3. Drop one feature in each pair with correlation above corr_threshold on B_train
    remaining = [c for c in numeric_candidates if c not in drop_cols]
    if len(remaining) > 1 and corr_threshold < 1.0:
        corr_matrix = b_train_df[remaining].corr().abs()
        upper = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        high_corr = [
            col for col in upper.columns if (upper[col] > corr_threshold).any()
        ]
        for col in high_corr:
            if col not in drop_cols:
                drop_cols.append(col)

    kept_features = [c for c in numeric_candidates if c not in drop_cols]
    return drop_cols, kept_features


def apply_feature_drop_list(
    df: pd.DataFrame, drop_cols: list[str]
) -> pd.DataFrame:
    """Drop the precomputed drop_cols from a DataFrame split."""
    cols_present = [c for c in drop_cols if c in df.columns]
    return df.drop(columns=cols_present).reset_index(drop=True)


def _stratified_split_attacks(
    attack_df: pd.DataFrame,
    sel_ratio: float = 0.20,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split attack rows into A_sel and A_test stratified by attack_family."""
    if attack_df.empty:
        return attack_df.copy(), attack_df.copy()

    rng = np.random.default_rng(seed)
    sel_parts = []
    test_parts = []

    for _, group in attack_df.groupby("attack_family", dropna=False):
        shuffled_idx = rng.permutation(group.index.to_numpy())
        shuffled_group = group.loc[shuffled_idx]
        n_rows = len(shuffled_group)
        n_sel = int(round(sel_ratio * n_rows))
        if n_rows > 1:
            n_sel = max(1, min(n_rows - 1, n_sel))
        sel_parts.append(shuffled_group.iloc[:n_sel])
        test_parts.append(shuffled_group.iloc[n_sel:])

    a_sel = pd.concat(sel_parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    a_test = pd.concat(test_parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return a_sel, a_test


def make_unsupervised_splits(
    df: pd.DataFrame,
    dataset_name: str = "ciciomt2024",
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Create B_train (60%), B_val (20%), B_test (20%), A_sel (20% stratified), and A_test (80%)."""
    dataset_key = dataset_name.strip().lower()
    if dataset_key not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")

    benign_df = (
        df[df["is_attack"] == 0]
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    attack_df = (
        df[df["is_attack"] == 1]
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )

    n_benign = len(benign_df)
    train_end = int(0.60 * n_benign)
    val_end = int(0.80 * n_benign)

    b_train = benign_df.iloc[:train_end].reset_index(drop=True)
    b_val = benign_df.iloc[train_end:val_end].reset_index(drop=True)
    b_test = benign_df.iloc[val_end:].reset_index(drop=True)

    a_sel, a_test = _stratified_split_attacks(attack_df, sel_ratio=0.20, seed=seed)

    return {
        "B_train": b_train,
        "B_val": b_val,
        "B_test": b_test,
        "A_sel": a_sel,
        "A_test": a_test,
    }



def _get_scaler_instance(method: str):
    """Return a scikit-learn scaler instance for the requested method."""
    scaler_key = method.strip().lower()
    if scaler_key == "robust":
        return RobustScaler()
    if scaler_key == "standard":
        return StandardScaler()
    if scaler_key == "minmax":
        return MinMaxScaler()
    raise ValueError(f"Unsupported scaler method: {method}")


def _apply_log1p_cols(
    df: pd.DataFrame, log_cols: list[str]
) -> pd.DataFrame:
    """Apply log1p safely (clipping negative values at 0) to specified columns."""
    out = df.copy()
    valid_cols = [c for c in log_cols if c in out.columns]
    if valid_cols:
        safe_vals = np.maximum(out[valid_cols].to_numpy(dtype=np.float64), 0.0)
        out[valid_cols] = np.log1p(safe_vals)
    return out


def fit_feature_scaler(
    b_train_df: pd.DataFrame,
    feature_cols: list[str],
    dataset_name: str = "ciciomt2024",
    scaler_method: str = "robust",
    use_log1p: bool = False,
    log_cols: list[str] | None = None,
) -> dict:
    """Fit optional log1p column list and scaler on B_train only."""
    dataset_key = dataset_name.strip().lower()
    if dataset_key not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")

    active_log_cols: list[str] = []
    train_transformed = b_train_df[feature_cols].copy()

    if use_log1p:
        if log_cols is not None:
            active_log_cols = [c for c in log_cols if c in feature_cols]
        else:
            # Default: non-negative numeric features with positive skew on B_train
            non_neg_cols = [
                c
                for c in feature_cols
                if (train_transformed[c].min() >= 0.0)
                and (train_transformed[c].skew() > 1.0)
            ]
            active_log_cols = non_neg_cols
        train_transformed = _apply_log1p_cols(train_transformed, active_log_cols)

    scaler = _get_scaler_instance(scaler_method)
    scaler.fit(train_transformed)

    return {
        "scaler": scaler,
        "scaler_method": scaler_method.strip().lower(),
        "use_log1p": use_log1p,
        "log_cols": active_log_cols,
        "feature_cols": list(feature_cols),
    }


def apply_feature_scaler(
    df: pd.DataFrame,
    scaler_bundle: dict,
    clip_range: float | None = 10.0,
) -> pd.DataFrame:
    """Apply fitted log1p, scaler, and optional [-clip_range, +clip_range] clipping."""
    out = df.copy()
    feat_cols = scaler_bundle["feature_cols"]
    vals_df = out[feat_cols].copy()

    if scaler_bundle["use_log1p"] and scaler_bundle["log_cols"]:
        vals_df = _apply_log1p_cols(vals_df, scaler_bundle["log_cols"])

    scaled_vals = scaler_bundle["scaler"].transform(vals_df)

    if clip_range is not None:
        scaled_vals = np.clip(scaled_vals, -abs(clip_range), abs(clip_range))

    out[feat_cols] = scaled_vals
    return out

def run_part_a_pipeline(
    dataset_name: str,
    paths: list[str],
    split_names: list[str] | None = None,
    seed: int = 42,
    min_family_count: int = 100,
    rare_label: str = "Other_Rare",
    keep_dst_port: bool = False,
    max_missing_ratio: float = 0.95,
    corr_threshold: float = 0.95,
    scaler_method: str = "robust",
    use_log1p: bool = False,
    log_cols: list[str] | None = None,
    clip_range: float | None = 10.0,
) -> dict:
    """Run all Part A preprocessing steps for CICIoMT2024, CICIDS2017, or UNSW-NB15."""
    dataset_key = dataset_name.strip().lower()
    if dataset_key not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")

    # 1. Load CSVs and standardize labels/metadata
    raw_df = load_and_label_dataset(
        dataset_name=dataset_key,
        paths=paths,
        split_names=split_names,
    )

    # 2. Clean +/-inf, missing rows, duplicates, and rare attack families
    clean_df = clean_flows(
        df=raw_df,
        dataset_name=dataset_key,
        min_family_count=min_family_count,
        rare_label=rare_label,
    )

    # 3. Split benign (60/20/20) and attacks (20/80 stratified)
    raw_splits = make_unsupervised_splits(
        df=clean_df,
        dataset_name=dataset_key,
        seed=seed,
    )

    # 4. Fit drop list on B_train only and apply to all splits
    drop_cols, feature_cols = fit_feature_drop_list(
        b_train_df=raw_splits["B_train"],
        dataset_name=dataset_key,
        keep_dst_port=keep_dst_port,
        max_missing_ratio=max_missing_ratio,
        corr_threshold=corr_threshold,
    )
    dropped_splits = {
        name: apply_feature_drop_list(split_df, drop_cols=drop_cols)
        for name, split_df in raw_splits.items()
    }

    # 5. Fit scaler (and optional log1p) on B_train only and apply to all splits
    scaler_bundle = fit_feature_scaler(
        b_train_df=dropped_splits["B_train"],
        feature_cols=feature_cols,
        dataset_name=dataset_key,
        scaler_method=scaler_method,
        use_log1p=use_log1p,
        log_cols=log_cols,
    )
    scaled_splits = {
        name: apply_feature_scaler(split_df, scaler_bundle=scaler_bundle, clip_range=clip_range)
        for name, split_df in dropped_splits.items()
    }

    # Quick sanity checks (no NaN/inf in features, no attack rows in B_train/B_val)
    assert int(scaled_splits["B_train"]["is_attack"].sum()) == 0, "Attack rows leaked into B_train!"
    assert int(scaled_splits["B_val"]["is_attack"].sum()) == 0, "Attack rows leaked into B_val!"
    for name, split_df in scaled_splits.items():
        arr = split_df[feature_cols].to_numpy(dtype=np.float64)
        assert np.isfinite(arr).all(), f"Non-finite values found in {name} features!"

    return {
        "splits": scaled_splits,
        "feature_cols": feature_cols,
        "drop_cols": drop_cols,
        "scaler_bundle": scaler_bundle,
        "clean_df": clean_df,
    }


def _validate_dataset(dataset_name: str) -> str:
    dataset_key = dataset_name.strip().lower()
    if dataset_key not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")
    return dataset_key


def select_random_feature_sets(
    feature_cols: list[str],
    dataset_name: str,
    k: int = 8,
    seeds: list[int] | None = None,
) -> dict[int, list[str]]:
    """Way 1: Sample k features at random across multiple seeds for shared IF/AE evaluation."""
    _validate_dataset(dataset_name)
    if seeds is None:
        seeds = [0, 1, 2, 3, 4]
    if k > len(feature_cols):
        raise ValueError(f"Requested k={k}, but only {len(feature_cols)} features available.")

    feature_sets: dict[int, list[str]] = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(np.array(feature_cols, dtype=object), size=k, replace=False)
        feature_sets[seed] = list(chosen)

    return feature_sets


def select_top_k_label_informed(
    b_train_df: pd.DataFrame,
    a_sel_df: pd.DataFrame,
    b_val_df: pd.DataFrame,
    feature_cols: list[str],
    dataset_name: str,
    k: int = 8,
    seed: int = 42,
    n_estimators: int = 100,
) -> tuple[list[str], pd.DataFrame]:
    """Way 2A: Rank features via RF importance on (B_train + A_sel) and permutation on (B_val + A_sel)."""
    _validate_dataset(dataset_name)
    if a_sel_df.empty:
        raise ValueError("A_sel is empty; cannot compute label-informed feature importance.")

    train_rank_df = pd.concat([b_train_df, a_sel_df], ignore_index=True)
    val_rank_df = pd.concat([b_val_df, a_sel_df], ignore_index=True)

    X_tr = train_rank_df[feature_cols].to_numpy(dtype=np.float64)
    y_tr = train_rank_df["is_attack"].to_numpy(dtype=int)

    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(X_tr, y_tr)

    X_va = val_rank_df[feature_cols].to_numpy(dtype=np.float64)
    y_va = val_rank_df["is_attack"].to_numpy(dtype=int)

    perm = permutation_importance(
        rf,
        X_va,
        y_va,
        n_repeats=5,
        random_state=seed,
        n_jobs=-1,
    )

    ranking_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "rf_impurity_importance": rf.feature_importances_,
            "perm_importance_mean": perm.importances_mean,
            "perm_importance_std": perm.importances_std,
        }
    ).sort_values(
        by=["perm_importance_mean", "rf_impurity_importance"],
        ascending=False,
    ).reset_index(drop=True)

    top_k = ranking_df["feature"].iloc[:k].tolist()
    return top_k, ranking_df


def select_top_k_unsupervised(
    b_train_scaled_df: pd.DataFrame,
    feature_cols: list[str],
    dataset_name: str,
    k: int = 8,
    corr_distance_threshold: float = 0.5,
) -> tuple[list[str], pd.DataFrame]:
    """Way 2B: Cluster correlated features on B_train, pick one per cluster, rank by std."""
    _validate_dataset(dataset_name)
    if len(feature_cols) == 0:
        return [], pd.DataFrame(columns=["feature", "cluster", "std"])

    # Compute distance matrix from |correlation| (clipped to [0, 1] for numerical safety)
    corr = b_train_scaled_df[feature_cols].corr().abs().fillna(0.0).to_numpy(dtype=np.float64).copy()
    np.fill_diagonal(corr, 1.0)
    dist_matrix = np.clip(1.0 - corr, 0.0, 1.0)
    dist_matrix = 0.5 * (dist_matrix + dist_matrix.T)
    np.fill_diagonal(dist_matrix, 0.0)

    stds = b_train_scaled_df[feature_cols].std(ddof=0).fillna(0.0)

    if len(feature_cols) == 1:
        ranking_df = pd.DataFrame(
            {"feature": feature_cols, "cluster": [1], "std": [float(stds.iloc[0])]}
        )
        return list(feature_cols), ranking_df

    condensed_dist = squareform(dist_matrix, checks=False)
    Z = linkage(condensed_dist, method="average")
    cluster_ids = fcluster(Z, t=corr_distance_threshold, criterion="distance")

    cluster_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "cluster": cluster_ids,
            "std": [float(stds[col]) for col in feature_cols],
        }
    )

    # Keep the highest-std feature as the representative of each cluster
    representatives = (
        cluster_df.sort_values(by="std", ascending=False)
        .groupby("cluster", as_index=False)
        .first()
        .sort_values(by="std", ascending=False)
        .reset_index(drop=True)
    )

    top_k = representatives["feature"].iloc[:k].tolist()
    return top_k, representatives


def _validate_dataset(dataset_name: str) -> str:
    dataset_key = dataset_name.strip().lower()
    if dataset_key not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")
    return dataset_key


def compute_threshold(
    scores_ben_val: np.ndarray,
    dataset_name: str = "ciciomt2024",
    method: str = "percentile",
    fpr_target: float = 0.05,
    k_sigma: float = 3.0,
) -> float:
    """Compute anomaly threshold on benign validation scores (B_val) only."""
    _validate_dataset(dataset_name)
    s_val = np.asarray(scores_ben_val, dtype=np.float64)
    s_val = s_val[np.isfinite(s_val)]
    if s_val.size == 0:
        raise ValueError("scores_ben_val is empty or non-finite.")

    mode = method.strip().lower()
    if mode == "percentile":
        q = np.clip(1.0 - float(fpr_target), 0.0, 1.0)
        return float(np.quantile(s_val, q))
    if mode in {"mean_std", "mean+k_std"}:
        return float(np.mean(s_val) + k_sigma * np.std(s_val, ddof=1))
    if mode in {"mad", "robust"}:
        med = float(np.median(s_val))
        mad = float(np.median(np.abs(s_val - med)))
        return float(med + k_sigma * 1.4826 * mad)

    raise ValueError(f"Unsupported threshold method: {method}")


def evaluate(
    scores_ben_val,
    scores_ben_test,
    scores_att,
    fams_att,
    fpr_target=0.05,
):
    thr = np.quantile(scores_ben_val, 1 - fpr_target)  # fixed-FPR threshold on B_val
    y = np.r_[np.zeros(len(scores_ben_test)), np.ones(len(scores_att))]
    s = np.r_[scores_ben_test, scores_att]
    out = {
        "roc_auc": roc_auc_score(y, s),
        "pr_auc": average_precision_score(y, s),
        "fpr_test": float((scores_ben_test > thr).mean()),
        "det_rate": float((scores_att > thr).mean()),
    }
    out["per_family"] = {
        f: float((scores_att[fams_att == f] > thr).mean())
        for f in np.unique(fams_att)
    }
    return out