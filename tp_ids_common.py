import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
import random
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             classification_report)

import json

OUT_DIR = r"C:\Users\PC\Documents\tp_ai_cyber\prepared_data"

SEED = 42

PATH_UNSW = "C:\\Users\\PC\\Documents\\tp_ai_cyber\\datasets\\unsw_nb15\\"
PATH_TON = "C:\\Users\\PC\\Documents\\tp_ai_cyber\\datasets\\ton_iot\\"
PATH_CIC = "C:\\Users\\PC\\Documents\\tp_ai_cyber\\datasets\\cicids2017\\"

def load_data(choice):
    # 1. Load the dataset (depends on the dataset)
    if choice == "unsw":
        train = pd.read_csv(PATH_UNSW + "UNSW_NB15_training-set.csv")
        test = pd.read_csv(PATH_UNSW + "UNSW_NB15_testing-set.csv")
        df = pd.concat([train, test], ignore_index=True)

    elif choice == "ton":
        df = pd.read_csv(PATH_TON + "Train_Test_Network.csv", low_memory=False)

    elif choice == "cic":
        files = sorted(f for f in os.listdir(PATH_CIC) if f.lower().endswith(".csv"))
        print(len(files), "CSV files")
        parts = []
        for f in files:
            parts.append(pd.read_csv(PATH_CIC + f, encoding="cp1252", low_memory=False))
        df = pd.concat(parts, ignore_index=True)

    else:
        print("Unknown dataset:", choice)
        return None

    # 2. Remove spaces around column names (same for all datasets)
    df.columns = df.columns.str.strip()
    return df

def clean_rows(df):
    n_before = len(df)

    # Only float columns can contain inf
    float_cols = df.select_dtypes("float64").columns
    df[float_cols] = df[float_cols].replace([np.inf, -np.inf], np.nan)

    # Remove rows with at least one NaN
    n_nan = int(df.isna().any(axis=1).sum())
    df = df.dropna().reset_index(drop=True)

    print("rows before:", n_before, "| rows with NaN removed:", n_nan, "| rows left:", len(df))
    return df

def drop_columns(df, choice):
    log = []  # list of (column, reason), needed for step 8

    # 1. Columns to drop (depend on the dataset)
    if choice == "unsw":
        id_cols = ["id", "srcip", "dstip", "sport", "dsport", "stime", "ltime"]
        other_cols = [("stcpb", "noisy (random TCP sequence number)"),
                      ("dtcpb", "noisy (random TCP sequence number)"),
                      ("tcprtt", "redundant (synack + ackdat)")]

    elif choice == "cic":
        id_cols = ["Flow ID", "Source IP", "Destination IP", "Source Port", "Timestamp"]
        other_cols = [("Fwd Header Length.1", "duplicate column")]
        other_cols += [(c, "constant column") for c in
                       ["Bwd PSH Flags", "Bwd URG Flags", "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk",
                        "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate"]]
        other_cols += [(c, "redundant copy") for c in
                       ["Subflow Fwd Packets", "Subflow Bwd Packets", "Subflow Fwd Bytes",
                        "Subflow Bwd Bytes", "Avg Fwd Segment Size", "Avg Bwd Segment Size"]]

    elif choice == "ton":
        id_cols = ["ts", "src_ip", "dst_ip", "src_port"]
        other_cols = [(c, "high-cardinality text") for c in
                      ["http_uri", "http_user_agent", "dns_query", "ssl_subject", "ssl_issuer", "weird_addl"]]
        other_cols += [("src_ip_bytes", "redundant (keep src_bytes)"),
                       ("dst_ip_bytes", "redundant (keep dst_bytes)")]

    else:
        print("Unknown dataset:", choice)
        return df, log

    # 2. Drop identifiers (only those present in this version of the file)
    present_ids = [c for c in id_cols if c in df.columns]
    df = df.drop(columns=present_ids)
    log += [(c, "identifier") for c in present_ids]

    # 3. Drop duplicate rows (identifiers are gone, so real duplicates appear)
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print("duplicate rows removed:", n_before - len(df), "| rows left:", len(df))

    # 4. Drop noisy / redundant columns
    present_other = [(c, r) for c, r in other_cols if c in df.columns]
    df = df.drop(columns=[c for c, r in present_other])
    log += present_other

    return df, log



def build_labels(df, choice):
    # 1. Label columns (depend on the dataset)
    if choice == "unsw":
        df["attack_cat"] = df["attack_cat"].fillna("Normal").astype(str).str.strip()
        y_bin = df["label"]
        y_multi = df["attack_cat"]
        label_cols = ["label", "attack_cat"]

    elif choice == "cic":
        # Fix the corrupted dash in the Web Attack names
        df["Label"] = df["Label"].str.replace("ï¿½", "-", regex=False)
        y_multi = df["Label"]
        y_bin = (df["Label"] != "BENIGN").astype(int)
        label_cols = ["Label"]

    elif choice == "ton":
        y_bin = df["label"]
        y_multi = df["type"].astype(str).str.strip()
        label_cols = ["label", "type"]

    else:
        print("Unknown dataset:", choice)
        return None

    # 2. Features = everything except the label columns (same for all datasets)
    X = df.drop(columns=label_cols)

    # 3. Check the classes and flag the rare ones
    counts = y_multi.value_counts()
    print("binary:", y_bin.value_counts().to_dict())
    print(counts)
    print("rare classes (< 100 rows):", counts[counts < 100].index.tolist())
    return X, y_bin, y_multi

def split_data(X, y_bin, y_multi):
    # Split first (before any fitting) to avoid leakage
    X_train, X_test, yb_train, yb_test, ym_train, ym_test = train_test_split(
        X, y_bin, y_multi,
        test_size=0.3,
        stratify=y_multi,
        random_state=SEED
    )
    print("rows (train, test):", len(X_train), len(X_test))
    print("attack share (train, test):", round(float(yb_train.mean()), 4), round(float(yb_test.mean()), 4))
    return X_train, X_test, yb_train, yb_test, ym_train, ym_test

def drop_and_log(X_train, X_test, cols, reason, log):
    X_train = X_train.drop(columns=cols)
    X_test = X_test.drop(columns=cols)
    log += [(c, reason) for c in cols]
    print(reason + ":", cols)
    return X_train, X_test, log

def drop_by_train(X_train, X_test, choice, log):
    # 1. Constant columns (a single value in train)
    cols = [c for c in X_train.columns if X_train[c].nunique(dropna=False) <= 1]
    X_train, X_test, log = drop_and_log(X_train, X_test, cols, "constant column (train)", log)

    # 2. Duplicate columns (same values in every row, verified against hash collision)
    seen = {}
    cols = []
    for c in X_train.columns:
        signature = int(pd.util.hash_pandas_object(X_train[c], index=False).sum())
        if signature in seen and any(X_train[c].equals(X_train[prev]) for prev in seen[signature]):
            cols.append(c)
        else:
            seen.setdefault(signature, []).append(c)
    X_train, X_test, log = drop_and_log(X_train, X_test, cols, "duplicate column (train)", log)

    # 3. More than 95% missing values (for ton, "-" also means missing)
    missing = X_train.isna()
    if choice == "ton":
        missing = missing | (X_train == "-")
    share = missing.mean()
    cols = share[share > 0.95].index.tolist()
    X_train, X_test, log = drop_and_log(X_train, X_test, cols, "more than 95% missing (train)", log)

    # 4. Correlation above 0.95: keep one column of each pair
    num = X_train.select_dtypes("number")
    if len(num) > 200000:
        num = num.sample(200000, random_state=SEED)  # saves memory on big datasets
    corr = num.corr().abs()
    names = corr.columns
    cols = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if corr.iloc[i, j] > 0.95 and names[i] not in cols and names[j] not in cols:
                cols.append(names[j])
    X_train, X_test, log = drop_and_log(X_train, X_test, cols, "correlation above 0.95 (train)", log)

    return X_train, X_test, log

def drop_unsw_extra(X_train, X_test, choice, log, threshold=0.99):
    if choice != "unsw":
        return X_train, X_test, log  # these lists are only for UNSW-NB15

    # 1. Near-constant columns: share of the most frequent value (train only)
    candidates = [c for c in ["is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "is_sm_ips_ports"] if c in X_train.columns]
    cols = []
    for c in candidates:
        share = X_train[c].value_counts(normalize=True).iloc[0]
        print(c, "most frequent value:", round(share * 100, 2), "%")
        if share >= threshold:
            cols.append(c)
    X_train, X_test, log = drop_and_log(X_train, X_test, cols, "near-constant (99% same value, train)", log)

    # 2. Correlated ct_ group: keep only ct_srv_src and ct_src_ltm
    ct_group = ["ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
                "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm"]
    keep = ["ct_srv_src", "ct_src_ltm"]
    cols = [c for c in ct_group if c in X_train.columns and c not in keep]
    X_train, X_test, log = drop_and_log(X_train, X_test, cols, "ct_ group: keep only ct_srv_src and ct_src_ltm", log)

    return X_train, X_test, log

def encode_text(X_train, X_test, max_values=20, min_rows=100):
    text_cols = X_train.select_dtypes(exclude="number").columns.tolist()
    print("text columns:", text_cols)
    if len(text_cols) == 0:
        return X_train, X_test

    # 1. Group rare values into "other" (counted on train only)
    for c in text_cols:
        freq = X_train[c].value_counts()
        if len(freq) > max_values:
            frequent = freq[freq >= min_rows].index
            X_train[c] = X_train[c].where(X_train[c].isin(frequent), "other")
            X_test[c] = X_test[c].where(X_test[c].isin(frequent), "other")
        print(c, "values:", len(freq), "->", X_train[c].nunique())

    # 2. Fit the encoder on train only, then apply it to test
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_train[text_cols] = enc.fit_transform(X_train[text_cols])
    X_test[text_cols] = enc.transform(X_test[text_cols])
    return X_train, X_test

def make_log(log, choice):
    log_df = pd.DataFrame(log, columns=["column", "reason"])
    print(choice, "-", len(log_df), "columns dropped")
    print(log_df.groupby("reason").size())
    print(log_df.to_string(index=False))
    # log_df.to_csv("dropped_" + choice + ".csv", index=False)  # optional: save to a file
    return log_df

def random_feature_sets(X_train, k=8, seeds=(1, 2, 3, 4, 5)):
    features = list(X_train.columns)
    sets = {}
    for seed in seeds:
        rng = random.Random(seed)
        sets[seed] = rng.sample(features, k)
        print("seed", seed, ":", sets[seed])
    return sets

def evaluate(y_true, y_pred, y_score=None, average="macro"):
    out = {
        "acc": accuracy_score(y_true, y_pred),
        "prec": precision_score(y_true, y_pred, average=average, zero_division=0),
        "rec": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=average, zero_division=0),
    }
    # Binary task only: false alarm rate, detection rate, ranking metrics
    if len(np.unique(y_true)) == 2:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        out["fpr"] = fp / (fp + tn)
        out["detection_rate"] = tp / (tp + fn)
        if y_score is not None:
            out["roc_auc"] = roc_auc_score(y_true, y_score)
            out["pr_auc"] = average_precision_score(y_true, y_score)
    return out

def per_class_report(y_true, y_pred):
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    table = pd.DataFrame(report).T
    table = table.drop(index=["accuracy", "macro avg", "weighted avg"], errors="ignore")
    return table[["precision", "recall", "f1-score", "support"]]

def check_data(X_train, X_test, yb_train, yb_test, ym_train, ym_test):
    print("same columns in train and test:", list(X_train.columns) == list(X_test.columns))
    print("text columns left:", X_train.select_dtypes(exclude="number").columns.tolist())
    print("missing values (train, test):", int(X_train.isna().sum().sum()), int(X_test.isna().sum().sum()))
    print("rows (train, test):", len(X_train), len(X_test))
    print("labels aligned (train, test):",
          X_train.index.equals(yb_train.index) and X_train.index.equals(ym_train.index),
          X_test.index.equals(yb_test.index) and X_test.index.equals(ym_test.index))
    print("classes only in test:", set(ym_test.unique()) - set(ym_train.unique()))


def prepare(choice):
    df = load_data(choice)
    df = clean_rows(df)
    df, dropped = drop_columns(df, choice)
    X, y_bin, y_multi = build_labels(df, choice)
    X_train, X_test, yb_train, yb_test, ym_train, ym_test = split_data(X, y_bin, y_multi)
    X_train, X_test, dropped = drop_by_train(X_train, X_test, choice, dropped)
    X_train, X_test, dropped = drop_unsw_extra(X_train, X_test, choice, dropped)
    X_train, X_test = encode_text(X_train, X_test)
    random_sets = random_feature_sets(X_train)
    dropped_log = pd.DataFrame(dropped, columns=["column", "reason"])
    check_data(X_train, X_test, yb_train, yb_test, ym_train, ym_test)
    return {
        "X_train": X_train, "X_test": X_test,
        "yb_train": yb_train, "yb_test": yb_test,
        "ym_train": ym_train, "ym_test": ym_test,
        "random_sets": random_sets,
        "dropped_log": dropped_log,
    }


def save_prepared(data, choice, out_dir=OUT_DIR):
    dataset_dir = os.path.join(out_dir, choice)
    os.makedirs(dataset_dir, exist_ok=True)

    data["X_train"].to_pickle(os.path.join(dataset_dir, "X_train.pkl"))
    data["X_test"].to_pickle(os.path.join(dataset_dir, "X_test.pkl"))

    data["yb_train"].to_pickle(os.path.join(dataset_dir, "yb_train.pkl"))
    data["yb_test"].to_pickle(os.path.join(dataset_dir, "yb_test.pkl"))
    data["ym_train"].to_pickle(os.path.join(dataset_dir, "ym_train.pkl"))
    data["ym_test"].to_pickle(os.path.join(dataset_dir, "ym_test.pkl"))

    data["dropped_log"].to_csv(os.path.join(dataset_dir, "dropped_log.csv"), index=False)

    with open(os.path.join(dataset_dir, "random_sets.json"), "w", encoding="utf-8") as f:
        json.dump(data["random_sets"], f, indent=2)

    print("Saved to:", dataset_dir)


def load_prepared(choice, out_dir=OUT_DIR):
    dataset_dir = os.path.join(out_dir, choice)

    X_train = pd.read_pickle(os.path.join(dataset_dir, "X_train.pkl"))
    X_test = pd.read_pickle(os.path.join(dataset_dir, "X_test.pkl"))

    yb_train = pd.read_pickle(os.path.join(dataset_dir, "yb_train.pkl"))
    yb_test = pd.read_pickle(os.path.join(dataset_dir, "yb_test.pkl"))
    ym_train = pd.read_pickle(os.path.join(dataset_dir, "ym_train.pkl"))
    ym_test = pd.read_pickle(os.path.join(dataset_dir, "ym_test.pkl"))

    dropped_log = pd.read_csv(os.path.join(dataset_dir, "dropped_log.csv"))

    with open(os.path.join(dataset_dir, "random_sets.json"), "r", encoding="utf-8") as f:
        random_sets = {int(k): v for k, v in json.load(f).items()}

    return {
        "X_train": X_train, "X_test": X_test,
        "yb_train": yb_train, "yb_test": yb_test,
        "ym_train": ym_train, "ym_test": ym_test,
        "random_sets": random_sets,
        "dropped_log": dropped_log,
    }

# if __name__ == "__main__":
#     for name in ["unsw", "cic", "ton"]:
#         data = prepare(name)
#         save_prepared(data, name)
#         print("=====", name, "=====")
#         for key, value in data.items():
#             print(key, getattr(value, "shape", len(value)))

if __name__ == "__main__":
    dataset_dir = os.path.join(OUT_DIR, "unsw")
    if os.path.exists(os.path.join(dataset_dir, "X_train.pkl")):
        data = load_prepared("unsw")
        print("Loaded existing prepared data for unsw")
    else:
        data = prepare("unsw")
        save_prepared(data, "unsw")
    for key, value in data.items():
        print(key, getattr(value, "shape", len(value)))