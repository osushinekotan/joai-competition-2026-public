"""A014_stacking: Ridge stacking of multiple base model predictions."""

from __future__ import annotations

import importlib
import json
import os
from functools import reduce
from pathlib import Path

import numpy as np
import polars as pl
import rootutils
from sklearn.linear_model import Ridge
from sklearn.model_selection import BaseCrossValidator, GroupKFold

rootutils.setup_root(__file__, indicator="pyproject.toml", pythonpath=True, cwd=False)

TARGET_COL = "lever"


def set_seed(seed: int) -> None:
    """再現性のためにシードを固定."""
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_base_predictions(
    work_dir: Path,
    base_models: list[tuple[str, str]],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """各 base model の OOF/test 予測を読み込み、id で結合して返す.

    Returns:
        oof_merged_df: id, sample_id, lever, pred_0, pred_1, ...
        test_merged_df: id, pred_0, pred_1, ...
    """
    oof_dfs: list[pl.DataFrame] = []
    test_dfs: list[pl.DataFrame] = []

    for i, (major, minor) in enumerate(base_models):
        base_dir = work_dir / "output" / major / minor
        pred_col = f"pred_{i}"

        oof_df = pl.read_parquet(base_dir / "oof_preds.parquet")
        oof_dfs.append(oof_df.select("id", "sample_id", TARGET_COL, pl.col("prediction").alias(pred_col)))

        test_df = pl.read_parquet(base_dir / "test_preds.parquet")
        test_dfs.append(test_df.select("id", pl.col(TARGET_COL).alias(pred_col)))

    def join_on_id(left: pl.DataFrame, right: pl.DataFrame) -> pl.DataFrame:
        # 共通列（id）を除いた右側の列だけを結合
        new_cols = [c for c in right.columns if c not in left.columns]
        return left.join(right.select("id", *new_cols), on="id", how="inner")

    oof_merged_df = reduce(join_on_id, oof_dfs)
    test_merged_df = reduce(join_on_id, test_dfs)

    return oof_merged_df, test_merged_df


def assign_folds(
    df: pl.DataFrame,
    cross_validator: BaseCrossValidator,
    group_col: str | None = None,
) -> pl.DataFrame:
    """DataFrame に fold 列を追加."""
    n = len(df)
    fold_array = np.full(n, -1, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(
        cross_validator.split(
            X=np.zeros(n),
            groups=df[group_col].to_numpy() if group_col is not None else None,
        )
    ):
        fold_array[val_idx] = fold_idx
    return df.with_columns(pl.Series("fold", fold_array))


def main(config: str = "configs.v01_default", debug: bool = False) -> None:

    mod = importlib.import_module(config)
    cfg = mod.Config()

    if debug:
        cfg.debug = True

    if cfg.debug:
        cfg.n_folds = 2
        cfg.train_folds = list(range(cfg.n_folds))
        cfg.output_dir = cfg.work_dir / "output" / "debug" / cfg.major_version / cfg.minor_version
        cfg.output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(cfg.seed)
    print(f"Output: {cfg.output_dir}")
    print(f"Base models: {cfg.base_models}")

    oof_features_df, test_features_df = load_base_predictions(cfg.work_dir, cfg.base_models)

    pred_cols = [c for c in oof_features_df.columns if c.startswith("pred_")]
    print(f"Stacking features: {pred_cols}")
    print(f"OOF samples: {len(oof_features_df)}, Test samples: {len(test_features_df)}")

    if cfg.debug:
        sample_ids = oof_features_df["sample_id"].unique().head(100).to_list()
        oof_features_df = oof_features_df.filter(pl.col("sample_id").is_in(sample_ids))
        print(f"Debug mode: OOF={len(oof_features_df)}")

    cv = GroupKFold(n_splits=cfg.n_folds)
    oof_features_df = assign_folds(oof_features_df, cv, group_col=cfg.group_col)

    X_train = oof_features_df.select(pred_cols).to_numpy()
    y_train = oof_features_df[TARGET_COL].to_numpy()
    X_test = test_features_df.select(pred_cols).to_numpy()

    # train の lever 範囲で clipping
    clip_min = float(y_train.min())
    clip_max = float(y_train.max())
    print(f"Clip range: [{clip_min:.6f}, {clip_max:.6f}]")

    oof_preds = np.full(len(oof_features_df), np.nan)
    test_preds_all: list[np.ndarray] = []
    fold_array = oof_features_df["fold"].to_numpy()

    for fold in cfg.train_folds:
        print(f"\nFold {fold}")
        fold_dir = cfg.output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        tr_idx = fold_array != fold
        val_idx = fold_array == fold

        X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
        X_val, y_val = X_train[val_idx], y_train[val_idx]
        print(f"  Train: {len(X_tr)}, Val: {len(X_val)}")

        model = Ridge(alpha=cfg.ridge_alpha)
        model.fit(X_tr, y_tr)

        val_pred = np.clip(model.predict(X_val), clip_min, clip_max)
        oof_preds[val_idx] = val_pred

        fold_mse = float(np.mean((val_pred - y_val) ** 2))
        print(f"  Fold {fold} MSE: {fold_mse:.6f}")

        val_preds_df = (
            oof_features_df.filter(pl.col("fold") == fold).drop("fold").with_columns(pl.Series("prediction", val_pred))
        )
        val_preds_df.write_parquet(fold_dir / "val_preds.parquet")

        fold_metrics = {"mse": fold_mse}
        with open(fold_dir / "metrics.json", "w") as f:
            json.dump(fold_metrics, f, indent=2)

        test_preds_all.append(np.clip(model.predict(X_test), clip_min, clip_max))

    print("\nAggregation")

    # OOF 予測の保存と評価（結合 OOF から MSE 算出、fold 平均ではない）
    oof_preds_df = oof_features_df.drop("fold").with_columns(pl.Series("prediction", oof_preds))
    oof_preds_df.write_parquet(cfg.output_dir / "oof_preds.parquet")

    valid_mask = ~np.isnan(oof_preds)
    oof_mse = float(np.mean((oof_preds[valid_mask] - y_train[valid_mask]) ** 2))
    with open(cfg.output_dir / "oof_metrics.json", "w") as f:
        json.dump({"mse": oof_mse}, f, indent=2)
    print(f"OOF MSE: {oof_mse:.6f}")

    # base model との比較
    for major, minor in cfg.base_models:
        base_metrics_path = cfg.work_dir / "output" / major / minor / "oof_metrics.json"
        if base_metrics_path.exists():
            with open(base_metrics_path) as f:
                base_mse = json.load(f)["mse"]
            print(f"  Base {major}/{minor} OOF MSE: {base_mse:.6f}")

    # テスト予測（fold 間平均）
    test_pred_mean = np.mean(test_preds_all, axis=0)
    test_preds_df = test_features_df.select("id").with_columns(pl.Series(TARGET_COL, test_pred_mean))
    test_preds_df.write_parquet(cfg.output_dir / "test_preds.parquet")

    # submission の検証と保存
    sample_submission_df = pl.read_csv(cfg.competition_data_dir / "sample_submission.csv")
    submission_df = test_preds_df
    assert submission_df.columns == sample_submission_df.columns, (
        f"Schema mismatch: {submission_df.columns} != {sample_submission_df.columns}"
    )
    assert len(submission_df) == len(sample_submission_df), (
        f"Length mismatch: {len(submission_df)} != {len(sample_submission_df)}"
    )
    submission_df.write_csv(cfg.output_dir / "submission.csv")
    print(f"Submission shape: {submission_df.shape}")
    print(f"Output saved to: {cfg.output_dir}")


if __name__ == "__main__":
    import tyro

    tyro.cli(main)
