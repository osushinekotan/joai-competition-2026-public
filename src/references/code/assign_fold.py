import numpy as np
import polars as pl
from sklearn.model_selection import BaseCrossValidator


def assign_folds(
    df: pl.DataFrame,
    cross_validator: BaseCrossValidator,
    y_col: str | None = None,
    group_col: str | None = None,
) -> pl.DataFrame:
    """Assign a 'fold' column to the DataFrame.

    Args:
        df: Input DataFrame.
        cross_validator: An instance of a scikit-learn cross-validator (e.g., KFold, StratifiedKFold).
        y_col: Optional name of the target column for stratification (if applicable).
        group_col: Optional name of the group column for group-based splitting (if applicable).

    Returns:
        DataFrame with an added 'fold' column (int, 0-indexed).
    """
    n = len(df)
    fold_array = np.full(n, -1, dtype=int)

    for fold_idx, (_, val_idx) in enumerate(
        cross_validator.split(
            X=np.zeros(n),
            y=df[y_col].to_numpy() if y_col is not None else None,
            groups=df[group_col].to_numpy() if group_col is not None else None,
        )
    ):
        fold_array[val_idx] = fold_idx

    return df.with_columns(pl.Series("fold", fold_array))
