"""A013_acceleration: 2次差分（加速度）特徴量を追加した Dual-Path モデル."""

from __future__ import annotations

import importlib
import json
import os
import time
from typing import NamedTuple

import numpy as np
import polars as pl
import rootutils
import torch
import torch.nn as nn
from schedulefree import AdamWScheduleFree
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, Dataset

rootutils.setup_root(__file__, indicator="pyproject.toml", pythonpath=True, cwd=False)

TEMPORAL_PREFIX = "f_temporal_"
STATIC_PREFIX = "f_static_"

META_COLS = ["id", "sample_id", "mouse_id", "day_n", "time"]
TARGET_COL = "lever"


def set_seed(seed: int) -> None:
    """再現性のためにシードを固定."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def assign_folds(
    df: pl.DataFrame,
    cross_validator,
    y_col: str | None = None,
    group_col: str | None = None,
) -> pl.DataFrame:
    """DataFrameにfold列を追加."""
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


def get_brain_cols(df: pl.DataFrame) -> list[str]:
    """META_COLSとTARGET_COL以外のカラムをBRAIN_COLSとして取得."""
    exclude = set(META_COLS) | {TARGET_COL, "fold"}
    return [c for c in df.columns if c not in exclude]


def add_temporal_brain_features(df: pl.DataFrame, brain_cols: list[str]) -> pl.DataFrame:
    """脳活動カラムを f_temporal_ prefix 付きカラムとして追加."""
    return df.with_columns([pl.col(c).alias(f"{TEMPORAL_PREFIX}{c}") for c in brain_cols])


def add_temporal_time_feature(df: pl.DataFrame) -> pl.DataFrame:
    """time を f_temporal_time として追加."""
    return df.with_columns(pl.col("time").cast(pl.Float64).alias(f"{TEMPORAL_PREFIX}time"))


def add_temporal_session_deviation_features(df: pl.DataFrame, brain_cols: list[str]) -> pl.DataFrame:
    """各脳活動カラムについて、セッション（sample_id）平均からの乖離を特徴量化."""
    return df.with_columns(
        [
            (pl.col(c) - pl.col(c).mean().over("sample_id")).alias(f"{TEMPORAL_PREFIX}session_dev_{c}")
            for c in brain_cols
        ]
    )


def add_temporal_mouse_day_deviation_features(dfs: list[pl.DataFrame], brain_cols: list[str]) -> list[pl.DataFrame]:
    """各脳活動カラムについて、マウス×日の平均からの乖離を特徴量化.

    train+test 結合データから (mouse_id, day_n) ごとの平均を算出し、各フレームとの差分を計算する。
    """
    select_cols = ["mouse_id", "day_n", *brain_cols]
    combined_df = pl.concat([df.select(select_cols) for df in dfs])
    means_df = combined_df.group_by(["mouse_id", "day_n"]).agg(
        [pl.col(c).mean().alias(f"_mean_{c}") for c in brain_cols]
    )

    temp_cols = [f"_mean_{c}" for c in brain_cols]
    dev_exprs = [(pl.col(c) - pl.col(f"_mean_{c}")).alias(f"{TEMPORAL_PREFIX}mouse_day_dev_{c}") for c in brain_cols]
    return [
        df.join(means_df, on=["mouse_id", "day_n"], how="left").with_columns(dev_exprs).drop(temp_cols) for df in dfs
    ]


def _offset_label(n: int) -> str:
    """オフセット値からラベル文字列を生成（例: -1 → 'n1', 2 → 'p2'）."""
    return f"n{abs(n)}" if n < 0 else f"p{n}"


def add_temporal_shift_features(
    df: pl.DataFrame,
    brain_cols: list[str],
    offsets: list[int],
) -> pl.DataFrame:
    """各脳活動カラムについて、session 内でシフトした値を特徴量化.

    offset が負 → 過去方向 (value[t-|n|])
    offset が正 → 未来方向 (value[t+n])
    """
    exprs = [
        pl.col(c).shift(-n).over("sample_id").fill_null(0.0).alias(f"{TEMPORAL_PREFIX}shift_{_offset_label(n)}_{c}")
        for n in offsets
        for c in brain_cols
    ]
    return df.with_columns(exprs)


def add_temporal_diff_features(
    df: pl.DataFrame,
    brain_cols: list[str],
    offsets: list[int],
) -> pl.DataFrame:
    """各脳活動カラムについて、session 内の時間方向差分を特徴量化.

    offset が負 → 過去方向 (value[t] - value[t-|n|])
    offset が正 → 未来方向 (value[t] - value[t+n])
    """
    exprs = [
        (pl.col(c) - pl.col(c).shift(-n).over("sample_id"))
        .fill_null(0.0)
        .alias(f"{TEMPORAL_PREFIX}diff_{_offset_label(n)}_{c}")
        for n in offsets
        for c in brain_cols
    ]
    return df.with_columns(exprs)


def add_temporal_accel_features(
    df: pl.DataFrame,
    brain_cols: list[str],
    offsets: list[int],
) -> pl.DataFrame:
    """各脳活動カラムについて、session 内の2次差分（加速度）を特徴量化.

    離散2次微分: accel[t] = value[t] - 2 * value[t-n] + value[t-2n]
    offset が負 → 過去方向、正 → 未来方向（diff_offsets と同じ規約）。
    """
    exprs = [
        (pl.col(c) - 2 * pl.col(c).shift(-n).over("sample_id") + pl.col(c).shift(-2 * n).over("sample_id"))
        .fill_null(0.0)
        .alias(f"{TEMPORAL_PREFIX}accel_{_offset_label(n)}_{c}")
        for n in offsets
        for c in brain_cols
    ]
    return df.with_columns(exprs)


def _build_rolling_expr(col: str, window: int, method_name: str, alias: str) -> pl.Expr:
    """rolling 統計量の式を構築（負: 過去方向、正: 未来方向 reverse で実現）."""
    abs_w = abs(window)
    expr = pl.col(col)
    if window > 0:
        expr = expr.reverse()
    expr = getattr(expr, method_name)(abs_w, min_samples=1)
    if window > 0:
        expr = expr.reverse()
    return expr.over("sample_id").fill_nan(0.0).fill_null(0.0).alias(alias)


def _add_temporal_rolling(
    df: pl.DataFrame,
    brain_cols: list[str],
    windows: list[int],
    method_name: str,
    prefix: str,
) -> pl.DataFrame:
    """各脳活動カラムについて、session 内の rolling 統計量を特徴量化.

    window が負 → 過去方向、正 → 未来方向。
    """
    exprs = [
        _build_rolling_expr(c, w, method_name, f"{TEMPORAL_PREFIX}{prefix}_{_offset_label(w)}_{c}")
        for w in windows
        for c in brain_cols
    ]
    return df.with_columns(exprs)


def add_static_day_feature(df: pl.DataFrame) -> pl.DataFrame:
    """day_n を f_static_day_n として追加."""
    return df.with_columns(pl.col("day_n").cast(pl.Float64).alias(f"{STATIC_PREFIX}day_n"))


def add_static_session_order_feature(df: pl.DataFrame) -> pl.DataFrame:
    """sample_id 末尾の連番から当日のセッション順序を特徴量化."""
    return df.with_columns(
        pl.col("sample_id").str.extract(r"_(\d+)$", 1).cast(pl.Float64).alias(f"{STATIC_PREFIX}session_order_in_day")
    )


def add_static_cumulative_session_feature(dfs: list[pl.DataFrame]) -> list[pl.DataFrame]:
    """マウスごとの通算セッション番号を特徴量化."""
    col_name = f"{STATIC_PREFIX}cumulative_session_count"

    all_samples_df = pl.concat(
        [
            df.select("sample_id", "mouse_id", "day_n")
            .unique(subset=["sample_id"])
            .with_columns(pl.col("sample_id").str.extract(r"_(\d+)$", 1).cast(pl.Int64).alias("_session_order"))
            for df in dfs
        ]
    ).unique(subset=["sample_id"])

    cumulative_df = (
        all_samples_df.sort(["mouse_id", "day_n", "_session_order"])
        .with_columns(pl.lit(1).alias("_one"))
        .with_columns(pl.col("_one").cum_sum().over("mouse_id").sub(1).cast(pl.Float64).alias(col_name))
        .select("sample_id", col_name)
    )

    return [df.join(cumulative_df, on="sample_id", how="left") for df in dfs]


ROLLING_CONFIGS = [
    ("rolling_mean_windows", "rolling_mean", "rmean"),
    ("rolling_std_windows", "rolling_std", "rstd"),
    ("rolling_min_windows", "rolling_min", "rmin"),
    ("rolling_max_windows", "rolling_max", "rmax"),
    ("rolling_median_windows", "rolling_median", "rmedian"),
]


def add_all_features(dfs: list[pl.DataFrame], brain_cols: list[str], cfg) -> list[pl.DataFrame]:
    """全ての prefix 付き特徴量を一括追加."""
    # Temporal: 生の脳活動 + time
    dfs = [add_temporal_brain_features(df, brain_cols) for df in dfs]
    dfs = [add_temporal_time_feature(df) for df in dfs]

    # Temporal: セッション乖離（sample_id 内の平均との差分）
    dfs = [add_temporal_session_deviation_features(df, brain_cols) for df in dfs]

    # Temporal: マウス×日乖離（train+test 結合平均との差分）
    dfs = add_temporal_mouse_day_deviation_features(dfs, brain_cols)

    # Temporal: shift（シフト値）
    if cfg.shift_offsets is not None:
        dfs = [add_temporal_shift_features(df, brain_cols, cfg.shift_offsets) for df in dfs]

    # Temporal: diff（1次差分）
    if cfg.diff_offsets is not None:
        dfs = [add_temporal_diff_features(df, brain_cols, cfg.diff_offsets) for df in dfs]

    # Temporal: accel（2次差分 = 加速度）
    if cfg.accel_offsets is not None:
        dfs = [add_temporal_accel_features(df, brain_cols, cfg.accel_offsets) for df in dfs]

    # Temporal: rolling 統計量
    for attr, method_name, prefix in ROLLING_CONFIGS:
        windows = getattr(cfg, attr)
        if windows is not None:
            dfs = [_add_temporal_rolling(df, brain_cols, windows, method_name, prefix) for df in dfs]

    # Static
    dfs = [add_static_day_feature(df) for df in dfs]
    dfs = [add_static_session_order_feature(df) for df in dfs]
    dfs = add_static_cumulative_session_feature(dfs)
    return dfs


def collect_feature_cols(df: pl.DataFrame) -> tuple[list[str], list[str]]:
    """prefix でカラム名を自動収集."""
    temporal_cols = [c for c in df.columns if c.startswith(TEMPORAL_PREFIX)]
    static_cols = [c for c in df.columns if c.startswith(STATIC_PREFIX)]
    return temporal_cols, static_cols


def build_category_mappings(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
) -> tuple[dict[str, int], dict[tuple[str, int], int]]:
    """train+test の union から mouse_id / (mouse_id, day_n) のマッピングを構築."""
    all_df = pl.concat([train_df.select("mouse_id", "day_n"), test_df.select("mouse_id", "day_n")])

    unique_mouse_ids = sorted(all_df["mouse_id"].unique().to_list())
    mouse_id_map = {mid: idx for idx, mid in enumerate(unique_mouse_ids)}

    unique_mouse_days = sorted(all_df.select("mouse_id", "day_n").unique().rows())
    mouse_day_map = {(mid, day): idx for idx, (mid, day) in enumerate(unique_mouse_days)}

    return mouse_id_map, mouse_day_map


class DualPathModel(nn.Module):
    """Dual-Path: 時系列は CNN+BiLSTM、静的は MLP で処理し、融合して予測するモデル."""

    def __init__(
        self,
        temporal_in_channels: int,
        hidden_channels: int,
        num_cnn_layers: int,
        kernel_size: int,
        hidden_size: int,
        num_lstm_layers: int,
        dropout: float,
        static_in_dim: int,
        num_mouse_ids: int,
        mouse_embed_dim: int,
        num_mouse_days: int,
        mouse_day_embed_dim: int,
        static_hidden_dim: int,
        static_dropout: float,
        fusion_mode: str = "lstm",
    ) -> None:
        super().__init__()
        self.fusion_mode = fusion_mode

        # --- Temporal path: CNN + BiLSTM ---
        cnn_layers: list[nn.Module] = []
        for i in range(num_cnn_layers):
            c_in = temporal_in_channels if i == 0 else hidden_channels
            cnn_layers.extend(
                [
                    nn.Conv1d(c_in, hidden_channels, kernel_size=kernel_size, padding=kernel_size // 2),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
        self.cnn = nn.Sequential(*cnn_layers)

        self.lstm = nn.LSTM(
            input_size=hidden_channels,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )

        # --- Static path: Embeddings + MLP ---
        self.mouse_embed = nn.Embedding(num_mouse_ids, mouse_embed_dim)
        self.mouse_day_embed = nn.Embedding(num_mouse_days, mouse_day_embed_dim)

        static_mlp_in = static_in_dim + mouse_embed_dim + mouse_day_embed_dim
        self.static_mlp = nn.Sequential(
            nn.Linear(static_mlp_in, static_hidden_dim),
            nn.ReLU(),
            nn.Dropout(static_dropout),
            nn.Linear(static_hidden_dim, static_hidden_dim),
        )

        # --- Fusion ---
        fusion_in_dim = hidden_size * 2 + static_hidden_dim
        if fusion_mode == "lstm":
            self.fusion_lstm = nn.LSTM(
                input_size=fusion_in_dim,
                hidden_size=hidden_size,
                num_layers=1,
                dropout=0.0,
                bidirectional=True,
                batch_first=True,
            )
            self.head = nn.Linear(hidden_size * 2, 1)
        elif fusion_mode == "linear":
            self.head = nn.Sequential(
                nn.Linear(fusion_in_dim, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, 1),
            )
        else:
            msg = f"Unknown fusion_mode: {fusion_mode}"
            raise ValueError(msg)

    def forward(
        self,
        temporal_x: torch.Tensor,
        static_x: torch.Tensor,
        mouse_ids: torch.Tensor,
        mouse_day_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            temporal_x: (B, T, temporal_in_channels) 時系列特徴量
            static_x: (B, static_in_dim) 静的特徴量
            mouse_ids: (B,) マウスIDインデックス
            mouse_day_ids: (B,) マウス×日インデックス
        Returns:
            (B, T) フレーム単位の予測値
        """
        # --- Temporal path ---
        h = temporal_x.transpose(1, 2)
        h = self.cnn(h)
        h = h.transpose(1, 2)
        h, _ = self.lstm(h)

        # --- Static path ---
        m_emb = self.mouse_embed(mouse_ids)
        md_emb = self.mouse_day_embed(mouse_day_ids)
        s = torch.cat([static_x, m_emb, md_emb], dim=1)
        s = self.static_mlp(s)

        seq_len = temporal_x.shape[1]
        s = s.unsqueeze(1).expand(-1, seq_len, -1)

        # --- Fusion ---
        fused = torch.cat([h, s], dim=2)
        if self.fusion_mode == "lstm":
            fused, _ = self.fusion_lstm(fused)
        return self.head(fused).squeeze(-1)


def masked_mse_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """パディング部分を除外したMSE損失."""
    max_seq_len = predictions.shape[1]
    mask = torch.arange(max_seq_len, device=predictions.device).unsqueeze(0) < lengths.unsqueeze(1)
    sq_error = (predictions - targets) ** 2
    return (sq_error * mask).sum() / mask.sum()


class SequenceData(NamedTuple):
    """prepare_sequences の戻り値."""

    sample_ids: list[str]
    temporal_features: list[np.ndarray]
    static_features: list[np.ndarray]
    targets: list[np.ndarray]
    lengths: list[int]
    frame_ids: list[list[str]]
    mouse_id_indices: list[int]
    mouse_day_indices: list[int]
    day_ns: list[int]


def prepare_sequences(
    df: pl.DataFrame,
    temporal_cols: list[str],
    static_cols: list[str],
    mouse_id_map: dict[str, int],
    mouse_day_map: dict[tuple[str, int], int],
    has_target: bool = True,
) -> SequenceData:
    """sample_id単位でシーケンスを構築（temporal/static を分離）."""
    grouped = df.group_by("sample_id", maintain_order=True)

    sample_ids: list[str] = []
    temporal_features_list: list[np.ndarray] = []
    static_features_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    lengths: list[int] = []
    frame_ids: list[list[str]] = []
    mouse_id_indices: list[int] = []
    mouse_day_indices: list[int] = []
    day_ns: list[int] = []

    for sample_id, group_df in grouped:
        sid = sample_id[0] if isinstance(sample_id, tuple) else sample_id
        seq_len = len(group_df)

        # 時系列特徴量: フレームごとに異なる (seq_len, n_temporal)
        temporal_feat = group_df.select(temporal_cols).to_numpy().astype(np.float32)

        # 静的特徴量: サンプル内一定なので先頭行から1回だけ取得 (n_static,)
        static_feat = group_df[0].select(static_cols).to_numpy().flatten().astype(np.float32)

        if has_target:
            target = group_df[TARGET_COL].to_numpy().astype(np.float32)
        else:
            target = np.zeros(seq_len, dtype=np.float32)

        mid = group_df["mouse_id"][0]
        day = group_df["day_n"][0]

        sample_ids.append(sid)
        temporal_features_list.append(temporal_feat)
        static_features_list.append(static_feat)
        targets_list.append(target)
        lengths.append(seq_len)
        frame_ids.append(group_df["id"].to_list())
        mouse_id_indices.append(mouse_id_map[mid])
        mouse_day_indices.append(mouse_day_map[(mid, day)])
        day_ns.append(int(day))

    return SequenceData(
        sample_ids=sample_ids,
        temporal_features=temporal_features_list,
        static_features=static_features_list,
        targets=targets_list,
        lengths=lengths,
        frame_ids=frame_ids,
        mouse_id_indices=mouse_id_indices,
        mouse_day_indices=mouse_day_indices,
        day_ns=day_ns,
    )


class BrainActivityDataset(Dataset):
    """脳活動シーケンスデータセット（temporal/static 分離、カテゴリ埋め込みインデックス付き）."""

    def __init__(
        self,
        temporal_features_list: list[np.ndarray],
        static_features_list: list[np.ndarray],
        targets_list: list[np.ndarray],
        lengths: list[int],
        mouse_id_indices: list[int],
        mouse_day_indices: list[int],
        day_ns: list[int],
    ) -> None:
        self.temporal_features_list = temporal_features_list
        self.static_features_list = static_features_list
        self.targets_list = targets_list
        self.lengths = lengths
        self.mouse_id_indices = mouse_id_indices
        self.mouse_day_indices = mouse_day_indices
        self.day_ns = day_ns

    @classmethod
    def from_sequence_data(cls, seq: SequenceData) -> BrainActivityDataset:
        """SequenceData から直接構築."""
        return cls(
            temporal_features_list=seq.temporal_features,
            static_features_list=seq.static_features,
            targets_list=seq.targets,
            lengths=seq.lengths,
            mouse_id_indices=seq.mouse_id_indices,
            mouse_day_indices=seq.mouse_day_indices,
            day_ns=seq.day_ns,
        )

    def __len__(self) -> int:
        return len(self.temporal_features_list)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, int]:
        return (
            torch.from_numpy(self.temporal_features_list[idx]),
            torch.from_numpy(self.static_features_list[idx]),
            torch.from_numpy(self.targets_list[idx]),
            self.lengths[idx],
            self.mouse_id_indices[idx],
            self.mouse_day_indices[idx],
            self.day_ns[idx],
        )


def collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """バッチ内の最大長にパディング（temporal のみ）、static は stack."""
    temporal_raw, static_raw, targets_raw, lengths_raw, mouse_ids_raw, mouse_day_ids_raw, day_ns_raw = zip(*batch)
    lengths = torch.tensor(lengths_raw, dtype=torch.long)
    mouse_ids = torch.tensor(mouse_ids_raw, dtype=torch.long)
    mouse_day_ids = torch.tensor(mouse_day_ids_raw, dtype=torch.long)
    day_ns = torch.tensor(day_ns_raw, dtype=torch.long)
    max_len = lengths.max().item()

    batch_size = len(temporal_raw)
    n_temporal = temporal_raw[0].shape[1]

    padded_temporal = torch.zeros(batch_size, max_len, n_temporal)
    padded_targets = torch.zeros(batch_size, max_len)
    for i in range(batch_size):
        seq_len = lengths[i].item()
        padded_temporal[i, :seq_len] = temporal_raw[i]
        padded_targets[i, :seq_len] = targets_raw[i]

    static_features = torch.stack(static_raw)

    return padded_temporal, static_features, padded_targets, lengths, mouse_ids, mouse_day_ids, day_ns


def apply_cutmix_batch(
    temporal: torch.Tensor,
    targets: torch.Tensor,
    lengths: torch.Tensor,
    mouse_ids: torch.Tensor,
    day_ns: torch.Tensor,
    cutmix_prob: float,
    cutmix_alpha: float,
    cutmix_day_window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """バッチ内で同一 mouse_id かつ ±N 日以内のサンプル間で CutMix を適用.

    Args:
        temporal: (B, T, C) 時系列特徴量
        targets: (B, T) ターゲット
        lengths: (B,) 各サンプルの実際の長さ
        mouse_ids: (B,) マウスIDインデックス
        day_ns: (B,) 各サンプルの day_n
        cutmix_prob: 各サンプルへの適用確率
        cutmix_alpha: Beta 分布パラメータ
        cutmix_day_window: day_n の許容範囲（±N 日）

    Returns:
        CutMix 適用後の (temporal, targets)
    """
    temporal = temporal.clone()
    targets = targets.clone()

    groups: dict[int, list[int]] = {}
    for i, mid in enumerate(mouse_ids.tolist()):
        groups.setdefault(mid, []).append(i)

    day_ns_list = day_ns.tolist()

    for indices in groups.values():
        if len(indices) < 2:
            continue

        # パートナーはシフトで自分自身を回避
        perm = np.random.permutation(len(indices))
        partner_perm = np.roll(perm, 1)

        for src_pos, dst_pos in zip(perm, partner_perm):
            if np.random.rand() > cutmix_prob:
                continue

            idx_a = indices[src_pos]
            idx_b = indices[dst_pos]

            if abs(day_ns_list[idx_a] - day_ns_list[idx_b]) > cutmix_day_window:
                continue

            len_a = lengths[idx_a].item()
            len_b = lengths[idx_b].item()
            min_len = min(len_a, len_b)

            if min_len < 2:
                continue

            lam = np.random.beta(cutmix_alpha, cutmix_alpha)
            cut_len = max(1, int((1 - lam) * min_len))
            start_a = np.random.randint(0, len_a - cut_len + 1)
            start_b = np.random.randint(0, len_b - cut_len + 1)

            temporal[idx_a, start_a : start_a + cut_len] = temporal[idx_b, start_b : start_b + cut_len].clone()
            targets[idx_a, start_a : start_a + cut_len] = targets[idx_b, start_b : start_b + cut_len].clone()

    return temporal, targets


def apply_jittering(
    temporal: torch.Tensor,
    lengths: torch.Tensor,
    sigma: float,
    prob: float = 1.0,
) -> torch.Tensor:
    """時系列特徴量にガウスノイズを付加（Jittering）.

    Args:
        temporal: (B, T, C) 時系列特徴量
        lengths: (B,) 各サンプルの実際の長さ
        sigma: ガウスノイズの標準偏差
        prob: 各サンプルへの適用確率

    Returns:
        ノイズ付加後の temporal
    """
    noise = torch.randn_like(temporal) * sigma
    apply_mask = torch.rand(temporal.shape[0], device=temporal.device) < prob
    max_seq_len = temporal.shape[1]
    seq_mask = torch.arange(max_seq_len, device=temporal.device).unsqueeze(0) < lengths.unsqueeze(1)
    # apply_mask: サンプル単位, seq_mask: パディング除外 → 両方で有効な部分のみノイズ付加
    noise = noise * (apply_mask.unsqueeze(1) & seq_mask).unsqueeze(2)
    return temporal + noise


def apply_cutout(
    temporal: torch.Tensor,
    lengths: torch.Tensor,
    max_ratio: float,
    prob: float = 0.5,
) -> torch.Tensor:
    """時系列特徴量の一部区間をゼロで埋める（Cutout）.

    Args:
        temporal: (B, T, C) 時系列特徴量
        lengths: (B,) 各サンプルの実際の長さ
        max_ratio: マスクする最大割合（実際の長さに対する比率）
        prob: 各サンプルへの適用確率

    Returns:
        Cutout 適用後の temporal
    """
    temporal = temporal.clone()
    batch_size = temporal.shape[0]
    for i in range(batch_size):
        if np.random.rand() > prob:
            continue
        seq_len = lengths[i].item()
        if seq_len < 2:
            continue
        cut_len = max(1, int(np.random.uniform(0, max_ratio) * seq_len))
        start = np.random.randint(0, seq_len - cut_len + 1)
        temporal[i, start : start + cut_len] = 0.0
    return temporal


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer,
    device: torch.device,
    cutmix_enabled: bool = False,
    cutmix_prob: float = 0.5,
    cutmix_alpha: float = 1.0,
    cutmix_day_window: int = 14,
    jittering_enabled: bool = False,
    jittering_sigma: float = 0.05,
    jittering_prob: float = 1.0,
    cutout_enabled: bool = False,
    cutout_prob: float = 0.5,
    cutout_max_ratio: float = 0.2,
) -> float:
    """1エポック分の学習."""
    model.train()
    optimizer.train()
    total_loss = 0.0
    n_batches = 0
    for batch in loader:
        temporal, static, targets, lengths, mouse_ids, mouse_day_ids, day_ns = (t.to(device) for t in batch)

        if cutmix_enabled:
            temporal, targets = apply_cutmix_batch(
                temporal, targets, lengths, mouse_ids, day_ns, cutmix_prob, cutmix_alpha, cutmix_day_window
            )

        if jittering_enabled:
            temporal = apply_jittering(temporal, lengths, jittering_sigma, jittering_prob)

        if cutout_enabled:
            temporal = apply_cutout(temporal, lengths, cutout_max_ratio, cutout_prob)

        optimizer.zero_grad()
        preds = model(temporal, static, mouse_ids, mouse_day_ids)
        loss = masked_mse_loss(preds, targets, lengths)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / n_batches


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, list[np.ndarray], list[np.ndarray]]:
    """評価: MSE算出と予測値取得."""
    model.eval()
    total_sq_error = 0.0
    total_count = 0
    all_preds: list[np.ndarray] = []
    all_lengths: list[np.ndarray] = []

    for batch in loader:
        temporal, static, targets, lengths, mouse_ids, mouse_day_ids, _day_ns = (t.to(device) for t in batch)

        preds = model(temporal, static, mouse_ids, mouse_day_ids)
        max_seq_len = temporal.shape[1]
        mask = torch.arange(max_seq_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
        sq_error = (preds - targets) ** 2
        total_sq_error += (sq_error * mask).sum().item()
        total_count += mask.sum().item()
        all_preds.append(preds.cpu().numpy())
        all_lengths.append(lengths.cpu().numpy())

    mse = total_sq_error / total_count
    return mse, all_preds, all_lengths


def extract_predictions(
    all_preds: list[np.ndarray],
    all_lengths: list[np.ndarray],
    frame_ids: list[list[str]],
) -> pl.DataFrame:
    """予測値をフレーム単位に展開してDataFrameで返す."""
    ids: list[str] = []
    pred_values: list[float] = []
    sample_idx = 0
    for batch_preds, batch_lens in zip(all_preds, all_lengths):
        for i, seq_len in enumerate(batch_lens):
            ids.extend(frame_ids[sample_idx])
            pred_values.extend(batch_preds[i, :seq_len].tolist())
            sample_idx += 1
    return pl.DataFrame({"id": ids, "prediction": pred_values})


def scale_columns(
    df: pl.DataFrame,
    cols: list[str],
    scaled_values: np.ndarray,
) -> pl.DataFrame:
    """DataFrame の指定カラムをスケーリング済みの値で置換."""
    return df.with_columns([pl.Series(c, scaled_values[:, i]) for i, c in enumerate(cols)])


def scale_temporal_and_static(
    df: pl.DataFrame,
    temporal_cols: list[str],
    static_cols: list[str],
    temporal_scaler: RobustScaler,
    static_scaler: RobustScaler,
    *,
    fit: bool = False,
) -> pl.DataFrame:
    """temporal / static カラムをそれぞれスケーリングして置換."""
    if fit:
        temporal_scaled = temporal_scaler.fit_transform(df.select(temporal_cols).to_numpy())
        static_scaled = static_scaler.fit_transform(df.select(static_cols).to_numpy())
    else:
        temporal_scaled = temporal_scaler.transform(df.select(temporal_cols).to_numpy())
        static_scaled = static_scaler.transform(df.select(static_cols).to_numpy())
    df = scale_columns(df, temporal_cols, temporal_scaled)
    df = scale_columns(df, static_cols, static_scaled)
    return df


def main(config: str = "configs.v01_default", debug: bool = False) -> None:

    mod = importlib.import_module(config)
    cfg = mod.Config()

    if debug:
        cfg.debug = True

    if cfg.debug:
        cfg.epochs = 2
        cfg.n_folds = 2
        cfg.train_folds = list(range(cfg.n_folds))
        cfg.output_dir = cfg.work_dir / "output" / "debug" / cfg.major_version / cfg.minor_version
        cfg.output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Output: {cfg.output_dir}")

    train_df = pl.read_csv(cfg.competition_data_dir / "train.csv")
    test_df = pl.read_csv(cfg.competition_data_dir / "test.csv")
    brain_cols = get_brain_cols(train_df)
    print(f"Brain columns: {len(brain_cols)}")
    print(f"Train: {len(train_df)}, Test: {len(test_df)}")

    mouse_id_map, mouse_day_map = build_category_mappings(train_df, test_df)
    num_mouse_ids = len(mouse_id_map)
    num_mouse_days = len(mouse_day_map)
    print(f"Mouse IDs: {num_mouse_ids}, Mouse-Day pairs: {num_mouse_days}")

    [train_df, test_df] = add_all_features([train_df, test_df], brain_cols, cfg)

    temporal_cols, static_cols = collect_feature_cols(train_df)
    print(f"Temporal columns: {len(temporal_cols)}")
    print(f"Static columns: {len(static_cols)}")

    # デバッグ時はtrainのサンプル数を制限
    if cfg.debug:
        sample_ids = train_df["sample_id"].unique().head(100).implode()
        train_df = train_df.filter(pl.col("sample_id").is_in(sample_ids))
        print(f"Debug mode: Train={len(train_df)}")

    cv = GroupKFold(n_splits=cfg.n_folds)
    train_df = assign_folds(train_df, cv, group_col=cfg.group_col)

    for fold in cfg.train_folds:
        print(f"\nFold {fold}")
        fold_start = time.time()
        fold_dir = cfg.output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        # overwrite=False かつ既に学習済みならスキップ
        metrics_path = fold_dir / "metrics.json"
        if not cfg.overwrite and metrics_path.exists():
            with open(metrics_path) as f:
                fold_metrics = json.load(f)
            print(f"  Skipped (already trained). MSE: {fold_metrics['mse']:.6f}")
            continue

        tr_df = train_df.filter(pl.col("fold") != fold)
        val_df = train_df.filter(pl.col("fold") == fold)
        print(f"  Train: {len(tr_df)}, Val: {len(val_df)}")

        temporal_scaler = RobustScaler()
        static_scaler = RobustScaler()
        tr_scaled_df = scale_temporal_and_static(
            tr_df, temporal_cols, static_cols, temporal_scaler, static_scaler, fit=True
        )
        val_scaled_df = scale_temporal_and_static(val_df, temporal_cols, static_cols, temporal_scaler, static_scaler)
        test_scaled_df = scale_temporal_and_static(test_df, temporal_cols, static_cols, temporal_scaler, static_scaler)

        tr_seq = prepare_sequences(
            tr_scaled_df, temporal_cols, static_cols, mouse_id_map, mouse_day_map, has_target=True
        )
        val_seq = prepare_sequences(
            val_scaled_df, temporal_cols, static_cols, mouse_id_map, mouse_day_map, has_target=True
        )
        test_seq = prepare_sequences(
            test_scaled_df, temporal_cols, static_cols, mouse_id_map, mouse_day_map, has_target=False
        )

        tr_ds = BrainActivityDataset.from_sequence_data(tr_seq)
        val_ds = BrainActivityDataset.from_sequence_data(val_seq)
        test_ds = BrainActivityDataset.from_sequence_data(test_seq)

        loader_kwargs = {"batch_size": cfg.batch_size, "num_workers": cfg.num_workers, "collate_fn": collate_fn}
        tr_loader = DataLoader(tr_ds, shuffle=True, **loader_kwargs)
        val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
        test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

        model = DualPathModel(
            temporal_in_channels=len(temporal_cols),
            hidden_channels=cfg.hidden_channels,
            num_cnn_layers=cfg.num_cnn_layers,
            kernel_size=cfg.kernel_size,
            hidden_size=cfg.hidden_size,
            num_lstm_layers=cfg.num_lstm_layers,
            dropout=cfg.dropout,
            static_in_dim=len(static_cols),
            num_mouse_ids=num_mouse_ids,
            mouse_embed_dim=cfg.mouse_embed_dim,
            num_mouse_days=num_mouse_days,
            mouse_day_embed_dim=cfg.mouse_day_embed_dim,
            static_hidden_dim=cfg.static_hidden_dim,
            static_dropout=cfg.static_dropout,
            fusion_mode=cfg.fusion_mode,
        ).to(device)

        optimizer = AdamWScheduleFree(
            model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            warmup_steps=cfg.warmup_steps,
        )

        best_val_mse = float("inf")
        best_state_dict = None
        best_epoch = -1
        no_improve = 0

        for epoch in range(cfg.epochs):
            train_loss = train_one_epoch(
                model,
                tr_loader,
                optimizer,
                device,
                cutmix_enabled=cfg.cutmix_enabled,
                cutmix_prob=cfg.cutmix_prob,
                cutmix_alpha=cfg.cutmix_alpha,
                cutmix_day_window=cfg.cutmix_day_window,
                jittering_enabled=cfg.jittering_enabled,
                jittering_sigma=cfg.jittering_sigma,
                jittering_prob=cfg.jittering_prob,
                cutout_enabled=cfg.cutout_enabled,
                cutout_prob=cfg.cutout_prob,
                cutout_max_ratio=cfg.cutout_max_ratio,
            )

            optimizer.eval()
            val_mse, _, _ = evaluate(model, val_loader, device)
            optimizer.train()

            improved = val_mse < best_val_mse
            if improved:
                best_val_mse = val_mse
                best_epoch = epoch + 1
                no_improve = 0
                optimizer.eval()
                best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                optimizer.train()
            else:
                no_improve += 1

            marker = " << best" if improved else f" (no improve x{no_improve})"
            print(f"  Epoch {epoch + 1:3d}/{cfg.epochs} | Train: {train_loss:.6f} | Val: {val_mse:.6f}{marker}")

        print(f"  Best Val MSE: {best_val_mse:.6f} @ epoch {best_epoch}")

        model.load_state_dict(best_state_dict)
        model.eval()

        _, val_preds_list, val_preds_lens = evaluate(model, val_loader, device)
        val_pred_df = extract_predictions(val_preds_list, val_preds_lens, val_seq.frame_ids)

        val_result_df = val_df.join(val_pred_df, on="id", how="left")
        val_result_df.write_parquet(fold_dir / "val_preds.parquet")

        fold_mse = float(((val_result_df[TARGET_COL] - val_result_df["prediction"]).to_numpy() ** 2).mean())
        metrics = {"mse": fold_mse}
        with open(fold_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"  Fold {fold} MSE: {fold_mse:.6f}")

        torch.save(best_state_dict, fold_dir / "model.pt")

        _, test_preds_list, test_preds_lens = evaluate(model, test_loader, device)
        test_pred_df = extract_predictions(test_preds_list, test_preds_lens, test_seq.frame_ids)
        test_pred_df.write_parquet(fold_dir / "test_preds.parquet")

        elapsed = time.time() - fold_start
        print(f"  Fold {fold} completed in {elapsed:.1f}s")

    # 全 fold の結果を収集（train_folds 以外の既存結果も含む）
    print("\nAggregation")
    all_oof_dfs: list[pl.DataFrame] = []
    all_test_preds: list[pl.DataFrame] = []
    for fold_i in range(cfg.n_folds):
        fold_dir_i = cfg.output_dir / f"fold_{fold_i}"
        val_path = fold_dir_i / "val_preds.parquet"
        test_path = fold_dir_i / "test_preds.parquet"
        if val_path.exists():
            all_oof_dfs.append(pl.read_parquet(val_path))
        if test_path.exists():
            all_test_preds.append(pl.read_parquet(test_path))

    oof_folds = len(all_oof_dfs)
    test_folds = len(all_test_preds)
    print(f"Available folds: OOF={oof_folds}/{cfg.n_folds}, Test={test_folds}/{cfg.n_folds}")

    oof_preds_df = pl.concat(all_oof_dfs)
    assert len(oof_preds_df) == len(train_df), (
        f"OOF length mismatch: {len(oof_preds_df)} != {len(train_df)} (available {oof_folds}/{cfg.n_folds} folds)"
    )
    oof_preds_df.write_parquet(cfg.output_dir / "oof_preds.parquet")

    # OOF metrics（結合OOFからMSE算出、fold平均ではない）
    oof_mse = float(((oof_preds_df[TARGET_COL] - oof_preds_df["prediction"]).to_numpy() ** 2).mean())
    oof_metrics = {"mse": oof_mse, "n_folds": oof_folds}
    with open(cfg.output_dir / "oof_metrics.json", "w") as f:
        json.dump(oof_metrics, f, indent=2)
    print(f"OOF MSE: {oof_mse:.6f}")

    # テスト予測（fold間平均）
    pred_cols = [df["prediction"].alias(f"pred_{i}") for i, df in enumerate(all_test_preds)]
    test_preds_df = (
        all_test_preds[0]
        .select("id")
        .with_columns(pred_cols)
        .with_columns(pl.mean_horizontal(*[f"pred_{i}" for i in range(len(all_test_preds))]).alias(TARGET_COL))
        .select("id", TARGET_COL)
    )
    test_preds_df.write_parquet(cfg.output_dir / "test_preds.parquet")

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
