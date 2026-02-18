---
name: A013_acceleration
description: Second-order difference (acceleration) features for brain activity signals
model: dual_path_cnn_bilstm
base_experiment: A011_jittering
---

## Overview

A011_jittering をベースに、脳活動カラムの2次差分（加速度的な特徴量）を追加。
1次差分（diff_offsets）が速度に相当するのに対し、2次差分は加速度に相当する。

## Acceleration Feature Design

- **計算**: `accel[t] = value[t] - 2 * value[t-n] + value[t-2n]`（離散2次微分）
- **offset 規約**: `diff_offsets` と同じ。負 = 過去方向、正 = 未来方向
- **config**: `accel_offsets` で設定（None で無効化）

## Usage

```bash
uv run python src/experiments/A013_acceleration/run.py --debug
uv run python src/experiments/A013_acceleration/run.py
uv run python src/experiments/A013_acceleration/run.py --config configs.v02
```
