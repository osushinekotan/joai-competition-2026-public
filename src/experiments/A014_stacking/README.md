---
name: A014_stacking
description: Ridge stacking of multiple base model predictions
model: ridge
base_experiment: A013_acceleration
---

## Overview

複数の base model の OOF/test 予測を特徴量として Ridge 回帰で stacking を行う。

- base model の OOF 予測（`oof_preds.parquet`）を結合し、Ridge の特徴量とする
- base model の test 予測（`test_preds.parquet`）に対して学習済み Ridge を適用
- GroupKFold (sample_id) で stacking model 自体の CV も実施

## Usage

```bash
uv run python src/experiments/A014_stacking/run.py --debug
uv run python src/experiments/A014_stacking/run.py
uv run python src/experiments/A014_stacking/run.py --config configs.v01_default
```
