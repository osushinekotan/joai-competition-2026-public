# 解法まとめ

マウスの脳活動データからフレーム単位でレバー位置を予測する時系列回帰タスク。評価指標は MSE。

**結果: CV 0.70 / Public LB 0.6844 / Private LB 0.7202（最終7位）**

## データ

### タスク

マウスがレバーを引いて報酬（水）を得る行動実験において、広域カルシウムイメージング（wide-field Ca2+ imaging）で記録された脳活動から、各時刻のレバー位置を予測する。

### 脳活動データ

Allen Mouse Brain Common Coordinate Framework に基づき、大脳皮質を22の解剖学的領域に分割し、各領域の平均活動を時系列として記録している。左右それぞれ記録されるため、脳活動カラムは計44列。領域には運動野（MOp, MOs）、体性感覚野（SSp 系）、視覚野（VIS 系）、聴覚野（AUD 系）、脾膨大後部皮質（RSP 系）などが含まれる。

### データ構造

- 各サンプル（`sample_id`）は20〜40フレームの短い時系列で、フレーム間隔は約0.033秒（30fps）
- 複数のマウスが参加し、マウスごとに14日間の実験を実施
- 同一マウス・同一日の中に train と test のサンプルが混在しており、時間順にランダムに振り分けられている
- サンプル間の時間間隔はまちまちで、一部はほぼ連続（0.033秒）だが大半は数十秒の間隔がある
- カラム: `id`, `sample_id`, `mouse_id`, `day_n`（実験日）, `time`（タイムスタンプ）, 44脳領域の活動値, `lever`（目的変数、train のみ）

## 特徴量

Temporal（フレームごとに変化する）特徴量と Static（セッション内で固定）特徴量の2系統を用意した。

### Temporal 特徴量 → Temporal Path へ入力

- **生の脳活動値**: 44脳領域のカルシウムイメージング値をそのまま使用
- **タイムスタンプ**: フレームの時刻情報
- **セッション内偏差**: 各 sample_id 内の平均からの乖離
- **マウス×日偏差**: 同一マウス・同一日の平均（train + test を結合して計算）からの乖離
- **シフト値**: 過去・未来のフレームの生値（offset: -1, 1, -2, 2, 3, -3）
- **1次差分（速度）**: `value[t] - value[t-n]`（offset: -1, 1, -2, 2, 3, -3）
- **2次差分（加速度）**: `value[t] - 2*value[t-n] + value[t-2n]`（offset: -1, 1, -2, 2）。信号の変化率の変化率を捉えることで、脳活動のダイナミクスをより豊かに表現する
- **ローリング平均**: セッション内の移動平均（window: -1, 1, -2, 2, -3, 3, -5, 5, -10, 10）

### Static 特徴量 → Static Path へ入力

- **実験日**: 何日目の実験か
- **セッション順**: 当日内でのセッションの順番
- **通算セッション数**: マウスごとの累積セッション番号
- **マウス ID 埋め込み**: マウス個体差を64次元ベクトルで表現
- **マウス×日 ID 埋め込み**: マウスと実験日の組み合わせを128次元ベクトルで表現し、学習段階の違いを捉える

### スケーリング

Temporal・Static それぞれ RobustScaler を適用（fold ごとに train で fit し、val / test に transform）。スケーリング後の値をモデルに入力する。

## モデル

Dual-Path CNN + BiLSTM アーキテクチャを採用した。時系列パスと静的パスを別々に処理し、Fusion 層で統合してフレーム単位の予測値を出力する。

### Temporal Path

1D CNN（kernel_size=3, hidden_channels=64）+ ReLU + Dropout(0.5) で局所パターンを抽出した後、BiLSTM（hidden_size=1024, 1層）で時系列の文脈を捉える。

### Static Path

マウス ID の埋め込み（64次元）とマウス×日 ID の埋め込み（128次元）を Static 特徴量と結合し、2層 MLP（hidden_dim=512）で処理する。出力を時間方向に展開して Temporal Path と同じ形状にする。

### Fusion

両パスの出力を concat し、Fusion BiLSTM（hidden_size=1024）で統合した後、Linear 層でフレームごとのスカラー予測値を出力する。

### モデル定義

```python
class DualPathModel(nn.Module):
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
            cnn_layers.extend([
                nn.Conv1d(c_in, hidden_channels, kernel_size=kernel_size, padding=kernel_size // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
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
                bidirectional=True,
                batch_first=True,
            )
            self.head = nn.Linear(hidden_size * 2, 1)

    def forward(
        self,
        temporal_x: torch.Tensor,  # (B, T, temporal_in_channels)
        static_x: torch.Tensor,    # (B, static_in_dim)
        mouse_ids: torch.Tensor,   # (B,)
        mouse_day_ids: torch.Tensor,  # (B,)
    ) -> torch.Tensor:
        # --- Temporal path ---
        h = temporal_x.transpose(1, 2)  # (B, C, T)
        h = self.cnn(h)
        h = h.transpose(1, 2)           # (B, T, hidden_channels)
        h, _ = self.lstm(h)              # (B, T, hidden_size*2)

        # --- Static path ---
        m_emb = self.mouse_embed(mouse_ids)
        md_emb = self.mouse_day_embed(mouse_day_ids)
        s = torch.cat([static_x, m_emb, md_emb], dim=1)
        s = self.static_mlp(s)
        s = s.unsqueeze(1).expand(-1, temporal_x.shape[1], -1)  # (B, T, static_hidden_dim)

        # --- Fusion ---
        fused = torch.cat([h, s], dim=2)  # (B, T, hidden_size*2 + static_hidden_dim)
        fused, _ = self.fusion_lstm(fused)
        return self.head(fused).squeeze(-1)  # (B, T)
```

### 学習設定

- 損失関数: Masked MSE（パディング部分を除外）
- オプティマイザ: AdamWScheduleFree（lr=0.0025, weight_decay=0.01）
- CV: GroupKFold（group_col="sample_id"）
- 各 fold で best epoch のモデルを保存し、テスト予測は全 fold の平均

## データ拡張

### CutMix

同一マウスかつ日付が近い（±N日以内）サンプル間で、時系列の一部区間を入れ替える。単純なランダムペアではなく生物学的に意味のある制約を設けることで、個体の行動特性を維持しながらデータを拡張する。カット長は Beta 分布で決定する。

### Jittering

時系列特徴量にガウスノイズ（sigma=0.05〜0.1）を付加する。

## 後処理

学習データの lever 値の範囲でクリッピングを行い、ベースモデルの外挿を防ぐ。

## アンサンブル

同一アーキテクチャでハイパーパラメータを変えた5つのベースモデルを学習し、Ridge Regression によるスタッキングで統合した。

### ベースモデルの多様性

CutMix の確率・日数窓、Jittering の強度、CNN の kernel_size、シフト特徴量の有無、エポック数・バッチサイズなどを変えた5バージョンを用意した。アーキテクチャは共通のまま、学習条件の違いで予測の多様性を確保する。

### スタッキング

5つのベースモデルの OOF 予測値を特徴量として Ridge Regression（alpha=100.0）で結合する。テスト予測は全 10 fold の Ridge 予測の平均をとり、最後にクリッピングを適用する。

## その他

コードはほぼ全て Claude Code で記述した。特徴量設計、モデルアーキテクチャの選定、データ拡張の方針といったアイデア出しについても Claude Code が大きく関与している
※ この repository からは claude code 設定用のファイルやプロンプトは削除している。

# 再現手順

https://github.com/osushinekotan/joai-competition-2026-public

## 1. ベースモデルの学習（`A013_acceleration`）

5つのハイパーパラメータ構成でベースモデルを順に学習する。

```bash
uv run python src/experiments/A013_acceleration/run.py

uv run python src/experiments/A013_acceleration/run.py --config configs.v02

uv run python src/experiments/A013_acceleration/run.py --config configs.v03

uv run python src/experiments/A013_acceleration/run.py --config configs.v04

uv run python src/experiments/A013_acceleration/run.py --config configs.v05
```

## 2. スタッキング（`A014_stacking`）

5つのベースモデルの OOF 予測を Ridge Regression で統合し、最終的な submission.csv を生成する。

```bash
uv run python src/experiments/A014_stacking/run.py
```
