"""train.csv 可視化 Gradio アプリ

マウス脳活動 × レバー位置の時系列データを対話的に可視化する。
"""

import gradio as gr
import japanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt
import polars as pl

from src.settings import settings

# ---------------------------------------------------------------------------
# データロード & メタデータ構築
# ---------------------------------------------------------------------------

DATA_PATH = settings.competition_data_dir / "train.csv"
DF = pl.read_csv(DATA_PATH)

# カラム分類
META_COLS = ["id", "sample_id", "mouse_id", "day_n", "time"]
TARGET_COL = "lever"
BRAIN_COLS = [c for c in DF.columns if c not in META_COLS and c != TARGET_COL]
LEFT_COLS = [c for c in BRAIN_COLS if c.endswith("_l")]
RIGHT_COLS = [c for c in BRAIN_COLS if c.endswith("_r")]
# 運動野: MOp (Primary motor), MOs (Secondary motor)
MOTOR_COLS = [c for c in BRAIN_COLS if c.startswith("MOp") or c.startswith("MOs")]

# sample_id 一覧
ALL_SAMPLE_IDS = sorted(DF["sample_id"].unique().to_list())


# ---------------------------------------------------------------------------
# プリセットボタン コールバック
# ---------------------------------------------------------------------------


def preset_left():
    return LEFT_COLS


def preset_right():
    return RIGHT_COLS


def preset_motor():
    return MOTOR_COLS


def preset_all():
    return BRAIN_COLS


def preset_clear():
    return []


# ---------------------------------------------------------------------------
# プロット生成
# ---------------------------------------------------------------------------

MAX_SAMPLES = 10


def generate_plots(
    sample_ids: list[str],
    brain_cols: list[str],
    show_lever: bool,
    lever_separate: bool,
    normalize_time: bool,
):
    """選択されたサンプルに対して2種類のプロットを生成する。"""
    if not sample_ids:
        fig_empty, ax_empty = plt.subplots(1, 1, figsize=(8, 2))
        ax_empty.text(0.5, 0.5, "サンプルを選択してください", ha="center", va="center", fontsize=14)
        ax_empty.set_axis_off()
        return fig_empty, fig_empty

    sample_ids = sample_ids[:MAX_SAMPLES]
    plot_cols = list(brain_cols or [])
    if show_lever and not lever_separate:
        plot_cols = [TARGET_COL] + plot_cols

    # データ抽出
    samples_data: dict[str, pl.DataFrame] = {}
    for sid in sample_ids:
        sub = DF.filter(pl.col("sample_id") == sid).sort("time")
        samples_data[sid] = sub

    # === Figure 1: サンプル別プロット（カード風グリッド） ===
    n_samples = len(sample_ids)
    # lever 別パネルの場合、1サンプルあたり2パネル
    panels_per_sample = 2 if (show_lever and lever_separate) else 1
    n_panels = n_samples * panels_per_sample
    ncols_grid = min(2, n_samples)
    nrows_grid = (n_panels + ncols_grid - 1) // ncols_grid

    fig1, axes1 = plt.subplots(nrows_grid, ncols_grid, figsize=(7 * ncols_grid, 3.5 * nrows_grid), squeeze=False)

    panel_idx = 0
    for sid in sample_ids:
        sub = samples_data[sid]
        t = sub["time"].to_numpy()
        if normalize_time:
            t = t - t[0]

        r, c = divmod(panel_idx, ncols_grid)
        ax = axes1[r, c]
        for col in plot_cols:
            if col in sub.columns:
                ax.plot(t, sub[col].to_numpy(), label=col, linewidth=0.8)
        mouse = sub["mouse_id"][0]
        day = sub["day_n"][0]
        ax.set_title(f"{sid}  (mouse={mouse}, day={day})", fontsize=9)
        ax.set_xlabel("time")
        ax.legend(fontsize=5, ncol=6, loc="upper right")
        ax.grid(True, alpha=0.3)
        panel_idx += 1

        if show_lever and lever_separate:
            r, c = divmod(panel_idx, ncols_grid)
            ax_lever = axes1[r, c]
            ax_lever.plot(t, sub[TARGET_COL].to_numpy(), color="red", linewidth=1.2, label="lever")
            ax_lever.set_title(f"lever — {sid}", fontsize=9)
            ax_lever.set_xlabel("time")
            ax_lever.legend(fontsize=7)
            ax_lever.grid(True, alpha=0.3)
            panel_idx += 1

    # 余ったサブプロットを非表示
    for i in range(panel_idx, nrows_grid * ncols_grid):
        r, c = divmod(i, ncols_grid)
        axes1[r, c].set_visible(False)

    fig1.tight_layout()

    # === Figure 2: 重ね描きプロット ===
    cols_for_overlay = list(brain_cols or [])
    if show_lever:
        cols_for_overlay = [TARGET_COL] + cols_for_overlay
    if not cols_for_overlay:
        cols_for_overlay = [TARGET_COL]

    n_cols_plot = len(cols_for_overlay)
    ncols_grid2 = min(2, n_cols_plot)
    nrows_grid2 = (n_cols_plot + ncols_grid2 - 1) // ncols_grid2
    fig2, axes2 = plt.subplots(nrows_grid2, ncols_grid2, figsize=(7 * ncols_grid2, 3.5 * nrows_grid2), squeeze=False)

    # 色をサンプルごとに固定
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(sample_ids))]

    for i, col in enumerate(cols_for_overlay):
        r, c = divmod(i, ncols_grid2)
        ax = axes2[r, c]
        for j, sid in enumerate(sample_ids):
            sub = samples_data[sid]
            t = sub["time"].to_numpy()
            if normalize_time:
                t = t - t[0]
            if col in sub.columns:
                ax.plot(t, sub[col].to_numpy(), linewidth=0.8, label=sid, alpha=0.7, color=colors[j])
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("time")
        ax.legend(fontsize=5, loc="upper right")
        ax.grid(True, alpha=0.3)

    for i in range(n_cols_plot, nrows_grid2 * ncols_grid2):
        r, c = divmod(i, ncols_grid2)
        axes2[r, c].set_visible(False)

    fig2.tight_layout()

    return fig1, fig2


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------


def build_app() -> gr.Blocks:
    with gr.Blocks(title="train.csv Visualizer", theme=gr.themes.Soft()) as app:
        gr.Markdown("# train.csv 可視化ツール\nマウス脳活動 × レバー位置の時系列を対話的に可視化します。")

        with gr.Row():
            # === サイドバー ===
            with gr.Column(scale=1, min_width=320):
                gr.Markdown("### フィルタ設定")
                dd_samples = gr.Dropdown(
                    choices=ALL_SAMPLE_IDS,
                    label="サンプルID（複数選択可、最大10件）",
                    multiselect=True,
                    max_choices=MAX_SAMPLES,
                    interactive=True,
                )

                gr.Markdown("### 表示カラム選択")
                cb_lever = gr.Checkbox(value=True, label="lever（目的変数）を表示")
                cbg_brain = gr.CheckboxGroup(choices=BRAIN_COLS, value=[], label="脳活動カラム")

                gr.Markdown("**プリセット**")
                with gr.Row():
                    btn_left = gr.Button("左半球", size="sm")
                    btn_right = gr.Button("右半球", size="sm")
                    btn_motor = gr.Button("運動野", size="sm")
                with gr.Row():
                    btn_all = gr.Button("全選択", size="sm")
                    btn_clear = gr.Button("全解除", size="sm")

                gr.Markdown("### 表示オプション")
                cb_lever_sep = gr.Checkbox(value=True, label="leverを別パネルに表示")
                cb_norm_time = gr.Checkbox(value=True, label="時間軸を0始まりに正規化")

                btn_draw = gr.Button("描画", variant="primary", size="lg")

            # === メインエリア ===
            with gr.Column(scale=3):
                plot1 = gr.Plot(label="サンプル別プロット")
                plot2 = gr.Plot(label="重ね描きプロット")

        # --- イベントバインド ---

        # プリセットボタン
        btn_left.click(fn=preset_left, outputs=[cbg_brain])
        btn_right.click(fn=preset_right, outputs=[cbg_brain])
        btn_motor.click(fn=preset_motor, outputs=[cbg_brain])
        btn_all.click(fn=preset_all, outputs=[cbg_brain])
        btn_clear.click(fn=preset_clear, outputs=[cbg_brain])

        # 描画
        btn_draw.click(
            fn=generate_plots,
            inputs=[dd_samples, cbg_brain, cb_lever, cb_lever_sep, cb_norm_time],
            outputs=[plot1, plot2],
        )

    return app


if __name__ == "__main__":
    demo = build_app()
    demo.launch(server_name="0.0.0.0", server_port=7860)
