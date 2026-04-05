"""
Streamlit dashboard: manual frame scrubbing + kinematic charts.

Controls:
  - Slider: scrub to any frame
  - Jump buttons: instantly go to top-of-backswing or impact
  - Charts update on every slider/button interaction (no auto-play)

Run with:
    streamlit run src/golf_analyzer/streamlit_app.py
"""
from __future__ import annotations

import io
import tempfile
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── cached loaders ────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _compute_report(csv_bytes: bytes):
    """Run kinematic analysis; keyed on CSV content so it runs once per upload."""
    from golf_analyzer.kinematics import analyze, load_landmarks_csv

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp.write(csv_bytes)
        tmp_path = Path(tmp.name)

    _, timestamps_ms, _ = load_landmarks_csv(tmp_path)
    duration_s = (timestamps_ms[-1] - timestamps_ms[0]) / 1000.0
    fps = len(timestamps_ms) / duration_s if duration_s > 0 else 30.0

    return analyze(tmp_path, fps=fps, address_frame=0)


@st.cache_resource(show_spinner=False)
def _save_video(video_bytes: bytes) -> str:
    """Save uploaded video bytes to a temp file once; return path."""
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.write(video_bytes)
    tmp.flush()
    tmp.close()
    return tmp.name


@st.cache_data(show_spinner=False)
def _render_base_chart(
    t_s_bytes: bytes,         # serialised as bytes so @cache_data can hash it
    y_bytes: bytes,
    title: str,
    ylabel: str,
    color: str,
    y2_bytes: bytes | None,
    y2_label: str,
    y2_color: str,
    hline: float | None,
    named_vlines_repr: str,   # repr() of list[tuple] — hashable
) -> bytes:
    """
    Render the static part of a chart (no cursor) and return PNG bytes.
    Called once per unique data combination; cached for all subsequent slider moves.
    """
    import ast

    t_s   = np.frombuffer(t_s_bytes,  dtype=np.float64)
    y     = np.frombuffer(y_bytes,    dtype=np.float64)
    y2    = np.frombuffer(y2_bytes,   dtype=np.float64) if y2_bytes else None
    vlines: list[tuple[float, str, str]] = ast.literal_eval(named_vlines_repr)

    fig, ax = plt.subplots(figsize=(8, 1.5))
    ax.plot(t_s, y, color=color, linewidth=1.3)
    if y2 is not None:
        ax.plot(t_s, y2, color=y2_color, linewidth=1.3, label=y2_label, alpha=0.85)
        ax.legend(fontsize=6, loc="upper right")
    if hline is not None:
        ax.axhline(hline, color="grey", linewidth=0.7, linestyle="--")
    for vx, vc, vl in vlines:
        ax.axvline(vx, color=vc, linewidth=1.0, linestyle=":", alpha=0.8, label=vl)
    ax.set_title(title, fontsize=9, pad=3)
    ax.set_xlabel("Time (s)", fontsize=7)
    ax.set_ylabel(ylabel, fontsize=7)
    ax.tick_params(labelsize=6)
    ax.grid(True, alpha=0.25)
    fig.tight_layout(pad=0.4)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return buf.getvalue()


# ── helpers ───────────────────────────────────────────────────────────────────

def _read_frame(video_path: str, frame_idx: int) -> np.ndarray | None:
    """Seek to frame_idx and return an RGB numpy array, or None."""
    cap = cv2.VideoCapture(video_path)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def _add_cursor(base_png: bytes, t_s: np.ndarray, cursor_t: float) -> io.BytesIO:
    """
    Draw a red cursor line on top of a pre-rendered chart PNG.
    Uses Pillow (already a matplotlib transitive dep) — much faster than
    re-running matplotlib for every slider move.
    """
    from PIL import Image, ImageDraw

    img  = Image.open(io.BytesIO(base_png)).convert("RGB")
    w, h = img.size

    # Estimate the axes bounding box inside the figure.
    # matplotlib tight_layout with pad=0.4 at figsize=(8, 2.4) and dpi=110
    # leaves roughly 10 % margin on the left and 3 % on the right (empirical).
    ax_left  = int(w * 0.115)
    ax_right = int(w * 0.978)
    ax_w     = ax_right - ax_left

    t_min, t_max = float(t_s[0]), float(t_s[-1])
    if t_max == t_min:
        return io.BytesIO(base_png)

    frac = (cursor_t - t_min) / (t_max - t_min)
    x    = ax_left + int(frac * ax_w)
    x    = max(ax_left, min(ax_right, x))

    draw = ImageDraw.Draw(img)
    draw.line([(x, 0), (x, h)], fill=(220, 30, 30), width=2)

    out = io.BytesIO()
    img.save(out, format="PNG")
    out.seek(0)
    return out


def _fmt(arr: np.ndarray, idx: int, fmt: str, suffix: str = "") -> str:
    if idx < 0 or idx >= len(arr):
        return "—"
    v = float(arr[idx])
    return "—" if np.isnan(v) else f"{v:{fmt}}{suffix}"


def _jump_to_frame(target: int) -> None:
    """on_click callback: set frame_idx to target before the next render."""
    st.session_state.frame_idx = target


# ── swing report ──────────────────────────────────────────────────────────────

def _swing_report(report) -> None:
    """Render a benchmarked swing assessment below the charts."""
    st.markdown("---")
    st.subheader("Swing Assessment Report")

    tempo = report.tempo
    items: list[tuple[str, str, str, str, str]] = []  # (level, label, value, benchmark, advice)

    # ── 1. Spine tilt at address ──────────────────────────────────────────
    addr_end = min(5, len(report.spine_tilt_deg))
    addr = report.spine_tilt_deg[:addr_end]
    if not np.all(np.isnan(addr)):
        tilt = float(np.nanmean(addr))
        frames_str = "frame 0" if addr_end == 1 else f"frames 0–{addr_end - 1}"
        if -55.0 <= tilt <= -45.0:
            level, advice = "good", ""
        elif -60.0 <= tilt <= -35.0:
            level = "warn"
            advice = "Adjust your address posture — aim for 45–55° of forward spine tilt at setup."
        else:
            level = "bad"
            advice = "Spine angle at address is well outside the normal range; check your setup position."
        items.append((level, "Spine Tilt at Address",
                      f"{tilt:.1f}° ({frames_str})",
                      "normal −45° to −55°", advice))

    # ── 2. Spine tilt variation through backswing ─────────────────────────
    if tempo is not None:
        f0, f1 = tempo.takeaway_frame, tempo.top_of_backswing_frame
        bs_tilt = report.spine_tilt_deg[f0:f1 + 1]
        if not np.all(np.isnan(bs_tilt)):
            variation = float(np.nanmax(bs_tilt) - np.nanmin(bs_tilt))
            if variation < 5.0:
                level, advice = "good", ""
            elif variation < 10.0:
                level = "warn"
                advice = "Focus on maintaining spine angle through the backswing — minor sway detected."
            else:
                level = "bad"
                advice = "Significant spine angle change — work on keeping your posture stable during the backswing."
            items.append((level, "Spine Tilt Variation (Backswing)",
                          f"{variation:.1f}° (frames {f0}–{f1})",
                          "<5° excellent · 5–10° good · >10° needs work", advice))

    # ── 3. Head displacement ──────────────────────────────────────────────
    if tempo is not None:
        h0, h1 = tempo.takeaway_frame, tempo.impact_frame
        swing_head = report.head_displacement[h0:h1 + 1]
    else:
        h0, h1 = 0, len(report.head_displacement) - 1
        swing_head = report.head_displacement
    if not np.all(np.isnan(swing_head)):
        max_head = float(np.nanmax(swing_head))
        if max_head < 0.05:
            level, advice = "good", ""
        elif max_head < 0.10:
            level = "warn"
            advice = "Moderate head movement — keep your head steady and eyes on the ball through impact."
        else:
            level = "bad"
            advice = "Excessive head movement — try keeping your eyes fixed on the ball through impact."
        items.append((level, "Head Movement (max)",
                      f"{max_head:.3f} norm. (frames {h0}–{h1})",
                      "<0.05 excellent · 0.05–0.10 good · >0.10 excessive", advice))

    # ── 4. Swing tempo ────────────────────────────────────────────────────
    if tempo is not None and tempo.backswing_frames > 0:
        ratio = tempo.tempo_ratio
        bs_str = f"BS frames {tempo.takeaway_frame}–{tempo.top_of_backswing_frame}"
        ds_str = f"DS frames {tempo.top_of_backswing_frame}–{tempo.impact_frame}"
        if 2.5 <= ratio <= 4.0:
            level, advice = "good", ""
        elif 2.0 <= ratio < 2.5:
            level = "warn"
            advice = "Backswing is short relative to downswing — try to slow the transition at the top."
        elif ratio > 4.0:
            level = "warn"
            advice = "Very long backswing relative to downswing — be more decisive at the top."
        else:
            level = "bad"
            advice = "Downswing is very fast — focus on a smooth, controlled transition from the top."
        items.append((level, "Swing Tempo (BS : DS)",
                      f"{ratio:.2f} : 1 ({bs_str} / {ds_str})",
                      "pro range 2.5–3.0 : 1 · <2.0 too quick · >4.0 too slow", advice))

    # ── 5. Kinematic sequence ─────────────────────────────────────────────
    if tempo is not None:
        ds_f0, ds_f1 = tempo.top_of_backswing_frame, tempo.impact_frame
        ds = slice(ds_f0, ds_f1 + 1)
        hip_abs = np.abs(report.hip_mid_vx[ds])
        sho_abs = np.abs(report.shoulder_mid_vx[ds])
        if not np.all(np.isnan(hip_abs)) and not np.all(np.isnan(sho_abs)):
            hip_peak = int(np.nanargmax(hip_abs))
            sho_peak = int(np.nanargmax(sho_abs))
            if hip_peak < sho_peak:
                level = "good"
                val   = f"Hip peaks before shoulder (frames {ds_f0}–{ds_f1})"
                advice = ""
            else:
                level = "bad"
                val   = f"Shoulder peaks before hip (frames {ds_f0}–{ds_f1})"
                advice = "Initiate the downswing with hip rotation before unwinding your shoulders."
            items.append((level, "Kinematic Sequence", val,
                          "hip velocity should peak before shoulder", advice))

    # ── render in a 2-column card grid ────────────────────────────────────
    if not items:
        st.info("Not enough data to generate a swing report.")
        return

    cols = st.columns(2)
    for i, (level, label, value, benchmark, advice) in enumerate(items):
        emoji = "✅" if level == "good" else ("⚠️" if level == "warn" else "❌")
        body  = f"**{emoji} {label}:** {value}\n\n*{benchmark}*"
        if advice:
            body += f"\n\n💡 *{advice}*"
        with cols[i % 2]:
            if level == "good":
                st.success(body)
            elif level == "warn":
                st.warning(body)
            else:
                st.error(body)


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(layout="wide", page_title="Golf Swing Analyzer")
    st.title("Golf Swing Kinematic Analyzer")

    st.session_state.setdefault("frame_idx", 0)

    # ── sidebar ───────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Uploads")
        video_file = st.file_uploader("Annotated MP4", type=["mp4"])
        csv_file   = st.file_uploader("Landmark CSV",  type=["csv"])

    if csv_file is None:
        st.info("Upload a landmark CSV to begin. Upload the annotated MP4 for frame preview.")
        return

    # ── load & analyse (cached) ───────────────────────────────────────────
    csv_bytes = csv_file.read()
    with st.spinner("Computing kinematics…"):
        report = _compute_report(csv_bytes)

    n   = len(report.timestamps_ms)
    t_s = (report.timestamps_ms - report.timestamps_ms[0]) / 1000.0

    video_path: str | None = None
    if video_file is not None:
        video_path = _save_video(video_file.read())

    if st.session_state.frame_idx >= n:
        st.session_state.frame_idx = 0

    # ── pre-render base charts once (cached) ──────────────────────────────
    tempo_vlines: list[tuple[float, str, str]] = []
    if report.tempo is not None:
        tempo_vlines = [
            (float(t_s[report.tempo.top_of_backswing_frame]), "purple", "Top"),
            (float(t_s[report.tempo.impact_frame]),            "green",  "Impact"),
        ]

    def _base(
        y: np.ndarray, title: str, ylabel: str, color: str,
        y2: np.ndarray | None = None, y2_label: str = "", y2_color: str = "tomato",
        hline: float | None = None, vlines: list | None = None,
    ) -> bytes:
        return _render_base_chart(
            t_s.tobytes(), y.astype(np.float64).tobytes(),
            title, ylabel, color,
            y2.astype(np.float64).tobytes() if y2 is not None else None,
            y2_label, y2_color, hline,
            repr(vlines or []),
        )

    base_charts: list[tuple[bytes, np.ndarray]] = [
        (_base(report.spine_tilt_deg,   "Spine Tilt",             "°",           "steelblue",  hline=0.0), t_s),
        (_base(report.head_displacement,"Head Stability",          "disp (norm.)","darkorange"), t_s),
        (_base(report.left_wrist_speed, "Wrist Speed",             "norm./s",     "royalblue",
               y2=report.right_wrist_speed, y2_label="Right", vlines=tempo_vlines), t_s),
        (_base(report.hip_mid_vx,       "Hip-Shoulder Separation", "vx (norm./s)","seagreen",
               y2=report.shoulder_mid_vx, y2_label="Shoulder", y2_color="mediumpurple",
               hline=0.0), t_s),
    ]

    # ── layout ────────────────────────────────────────────────────────────
    frame_idx = st.session_state.frame_idx
    current_t = float(t_s[frame_idx])

    # ── optional full-width enlarged video (shown above the two columns) ──
    enlarge = st.checkbox("Enlarge video", value=False)
    if enlarge and video_path is not None:
        frame_rgb_big = _read_frame(video_path, frame_idx)
        if frame_rgb_big is not None:
            st.image(frame_rgb_big, use_container_width=True)

    left_col, right_col = st.columns([3, 4], gap="medium")

    # ──────────────── LEFT: video + jump buttons + slider ─────────────────
    with left_col:
        if video_path is not None:
            frame_rgb = _read_frame(video_path, frame_idx)
            if frame_rgb is not None:
                st.image(frame_rgb, width=450)
            else:
                st.warning(f"Could not read frame {frame_idx}.")
        else:
            st.info("Upload an annotated MP4 to see frames here.")

        # Jump buttons in a single row
        if report.tempo is not None:
            jb1, jb2, jb3 = st.columns(3)
            jb1.button(
                "→ T/A",
                help=f"Takeaway — frame {report.tempo.takeaway_frame}",
                on_click=_jump_to_frame,
                args=(report.tempo.takeaway_frame,),
                use_container_width=True,
            )
            jb2.button(
                "▲ Top",
                help=f"Top of backswing — frame {report.tempo.top_of_backswing_frame}",
                on_click=_jump_to_frame,
                args=(report.tempo.top_of_backswing_frame,),
                use_container_width=True,
            )
            jb3.button(
                "⚡ Imp",
                help=f"Impact — frame {report.tempo.impact_frame}",
                on_click=_jump_to_frame,
                args=(report.tempo.impact_frame,),
                use_container_width=True,
            )

        # Slider under buttons
        dragged = st.slider(
            "Frame",
            min_value=0,
            max_value=n - 1,
            value=frame_idx,
            step=1,
            label_visibility="collapsed",
        )
        if dragged != frame_idx:
            st.session_state.frame_idx = dragged
            st.rerun()

        st.caption(f"Frame **{frame_idx}** / {n - 1}  ·  {current_t:.3f} s")

    # ──────────────── RIGHT: metrics + tempo + charts ─────────────────────
    with right_col:
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Spine Tilt",  _fmt(report.spine_tilt_deg,   frame_idx, ".1f", "°"))
        mc2.metric("Head Disp.", _fmt(report.head_displacement, frame_idx, ".3f"))
        mc3.metric("L. Wrist",  _fmt(report.left_wrist_speed,  frame_idx, ".3f"))
        mc4.metric("R. Wrist",  _fmt(report.right_wrist_speed, frame_idx, ".3f"))

        if report.tempo is not None:
            st.caption(
                f"Tempo **{report.tempo.tempo_ratio:.2f}:1**"
                f" · T/A fr{report.tempo.takeaway_frame}"
                f" · Top fr{report.tempo.top_of_backswing_frame}"
                f" · Impact fr{report.tempo.impact_frame}"
                f" · BS {report.tempo.backswing_frames} fr"
                f" · DS {report.tempo.downswing_frames} fr"
            )

        for base_png, ts_arr in base_charts:
            st.image(_add_cursor(base_png, ts_arr, current_t), use_container_width=True)

    # ── swing assessment report (full width, below columns) ───────────────
    _swing_report(report)


if __name__ == "__main__":
    main()
