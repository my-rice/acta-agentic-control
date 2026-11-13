"""
Trajectory plotting and headless video rendering for campaign evidence.
"""

from __future__ import annotations

import argparse
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import mujoco
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.jax_rollout import state_to_qpos_qvel


@dataclass(frozen=True)
class TrajectorySet:
    label: str
    path: Path
    trajectories: np.ndarray
    costs: np.ndarray | None

    @property
    def n_rollouts(self) -> int:
        return int(self.trajectories.shape[0])

    @property
    def t_end(self) -> int:
        return int(self.trajectories.shape[1])

    @property
    def state_dim(self) -> int:
        return int(self.trajectories.shape[2])


@dataclass(frozen=True)
class StaticPlotResult:
    path: str
    kind: str
    xlim: tuple[float, float] | None
    ylim: tuple[float, float] | None


def _pyplot():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _finite_limits(*arrays: np.ndarray, pad_fraction: float = 0.05) -> tuple[float, float] | None:
    finite_parts = []
    for array in arrays:
        values = np.asarray(array, dtype=np.float64).ravel()
        values = values[np.isfinite(values)]
        if values.size:
            finite_parts.append(values)
    if not finite_parts:
        return None
    values = np.concatenate(finite_parts)
    low = float(values.min())
    high = float(values.max())
    if low == high:
        pad = 1.0 if low == 0.0 else abs(low) * pad_fraction
        return low - pad, high + pad
    pad = (high - low) * pad_fraction
    return low - pad, high + pad


def _axis_span(limits: tuple[float, float]) -> float:
    span = float(limits[1] - limits[0])
    return span if np.isfinite(span) and span > 0.0 else 1.0


def _readable_3d_box_aspect(
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    zlim: tuple[float, float],
    *,
    min_z_fraction: float = 0.55,
) -> tuple[float, float, float]:
    x_span = _axis_span(xlim)
    y_span = _axis_span(ylim)
    z_span = _axis_span(zlim)
    z_span = max(z_span, max(x_span, y_span) * float(min_z_fraction))
    return x_span, y_span, z_span


def _set_trajectory_legend(
    ax: Any,
    *,
    controller_labels: Sequence[str],
    line_styles: Sequence[str],
    agent_colors_by_index: dict[int, Any],
) -> None:
    from matplotlib.lines import Line2D

    handles = []
    if len(controller_labels) > 1:
        handles.extend(
            Line2D(
                [0],
                [0],
                color="0.2",
                linestyle=line_styles[index % len(line_styles)],
                linewidth=1.8,
                label=label,
            )
            for index, label in enumerate(controller_labels)
        )
    handles.extend(
        Line2D(
            [0],
            [0],
            color=color,
            linestyle="-",
            linewidth=2.4,
            label=f"Agent {agent_index + 1}",
        )
        for agent_index, color in sorted(agent_colors_by_index.items())
    )
    if handles:
        ax.legend(handles=handles, loc="best", fontsize="small")


def matched_axis_limits(
    series_by_label: dict[str, np.ndarray],
    *,
    include_zero: bool = False,
) -> tuple[tuple[float, float], tuple[float, float] | None]:
    if not series_by_label:
        raise ValueError("At least one series is required.")
    lengths = [np.asarray(values).shape[0] for values in series_by_label.values()]
    if min(lengths) <= 0:
        raise ValueError("Series must not be empty.")
    xlim = (0.0, float(max(lengths) - 1))
    ylim = _finite_limits(*[np.asarray(values) for values in series_by_label.values()])
    if include_zero and ylim is not None:
        ylim = (min(0.0, ylim[0]), max(0.0, ylim[1]))
    return xlim, ylim


def save_static_distribution_plot(
    *,
    values_by_label: dict[str, np.ndarray],
    output_path: str | Path,
    title: str,
    ylabel: str,
    ylim: tuple[float, float] | None = None,
) -> StaticPlotResult:
    plt = _pyplot()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    labels = list(values_by_label)
    values = [np.asarray(values_by_label[label], dtype=np.float64).ravel() for label in labels]
    if ylim is None:
        ylim = _finite_limits(*values)

    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=120)
    ax.boxplot(values, tick_labels=labels, showmeans=True)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)
    return StaticPlotResult(path=str(output), kind="distribution", xlim=None, ylim=ylim)


def save_static_trajectory_plot(
    *,
    positions_by_label: dict[str, np.ndarray],
    output_path: str | Path,
    title: str,
    agent_colors: Sequence[Sequence[float]] | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> StaticPlotResult:
    plt = _pyplot()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    flat_x = []
    flat_y = []
    for positions in positions_by_label.values():
        array = np.asarray(positions, dtype=np.float64)
        if array.ndim != 3 or array.shape[-1] < 2:
            raise ValueError("Positions must have shape (time, agents, position_dim>=2).")
        flat_x.append(array[..., 0])
        flat_y.append(array[..., 1])
    if xlim is None:
        xlim = _finite_limits(*flat_x)
    if ylim is None:
        ylim = _finite_limits(*flat_y)

    fig, ax = plt.subplots(figsize=(5.5, 5.0), dpi=120)
    line_styles = ("-", "--", ":", "-.")
    agent_colors_by_index = {}
    for label_index, (label, positions) in enumerate(positions_by_label.items()):
        array = np.asarray(positions, dtype=np.float64)
        for agent_index in range(array.shape[1]):
            if agent_colors is not None and agent_index < len(agent_colors):
                color = tuple(float(channel) for channel in agent_colors[agent_index][:4])
            else:
                color = agent_colors_by_index.get(agent_index)
            (line,) = ax.plot(
                array[:, agent_index, 0],
                array[:, agent_index, 1],
                color=color,
                linestyle=line_styles[label_index % len(line_styles)],
                linewidth=1.8,
            )
            marker_color = line.get_color()
            agent_colors_by_index.setdefault(agent_index, marker_color)
            ax.scatter(
                array[0, agent_index, 0],
                array[0, agent_index, 1],
                marker="o",
                s=46,
                color=marker_color,
                edgecolors="white",
                linewidths=0.6,
                zorder=3,
            )
            ax.scatter(
                array[-1, agent_index, 0],
                array[-1, agent_index, 1],
                marker="x",
                s=70,
                color=marker_color,
                linewidths=1.8,
                zorder=3,
            )
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="box")
    _set_trajectory_legend(
        ax,
        controller_labels=list(positions_by_label),
        line_styles=line_styles,
        agent_colors_by_index=agent_colors_by_index,
    )
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)
    return StaticPlotResult(path=str(output), kind="trajectory", xlim=xlim, ylim=ylim)


def save_static_trajectory_3d_plot(
    *,
    positions_by_label: dict[str, np.ndarray],
    output_path: str | Path,
    title: str,
    agent_colors: Sequence[Sequence[float]] | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> StaticPlotResult:
    plt = _pyplot()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    flat_x = []
    flat_y = []
    flat_z = []
    for positions in positions_by_label.values():
        array = np.asarray(positions, dtype=np.float64)
        if array.ndim != 3 or array.shape[-1] < 3:
            raise ValueError("Positions must have shape (time, agents, position_dim>=3).")
        flat_x.append(array[..., 0])
        flat_y.append(array[..., 1])
        flat_z.append(array[..., 2])
    if xlim is None:
        xlim = _finite_limits(*flat_x)
    if ylim is None:
        ylim = _finite_limits(*flat_y)
    zlim = _finite_limits(*flat_z)

    fig = plt.figure(figsize=(6.2, 5.4), dpi=120)
    ax = fig.add_subplot(111, projection="3d")
    if hasattr(ax, "set_proj_type"):
        ax.set_proj_type("ortho")
    line_styles = ("-", "--", ":", "-.")
    agent_colors_by_index = {}
    for label_index, (label, positions) in enumerate(positions_by_label.items()):
        array = np.asarray(positions, dtype=np.float64)
        for agent_index in range(array.shape[1]):
            if agent_colors is not None and agent_index < len(agent_colors):
                color = tuple(float(channel) for channel in agent_colors[agent_index][:4])
            else:
                color = agent_colors_by_index.get(agent_index)
            (line,) = ax.plot(
                array[:, agent_index, 0],
                array[:, agent_index, 1],
                array[:, agent_index, 2],
                color=color,
                linestyle=line_styles[label_index % len(line_styles)],
                linewidth=1.8,
            )
            marker_color = line.get_color()
            agent_colors_by_index.setdefault(agent_index, marker_color)
            ax.scatter(
                array[0, agent_index, 0],
                array[0, agent_index, 1],
                array[0, agent_index, 2],
                marker="o",
                s=54,
                color=marker_color,
                edgecolors="white",
                linewidths=0.6,
                depthshade=False,
            )
            ax.scatter(
                array[-1, agent_index, 0],
                array[-1, agent_index, 1],
                array[-1, agent_index, 2],
                marker="x",
                s=78,
                color=marker_color,
                linewidths=1.8,
                depthshade=False,
            )
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if zlim is not None:
        ax.set_zlim(*zlim)
    if xlim is not None and ylim is not None and zlim is not None and hasattr(ax, "set_box_aspect"):
        ax.set_box_aspect(_readable_3d_box_aspect(xlim, ylim, zlim))
    ax.view_init(elev=24, azim=-58)
    ax.grid(True, alpha=0.3)
    _set_trajectory_legend(
        ax,
        controller_labels=list(positions_by_label),
        line_styles=line_styles,
        agent_colors_by_index=agent_colors_by_index,
    )
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)
    return StaticPlotResult(path=str(output), kind="trajectory_3d", xlim=xlim, ylim=ylim)


def build_review_record_args(
    *,
    playback_speed: float = 1.0,
    camera: str = "orbit",
    show_traces: bool = True,
    record_width: int = 1920,
    record_height: int = 1080,
    record_fps_value: float | None = None,
    record_distance: float | None = 4.0,
    trace_width: float = 0.004,
    trace_z: float = 0.012,
) -> argparse.Namespace:
    if float(playback_speed) <= 0.0:
        raise ValueError("playback_speed must be > 0.")
    if int(record_width) <= 0 or int(record_height) <= 0:
        raise ValueError("record_width and record_height must be positive.")
    if record_fps_value is not None and float(record_fps_value) <= 0.0:
        raise ValueError("record_fps must be positive when provided.")
    if record_distance is not None and float(record_distance) <= 0.0:
        raise ValueError("record_distance must be positive when provided.")
    if float(trace_width) <= 0.0:
        raise ValueError("trace_width must be positive.")
    if float(trace_z) < 0.0:
        raise ValueError("trace_z must be non-negative.")
    if camera not in {"orbit", "angled", "side", "top_down", "fixed"}:
        raise ValueError(f"Unsupported review video camera {camera!r}.")

    return argparse.Namespace(
        record_fps=record_fps_value,
        record_width=int(record_width),
        record_height=int(record_height),
        record_camera=str(camera),
        record_camera_name="angled",
        record_orbit_start=35.0,
        record_orbit_degrees=180.0,
        record_elevation=-28.0,
        record_elevation_wobble=8.0,
        record_distance=None if record_distance is None else float(record_distance),
        record_maxgeom=20000,
        record_title_height=58,
        playback_speed=float(playback_speed),
        show_traces=bool(show_traces),
        trace_width=float(trace_width),
        trace_stride=2,
        trace_alpha=0.72,
        trace_z=float(trace_z),
    )


def default_label(path: Path) -> str:
    if path.name == "trajectories.npy" and path.parent.name:
        return path.parent.name
    return path.stem


def load_trajectory_set(path_like: str, label: str | None = None) -> TrajectorySet:
    """Load trajectories and optional sidecar arrays from an eval directory."""
    path = Path(path_like)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing trajectories: {path}. Complete the run's validation "
            "evaluation before using review tools."
        )
    trajectories = np.load(path)
    if trajectories.ndim != 3:
        raise ValueError(
            f"Expected {path} to have shape (n_rollouts, T, n_state), got {trajectories.shape}."
        )

    costs_path = path.with_name("costs.npy")
    costs = np.load(costs_path) if costs_path.exists() else None
    if costs is not None:
        if costs.ndim != 1:
            raise ValueError(f"Expected {costs_path} with shape (n_rollouts,), got {costs.shape}.")
        if costs.shape[0] != trajectories.shape[0]:
            raise ValueError(
                f"{costs_path} has {costs.shape[0]} costs, but {path} has "
                f"{trajectories.shape[0]} rollouts."
            )

    return TrajectorySet(
        label=label or default_label(path),
        path=path,
        trajectories=np.asarray(trajectories),
        costs=np.asarray(costs) if costs is not None else None,
    )


def build_recording_xml(xml_path: Path, *, offwidth: int, offheight: int) -> Path:
    """Create a temporary MJCF with a large enough offscreen framebuffer.

    MuJoCo's offscreen renderer checks ``<visual><global offwidth=... offheight=.../>``
    at model compile time.  The source MJCF can stay unchanged; this temporary
    copy only exists for video export.
    """
    offwidth = int(offwidth)
    offheight = int(offheight)
    if offwidth <= 0 or offheight <= 0:
        raise ValueError("offscreen framebuffer dimensions must be positive.")

    tree = ET.parse(xml_path)
    root = tree.getroot()

    visual = root.find("visual")
    if visual is None:
        visual = ET.Element("visual")
        root.insert(0, visual)

    global_node = visual.find("global")
    if global_node is None:
        global_node = ET.Element("global")
        visual.insert(0, global_node)

    current_width = int(float(global_node.attrib.get("offwidth", "0")))
    current_height = int(float(global_node.attrib.get("offheight", "0")))
    global_node.set("offwidth", str(max(current_width, offwidth)))
    global_node.set("offheight", str(max(current_height, offheight)))

    ET.indent(root, space="  ")

    handle = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".xml",
        prefix=".visualize_recording_",
        dir=str(xml_path.parent),
        delete=False,
        encoding="utf-8",
    )
    with handle:
        handle.write(ET.tostring(root, encoding="unicode"))

    return Path(handle.name)


def convert_state_to_qpos_qvel_checked(
    state: np.ndarray,
    *,
    nq: int,
    nv: int,
    dof_per_entity: int,
    qpos_dim_per_entity: int | None = None,
    qvel_dim_per_entity: int | None = None,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a saved flat state to MuJoCo qpos/qvel and check dimensions."""
    state = np.asarray(state, dtype=np.float64)
    qpos, qvel = state_to_qpos_qvel(
        state,
        dof_per_entity=dof_per_entity,
        qpos_dim_per_entity=qpos_dim_per_entity,
        qvel_dim_per_entity=qvel_dim_per_entity,
    )
    qpos = np.asarray(qpos, dtype=np.float64)
    qvel = np.asarray(qvel, dtype=np.float64)

    if qpos.shape != (nq,):
        raise ValueError(
            f"{label}: converted qpos has shape {qpos.shape}, expected {(nq,)}. "
            "Check that the trajectory file matches the MJCF and qpos/qvel dimensions."
        )
    if qvel.shape != (nv,):
        raise ValueError(
            f"{label}: converted qvel has shape {qvel.shape}, expected {(nv,)}. "
            "Check that the trajectory file matches the MJCF and qpos/qvel dimensions."
        )

    return qpos, qvel


def set_frame_state(
    *,
    data: mujoco.MjData,
    base_model: mujoco.MjModel,
    states: Sequence[np.ndarray],
    labels: Sequence[str],
    dof_per_entity: int,
    qpos_dim_per_entity: int | None = None,
    qvel_dim_per_entity: int | None = None,
) -> None:
    """Write one replay frame into MuJoCo data."""
    qpos_parts: list[np.ndarray] = []
    qvel_parts: list[np.ndarray] = []

    for state, label in zip(states, labels, strict=False):
        qpos, qvel = convert_state_to_qpos_qvel_checked(
            state,
            nq=base_model.nq,
            nv=base_model.nv,
            dof_per_entity=dof_per_entity,
            qpos_dim_per_entity=qpos_dim_per_entity,
            qvel_dim_per_entity=qvel_dim_per_entity,
            label=label,
        )
        qpos_parts.append(qpos)
        qvel_parts.append(qvel)

    qpos = np.concatenate(qpos_parts, axis=0)
    qvel = np.concatenate(qvel_parts, axis=0)

    if qpos.shape != data.qpos.shape:
        raise ValueError(f"Display qpos has shape {qpos.shape}, expected {data.qpos.shape}.")
    if qvel.shape != data.qvel.shape:
        raise ValueError(f"Display qvel has shape {qvel.shape}, expected {data.qvel.shape}.")

    data.qpos[:] = qpos
    data.qvel[:] = qvel

    if data.ctrl.size:
        data.ctrl[:] = 0.0


def mj_name(model: mujoco.MjModel, obj_type: mujoco.mjtObj, obj_id: int) -> str:
    name = mujoco.mj_id2name(model, obj_type, int(obj_id))
    return name or ""


def material_or_object_rgba(
    model: mujoco.MjModel,
    *,
    mat_id: int,
    object_rgba: np.ndarray,
) -> np.ndarray:
    """Return material color when present, otherwise the object color."""
    if int(mat_id) >= 0:
        rgba = np.array(model.mat_rgba[int(mat_id)], dtype=np.float32)
    else:
        rgba = np.array(object_rgba, dtype=np.float32)

    if rgba.shape != (4,):
        rgba = np.array([0.5, 0.5, 0.5, 1.0], dtype=np.float32)

    return rgba


def geom_effective_rgba(model: mujoco.MjModel, geom_id: int) -> np.ndarray:
    return material_or_object_rgba(
        model,
        mat_id=int(model.geom_matid[int(geom_id)]),
        object_rgba=np.asarray(model.geom_rgba[int(geom_id)]),
    )


def site_effective_rgba(model: mujoco.MjModel, site_id: int) -> np.ndarray:
    return material_or_object_rgba(
        model,
        mat_id=int(model.site_matid[int(site_id)]),
        object_rgba=np.asarray(model.site_rgba[int(site_id)]),
    )


def rgba_saturation(rgb: np.ndarray) -> float:
    rgb = np.asarray(rgb, dtype=np.float32)
    return float(np.max(rgb) - np.min(rgb))


def rgba_brightness(rgb: np.ndarray) -> float:
    rgb = np.asarray(rgb, dtype=np.float32)
    return float(np.mean(rgb))


def fallback_agent_colors(alpha: float) -> list[np.ndarray]:
    """Return a small palette for traces when model colors are unclear."""
    return [
        np.array([0.10, 0.40, 1.00, alpha], dtype=np.float32),
        np.array([1.00, 0.25, 0.10, alpha], dtype=np.float32),
        np.array([0.10, 0.80, 0.25, alpha], dtype=np.float32),
        np.array([0.80, 0.10, 1.00, alpha], dtype=np.float32),
        np.array([1.00, 0.70, 0.10, alpha], dtype=np.float32),
        np.array([0.00, 0.80, 0.90, alpha], dtype=np.float32),
        np.array([0.95, 0.20, 0.55, alpha], dtype=np.float32),
        np.array([0.45, 0.75, 0.10, alpha], dtype=np.float32),
    ]


def colors_are_distinct(colors: Sequence[np.ndarray], *, threshold: float = 0.16) -> bool:
    """Return whether inferred RGB colors are separated enough to be useful."""
    if len(colors) <= 1:
        return True
    rgbs = [np.asarray(color, dtype=np.float32)[:3] for color in colors]
    for i, rgb_i in enumerate(rgbs):
        for rgb_j in rgbs[i + 1 :]:
            if float(np.linalg.norm(rgb_i - rgb_j)) < threshold:
                return False
    return True


def task_marker_colors(model: mujoco.MjModel, *, n_agents: int, alpha: float) -> list[np.ndarray] | None:
    """Infer per-agent colors from task start/goal markers when bodies are identical."""
    colors: list[np.ndarray] = []
    for agent_idx in range(n_agents):
        marker_names = (
            f"start_d{agent_idx + 1}",
            f"goal_d{agent_idx + 1}_core",
        )
        color = None
        for marker_name in marker_names:
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, marker_name)
            if geom_id < 0:
                continue
            rgba = geom_effective_rgba(model, geom_id)
            if visual_color_score(
                rgba=rgba,
                name=marker_name,
                size_score=geom_size_score(model, geom_id),
                is_site=False,
            ) > -1.0:
                color = np.array(rgba, dtype=np.float32, copy=True)
                color[3] = float(alpha)
                break
        if color is None:
            return None
        colors.append(color)

    if not colors_are_distinct(colors):
        return None
    return colors


def body_descendants(model: mujoco.MjModel, root_body_id: int) -> list[int]:
    """Return a body and all descendants in MuJoCo body order."""
    root_body_id = int(root_body_id)
    descendants = [root_body_id]

    for body_id in range(root_body_id + 1, model.nbody):
        parent = int(model.body_parentid[body_id])
        if parent in descendants:
            descendants.append(body_id)

    return descendants


def geom_size_score(model: mujoco.MjModel, geom_id: int) -> float:
    size = np.asarray(model.geom_size[int(geom_id)], dtype=np.float32)
    return float(np.linalg.norm(size))


def site_size_score(model: mujoco.MjModel, site_id: int) -> float:
    size = np.asarray(model.site_size[int(site_id)], dtype=np.float32)
    return float(np.linalg.norm(size))


def name_penalty(name: str) -> float:
    """Score down names that usually describe helpers or dark parts."""
    name_l = name.lower()

    penalty = 0.0

    weak_terms = (
        "shadow",
        "floor",
        "ground",
        "wall",
        "obstacle",
        "obst",
        "marker",
        "zone",
        "goal",
        "start",
    )
    for term in weak_terms:
        if term in name_l:
            penalty += 2.0

    # These are often dark/grey parts attached to an otherwise colored agent.
    dark_part_terms = (
        "rotor",
        "prop",
        "arm",
        "dark",
        "thruster",
        "thrust",
        "motor",
    )
    for term in dark_part_terms:
        if term in name_l:
            penalty += 0.75

    return penalty


def name_bonus(name: str) -> float:
    """Score up names that usually identify the main agent body."""
    name_l = name.lower()

    bonus = 0.0
    strong_terms = (
        "agent",
        "body",
        "main",
        "core",
        "drone",
    )
    for term in strong_terms:
        if term in name_l:
            bonus += 0.5

    return bonus


def visual_color_score(
    *,
    rgba: np.ndarray,
    name: str,
    size_score: float,
    is_site: bool,
) -> float:
    """Score how likely a color is to be useful for an agent trace."""
    rgba = np.asarray(rgba, dtype=np.float32)
    rgb = rgba[:3]
    alpha = float(rgba[3])

    sat = rgba_saturation(rgb)
    bright = rgba_brightness(rgb)

    if alpha <= 0.001:
        return -1e9

    score = 0.0
    score += 6.0 * sat
    score += 1.5 * alpha
    score += 0.5 * min(size_score, 1.0)

    if bright < 0.12:
        score -= 2.0
    if bright > 0.92 and sat < 0.10:
        score -= 2.0

    if sat < 0.08:
        score -= 3.0

    score += name_bonus(name)
    score -= name_penalty(name)

    if is_site:
        score -= 0.35

    return float(score)


def joint_qpos_order(model: mujoco.MjModel) -> list[int]:
    """Return joint ids sorted by qpos address."""
    joint_ids = list(range(model.njnt))
    joint_ids.sort(key=lambda j: int(model.jnt_qposadr[j]))
    return joint_ids


def joint_qpos_width(model: mujoco.MjModel, joint_id: int) -> int:
    """Return the qpos width for one MuJoCo joint."""
    joint_type = int(model.jnt_type[int(joint_id)])
    if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
        return 7
    if joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
        return 4
    return 1


def infer_agent_body_groups(model: mujoco.MjModel, *, qpos_dim_per_entity: int) -> list[list[int]]:
    """Group bodies by each agent's qpos slice."""
    if qpos_dim_per_entity <= 0:
        raise ValueError("qpos_dim_per_entity must be positive.")

    ordered_joints = joint_qpos_order(model)
    groups: list[list[int]] = []

    for start in range(0, model.nq, qpos_dim_per_entity):
        end = start + qpos_dim_per_entity
        joint_group = [
            joint_id
            for joint_id in ordered_joints
            if int(model.jnt_qposadr[joint_id]) < end
            and int(model.jnt_qposadr[joint_id]) + joint_qpos_width(model, joint_id) > start
        ]
        if not joint_group:
            continue

        body_ids: list[int] = []
        for joint_id in joint_group:
            body_id = int(model.jnt_bodyid[int(joint_id)])
            if body_id not in body_ids:
                body_ids.append(body_id)

        expanded: list[int] = []
        for body_id in body_ids:
            for descendant in body_descendants(model, body_id):
                if descendant not in expanded:
                    expanded.append(descendant)

        groups.append(expanded)

    return groups


def candidate_colors_for_body_group(
    model: mujoco.MjModel,
    body_ids: Sequence[int],
) -> list[tuple[float, np.ndarray, str]]:
    """Collect scored color candidates from geoms and sites in a body group."""
    candidates: list[tuple[float, np.ndarray, str]] = []

    body_id_set = {int(body_id) for body_id in body_ids}

    for geom_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[geom_id])
        if body_id not in body_id_set:
            continue

        name = mj_name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        rgba = geom_effective_rgba(model, geom_id)
        score = visual_color_score(
            rgba=rgba,
            name=name,
            size_score=geom_size_score(model, geom_id),
            is_site=False,
        )
        candidates.append((score, rgba, f"geom:{name or geom_id}"))

    for site_id in range(model.nsite):
        body_id = int(model.site_bodyid[site_id])
        if body_id not in body_id_set:
            continue

        name = mj_name(model, mujoco.mjtObj.mjOBJ_SITE, site_id)
        rgba = site_effective_rgba(model, site_id)
        score = visual_color_score(
            rgba=rgba,
            name=name,
            size_score=site_size_score(model, site_id),
            is_site=True,
        )
        candidates.append((score, rgba, f"site:{name or site_id}"))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates


def infer_agent_colors_from_model(
    model: mujoco.MjModel,
    *,
    n_agents: int,
    qpos_dim_per_entity: int,
    alpha: float,
) -> list[np.ndarray]:
    """Infer one trace color per agent from the MJCF."""
    body_groups = infer_agent_body_groups(model, qpos_dim_per_entity=qpos_dim_per_entity)
    fallback = fallback_agent_colors(alpha)

    colors: list[np.ndarray] = []

    for agent_idx in range(n_agents):
        if agent_idx < len(body_groups):
            candidates = candidate_colors_for_body_group(model, body_groups[agent_idx])
        else:
            candidates = []

        if candidates and candidates[0][0] > -1.0:
            color = np.array(candidates[0][1], dtype=np.float32, copy=True)
        else:
            color = np.array(fallback[agent_idx % len(fallback)], dtype=np.float32, copy=True)
        color[3] = float(alpha)
        colors.append(color)

    if not colors_are_distinct(colors):
        marker_colors = task_marker_colors(model, n_agents=n_agents, alpha=alpha)
        if marker_colors is not None:
            colors = marker_colors
        else:
            colors = [np.array(fallback[idx % len(fallback)], dtype=np.float32, copy=True) for idx in range(n_agents)]
            for color in colors:
                color[3] = float(alpha)

    return colors


def trajectory_xy_points(
    traj: np.ndarray,
    *,
    base_model: mujoco.MjModel,
    dof_per_entity: int,
    qpos_dim_per_entity: int | None = None,
    qvel_dim_per_entity: int | None = None,
) -> np.ndarray:
    """Convert a flat trajectory into per-agent 3D trace points."""
    points = []

    for state in traj:
        qpos, _ = convert_state_to_qpos_qvel_checked(
            state,
            nq=base_model.nq,
            nv=base_model.nv,
            dof_per_entity=dof_per_entity,
            qpos_dim_per_entity=qpos_dim_per_entity,
            qvel_dim_per_entity=qvel_dim_per_entity,
            label="trace",
        )

        qpos_dim = dof_per_entity if qpos_dim_per_entity is None else int(qpos_dim_per_entity)
        if qpos.size % qpos_dim != 0:
            raise ValueError(
                f"qpos size {qpos.size} is not divisible by qpos_dim_per_entity={qpos_dim}."
            )

        points.append(qpos.reshape(-1, qpos_dim)[:, :3].copy())

    return np.asarray(points, dtype=np.float64)


def clear_mjv_geom_label(geom: Any) -> None:
    """Clear the text label of a recycled visual geom slot.

    Offscreen rendering reuses renderer.scene geoms, and mjv_connector does not
    clear their labels; a stale label would draw random glyphs next to the traces.
    """
    geom.label = ""


def initialize_connector_geom(geom: Any, *, width: float, rgba: np.ndarray) -> None:
    """Put a visual geom slot in a clean state before mjv_connector fills it."""
    mujoco.mjv_initGeom(
        geom,
        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        np.array([width, width, width], dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).reshape(-1),
        np.asarray(rgba, dtype=np.float32),
    )
    clear_mjv_geom_label(geom)


def draw_trace_geoms(
    scene: Any,
    traces: Sequence[np.ndarray],
    *,
    frame_idx: int,
    width: float,
    stride: int,
    alpha: float,
    z: float,
    agent_colors: Sequence[np.ndarray],
) -> None:
    """Draw rollout traces into a renderer scene."""
    stride = max(1, int(stride))
    width = max(1e-6, float(width))

    for trace in traces:
        last = min(frame_idx + 1, trace.shape[0])

        for agent_idx in range(trace.shape[1]):
            color = np.array(
                agent_colors[agent_idx % len(agent_colors)],
                dtype=np.float32,
                copy=True,
            )
            color[3] = float(alpha)

            pts = trace[:last:stride, agent_idx]

            for a, b in zip(pts[:-1], pts[1:]):
                if scene.ngeom >= scene.maxgeom:
                    return

                geom = scene.geoms[scene.ngeom]

                if a.shape[0] >= 3:
                    from_pt = np.array([float(a[0]), float(a[1]), float(a[2])], dtype=np.float64)
                    to_pt = np.array([float(b[0]), float(b[1]), float(b[2])], dtype=np.float64)
                else:
                    from_pt = np.array([float(a[0]), float(a[1]), float(z)], dtype=np.float64)
                    to_pt = np.array([float(b[0]), float(b[1]), float(z)], dtype=np.float64)

                initialize_connector_geom(geom, width=width, rgba=color)

                mujoco.mjv_connector(
                    geom,
                    int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                    width,
                    from_pt,
                    to_pt,
                )
                clear_mjv_geom_label(geom)

                geom.matid = -1
                geom.rgba[:] = color

                scene.ngeom += 1


def record_fps(model: mujoco.MjModel, args: argparse.Namespace) -> float:
    """Resolve video FPS from the configured value or the model timestep."""
    if args.record_fps is not None:
        fps = float(args.record_fps)
    else:
        fps = float(args.playback_speed) / float(model.opt.timestep)
    if fps <= 0.0:
        raise ValueError("record_fps must be positive when provided.")
    return fps


def make_renderer(model: mujoco.MjModel, args: argparse.Namespace) -> mujoco.Renderer:
    """Create a MuJoCo offscreen renderer with trace-friendly geom capacity."""
    return mujoco.Renderer(
        model,
        height=int(args.record_height),
        width=int(args.record_width),
        max_geom=int(args.record_maxgeom),
    )


def smoothstep(s: float) -> float:
    s = min(1.0, max(0.0, float(s)))
    return s * s * (3.0 - 2.0 * s)


def free_camera_for_record_frame(
    model: mujoco.MjModel,
    *,
    frame_idx: int,
    n_frames: int,
    args: argparse.Namespace,
) -> mujoco.MjvCamera:
    """Create a deterministic free camera for one exported frame."""
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)

    center = np.asarray(model.stat.center, dtype=np.float64).reshape(3)
    extent = max(float(model.stat.extent), 1.0)
    cam.lookat[:] = center
    cam.distance = float(args.record_distance) if args.record_distance is not None else max(8.0, 1.55 * extent)

    mode = str(args.record_camera)
    if mode == "top_down":
        cam.azimuth = 90.0
        cam.elevation = -90.0
    elif mode == "side":
        cam.azimuth = 0.0
        cam.elevation = float(args.record_elevation)
    elif mode == "angled":
        cam.azimuth = float(args.record_orbit_start)
        cam.elevation = float(args.record_elevation)
    else:
        s = smoothstep(frame_idx / max(n_frames - 1, 1))
        cam.azimuth = float(args.record_orbit_start) + float(args.record_orbit_degrees) * s
        cam.elevation = float(args.record_elevation) + float(args.record_elevation_wobble) * np.sin(np.pi * s)

    return cam


def record_camera_for_frame(
    model: mujoco.MjModel,
    *,
    frame_idx: int,
    n_frames: int,
    args: argparse.Namespace,
) -> Any:
    if str(args.record_camera) == "fixed":
        return str(args.record_camera_name)
    return free_camera_for_record_frame(model, frame_idx=frame_idx, n_frames=n_frames, args=args)


def overlay_video_title(
    frame: np.ndarray,
    *,
    title: str,
    rollout_idx: int,
    args: argparse.Namespace,
) -> np.ndarray:
    title_height = int(args.record_title_height)
    img = Image.fromarray(np.asarray(frame, dtype=np.uint8))
    draw = ImageDraw.Draw(img)
    width, _height = img.size
    band_h = min(max(title_height, 24), max(24, img.size[1] // 3))

    draw.rectangle((0, 0, width, band_h), fill=(255, 255, 255))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(14, int(0.44 * band_h)))
        small_font = ImageFont.truetype("DejaVuSans.ttf", max(10, int(0.28 * band_h)))
    except OSError:
        font = ImageFont.load_default()
        small_font = ImageFont.load_default()

    draw.text((18, max(4, int(0.12 * band_h))), title, fill=(0, 0, 0), font=font)
    draw.text(
        (18, max(18, int(0.62 * band_h))),
        f"rollout {rollout_idx:04d}",
        fill=(80, 80, 80),
        font=small_font,
    )
    return np.asarray(img)


def open_video_writer(path: Path, *, fps: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    return imageio.get_writer(
        str(path),
        fps=float(fps),
        codec="libx264",
        quality=8,
        macro_block_size=1,
    )


def write_recorded_clip(
    *,
    writer: Any,
    renderer: mujoco.Renderer,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    dataset: TrajectorySet,
    rollout_idx: int,
    args: argparse.Namespace,
    dof_per_entity: int,
    qpos_dim_per_entity: int,
    qvel_dim_per_entity: int,
    agent_colors: Sequence[np.ndarray],
    before_render: Callable[[mujoco.MjModel, Any], None] | None = None,
) -> None:
    """Render one rollout from one dataset to an already-open writer.
    """
    traj = dataset.trajectories[rollout_idx]
    t_frames = int(traj.shape[0])
    labels = [dataset.label]

    if args.show_traces:
        trace_points = [
            trajectory_xy_points(
                traj,
                base_model=model,
                dof_per_entity=dof_per_entity,
                qpos_dim_per_entity=qpos_dim_per_entity,
                qvel_dim_per_entity=qvel_dim_per_entity,
            )
        ]
    else:
        trace_points = []

    for frame_idx in range(t_frames):
        set_frame_state(
            data=data,
            base_model=model,
            states=[traj[frame_idx]],
            labels=labels,
            dof_per_entity=dof_per_entity,
            qpos_dim_per_entity=qpos_dim_per_entity,
            qvel_dim_per_entity=qvel_dim_per_entity,
        )
        mujoco.mj_forward(model, data)

        camera = record_camera_for_frame(
            model,
            frame_idx=frame_idx,
            n_frames=t_frames,
            args=args,
        )
        if before_render is not None:
            before_render(model, camera)
        renderer.update_scene(data, camera=camera)

        if args.show_traces:
            draw_trace_geoms(
                renderer.scene,
                trace_points,
                frame_idx=frame_idx,
                width=float(args.trace_width),
                stride=int(args.trace_stride),
                alpha=float(args.trace_alpha),
                z=float(args.trace_z),
                agent_colors=agent_colors,
            )

        frame = renderer.render()
        frame = overlay_video_title(
            frame,
            title=dataset.label,
            rollout_idx=rollout_idx,
            args=args,
        )
        writer.append_data(frame)


def record_dataset_to_path(
    *,
    path: Path,
    model: mujoco.MjModel,
    dataset: TrajectorySet,
    rollout_ids: Sequence[int],
    args: argparse.Namespace,
    dof_per_entity: int,
    qpos_dim_per_entity: int,
    qvel_dim_per_entity: int,
    agent_colors: Sequence[np.ndarray],
    fps: float,
) -> None:
    """Render one dataset to one MP4, possibly with multiple rollouts concatenated."""
    data = mujoco.MjData(model)

    with make_renderer(model, args) as renderer:
        with open_video_writer(path, fps=fps) as writer:
            for rollout_idx in rollout_ids:
                write_recorded_clip(
                    writer=writer,
                    renderer=renderer,
                    model=model,
                    data=data,
                    dataset=dataset,
                    rollout_idx=int(rollout_idx),
                    args=args,
                    dof_per_entity=dof_per_entity,
                    qpos_dim_per_entity=qpos_dim_per_entity,
                    qvel_dim_per_entity=qvel_dim_per_entity,
                    agent_colors=agent_colors,
                )
