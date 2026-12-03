"""Stationary parameter atlas: small-sample Gaussian and classical-MDS analysis of complete parameter rows.

Library (the deck's joint-map preparation imports it) plus two subcommands
(``python scripts/stcmp_atlas.py SUB --help`` for each):
  v4         extract identifiable native v4 coordinates from released calibration payloads
             (run with PYTHONPATH=src; data_processing is imported only by this subcommand)
  baselines  build the baseline parameter atlas from portable training fit receipts

Both write into <campaign>/atlas; baselines reads the v4_atlas.json that v4 emits.
Only numpy is imported at module level; render() imports matplotlib.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, cast

import numpy as np

if TYPE_CHECKING:
    from data_processing.noise_model.v4 import V4Params

CENSUS = {
    "avq": ("AVQ", "#0072B2"),
    "f450": ("F450", "#E69F00"),
    "f330": ("F330", "#009E73"),
    "agh": ("AGH", "#CC79A7"),
    "kuleuven": ("KU Leuven", "#D55E00"),
    "dregon": ("DREGON", "#173C52"),
    "maverick": ("Maverick", "#8C8C8C"),
    "nss": ("NSS", "#9B6B39"),
    "salford": ("Salford", "#7255AD"),
    "3dr_iris": ("3DR IRIS", "#527611"),
}
SUPPLEMENT = "agh_motor4"
LABELS = CENSUS | {SUPPLEMENT: ("AGH motor 4", "#CC79A7")}
MARKERS = dict(zip(LABELS, ("o", "s", "^", "v", "P", "X", "p", "h", ">", "<", "D"), strict=True))


@dataclass(frozen=True)
class Block:
    key: str
    title: str
    description: str
    columns: tuple[str, ...]
    rows: dict[str, np.ndarray]
    omitted: dict[str, str]


def emit(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / path.name
        stage.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.replace(path)


def ordered_ids(rows: dict) -> list[str]:
    return [k for k in LABELS if k in rows]


def helmert(n: int) -> np.ndarray:
    """Rows are orthonormal log-power contrasts; no singular compositional axis."""
    out = np.zeros((n - 1, n))
    for i in range(1, n):
        out[i - 1, :i] = 1 / np.sqrt(i * (i + 1))
        out[i - 1, i] = -i / np.sqrt(i * (i + 1))
    return out


def contrast(samples: np.ndarray, edges_hz: tuple[int, ...]) -> np.ndarray:
    """Integrate mic-centred log density uniformly in log-frequency by bands.

    samples is (..., M, 5 * 24) from band_grid; equal log-band weight. Centre
    each microphone first so a frequency-independent gain on any mic cancels.
    """
    bands = np.asarray(samples).reshape(samples.shape[:-1] + (len(edges_hz) - 1, 24)).mean(axis=-1)
    bands = bands - bands.mean(axis=-1, keepdims=True)
    return np.median(bands, axis=-2) @ helmert(len(edges_hz) - 1).T


def band_grid(edges_hz: tuple[int, ...]) -> np.ndarray:
    edge = np.log(edges_hz)
    return np.exp(
        (edge[:-1, None] + (edge[1:] - edge[:-1])[:, None] * (np.arange(24) + 0.5) / 24).ravel()
    )


def paired_dist(x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)


def _relative_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _sample_cov(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=0)).T @ (x - x.mean(axis=0)) / len(x)


def analyze(block: Block) -> dict:
    """Equal airframe weights; OAS ridge for covariance, not for Euclidean MDS."""
    unknown = (set(block.rows) | set(block.omitted)) - LABELS.keys()
    if unknown or set(block.rows) & set(block.omitted):
        raise ValueError(f"{block.key}: unexpected or double-labelled rigs {unknown}")
    ids = [k for k in CENSUS if k in block.rows]
    if len(ids) < 2:
        return dict(
            key=block.key,
            title=block.title,
            description=block.description,
            columns=list(block.columns),
            omitted=block.omitted,
            included=ids,
            status=f"no Gaussian or MDS (only {len(ids)} evidenced airframes)",
            native_rows={k: row.tolist() for k, row in block.rows.items()},
        )
    x0 = np.stack([block.rows[k] for k in ids])
    if x0.shape[1] != len(block.columns) or not np.isfinite(x0).all():
        raise ValueError(f"{block.key}: malformed or nonfinite rows")
    n = len(ids)
    var = x0.var(axis=0)
    # Constant coordinates give no geometry; neither jitter nor a frozen prior
    # is used to populate them. Record any excluded column and its scale.
    valid = var > (1e-10 * np.maximum(1.0, np.max(np.abs(x0), axis=0))) ** 2
    if not valid.any():
        return dict(
            key=block.key,
            title=block.title,
            description=block.description,
            columns=list(block.columns),
            omitted=block.omitted,
            included=ids,
            status="no varying coordinate",
            native_rows={k: row.tolist() for k, row in block.rows.items()},
        )
    x = x0[:, valid]
    columns = np.array(block.columns)[valid].tolist()
    p = x.shape[1]
    mean = x.mean(0)
    scale = np.sqrt(var[valid])
    z = (x - mean) / scale
    cov = _sample_cov(z)
    u = float(np.trace(cov)) / p
    a = float(np.mean(cov**2))
    denom = (n + 1) * (a - u**2 / p)
    shrink = min(1.0, (a + u**2) / denom) if denom > 0 else 1.0
    cov_reg = (1 - shrink) * cov + shrink * u * np.eye(p)
    cov_native = cov_reg * scale[:, None] * scale[None, :]
    d = paired_dist(z)
    tri = np.triu_indices(n, 1)
    _, s, axes = np.linalg.svd(z, full_matrices=False)
    rank = int(np.count_nonzero(s > s[0] * max(n, p) * np.finfo(float).eps))
    # This is classical metric MDS: G = -.5 J D² J = ZZᵀ. SVD of Z
    # gives the same coordinates, permits natural out-of-sample projection and
    # does not introduce artificial negative MDS eigenvalues.
    axes2 = np.zeros((p, 2))
    for col in range(min(2, rank)):
        axis = axes[col]
        axes2[:, col] = axis * np.sign(axis[np.argmax(np.abs(axis))])
    xy = z @ axes2
    embedded = paired_dist(xy)
    full_pairs, reduced_pairs = d[tri], embedded[tri]
    # A small global residual can conceal compressed pairs; keep actual
    # pair labels and both distances rather than inferring closeness on plot.
    compressed = sorted(
        (
            (float(rd / fd), ids[i], ids[j], float(fd), float(rd))
            for i, j, fd, rd in zip(*tri, full_pairs, reduced_pairs, strict=True)
            if fd > 1e-12
        ),
        key=lambda row: row[0],
    )
    contractions = [
        dict(rigs=[a, b], full_distance=fd, mds_distance=rd, mds_to_full_ratio=ratio)
        for ratio, a, b, fd, rd in compressed[:3]
    ]
    eigen = np.r_[s**2, np.zeros(n - s.size)]
    ratio = eigen / eigen.sum()
    loo = []
    for i in range(n):
        keep = np.arange(n) != i
        q = x[keep]
        q_scale = q.std(axis=0)
        ok = q_scale > 1e-10 * np.maximum(1.0, np.max(np.abs(q), axis=0))
        dm = d[np.ix_(keep, keep)]
        ii = np.triu_indices(n - 1, 1)
        dk = paired_dist((q[:, ok] - q[:, ok].mean(0)) / q_scale[ok])
        # Rescale once for this perturbation diagnostic (not for the atlas).
        base, change = dm[ii], dk[ii]
        if np.linalg.norm(base) > 0 and np.linalg.norm(change) > 0:
            mult = np.dot(base, change) / np.dot(change, change)
            err = _relative_error(change * mult, base)
        else:
            err = None
        loo.append(
            dict(
                left_out=ids[i],
                standardized_distance_shape_relative_error=err,
                dimensions_dropped=np.array(columns)[~ok].tolist(),
            )
        )
    raw = paired_dist(x)[tri]
    mult = np.dot(d[tri], raw) / np.dot(raw, raw)
    points = {
        k: dict(x=float(pos[0]), y=float(pos[1]), in_fit=True)
        for k, pos in zip(ids, xy, strict=True)
    }
    supplemental = None
    if SUPPLEMENT in block.rows:
        row = np.asarray(block.rows[SUPPLEMENT], dtype=float)[valid]
        if not np.isfinite(row).all():
            raise ValueError(f"{block.key}: nonfinite supplemental input")
        z_out = (row - mean) / scale
        xy_out = z_out @ axes2
        points[SUPPLEMENT] = dict(x=float(xy_out[0]), y=float(xy_out[1]), in_fit=False)
        supplemental = dict(
            id=SUPPLEMENT,
            standardized_row=z_out.tolist(),
            distances_to_fit=np.linalg.norm(z - z_out, axis=1).tolist(),
            outside_plane_residual_norm=float(np.linalg.norm(z_out - xy_out @ axes2.T)),
        )
    return dict(
        key=block.key,
        title=block.title,
        description=block.description,
        status=(
            "descriptive two-airframe fit; not plotted"
            if n == 2
            else "descriptive one-dimensional fit; not plotted"
            if rank < 2
            else "fit"
        ),
        included=ids,
        omitted=block.omitted,
        columns=columns,
        constant_columns=[k for k, ok in zip(block.columns, valid, strict=True) if not ok],
        constant_coordinate_values={
            k: float(v)
            for k, v, ok in zip(block.columns, x0.mean(axis=0), valid, strict=True)
            if not ok
        },
        native_columns=list(block.columns),
        native_rows={k: block.rows[k].tolist() for k in ordered_ids(block.rows)},
        gaussian=dict(
            n=n,
            p=p,
            mean=mean.tolist(),
            mle_sd=scale.tolist(),
            convention="Equal airframe weight, empirical covariance divided by n. Scikit-learn-style OAS in standardized coordinates (p^-1 trace target; simplified shrinkage without the finite-p 2/p terms).",
            inverse_standardization="c = mean + mle_sd ⊙ z on varying coordinates; reinsert constant_coordinate_values in native_columns order before undoing the declared contrast transform",
            shrinkage_note="At shrinkage 1, zero correlations are imposed by the regularizer, not measured.",
            oas_shrinkage=shrink,
            target_standardized_variance=u,
            empirical_standardized_cov=cov.tolist(),
            standardized_cov=cov_reg.tolist(),
            native_cov=cov_native.tolist(),
            empirical_standardized_eigenvalues=np.linalg.eigvalsh(cov)[::-1].tolist(),
            standardized_eigenvalues=np.linalg.eigvalsh(cov_reg)[::-1].tolist(),
            native_eigenvalues=np.linalg.eigvalsh(cov_native)[::-1].tolist(),
            covariance_sensitivity=[
                dict(
                    shrinkage=t,
                    standardized_eigenvalues=np.linalg.eigvalsh((1 - t) * cov + t * u * np.eye(p))[
                        ::-1
                    ].tolist(),
                )
                for t in (0.0, 0.25, 0.5, 1.0)
            ],
        ),
        mds=dict(
            method="classical metric MDS of standardized Euclidean distances",
            units="within-block standardized Euclidean distance",
            invariance="translations, reflections and rotations preserve distances and stress; signs fixed only for display; axes are not shared across panels, especially with nearly tied eigenvalues",
            standardized_rows=z.tolist(),
            distances=d.tolist(),
            eigenvalues=eigen.tolist(),
            dimension=rank,
            rank_caveat=(
                "With two airframes the geometry is a line; fitted dispersion only illustrates that pair."
                if n == 2
                else "One-dimensional parameter block; no 2D plot."
                if rank < 2
                else "Two-dimensional fit is exact by rank when only two axes vary."
            ),
            axis_variance_fraction=ratio[:2].tolist(),
            cumulative_2d_variance=float(ratio[:2].sum()),
            relative_rms_distance_error=_relative_error(reduced_pairs, full_pairs),
            relative_distance_error_formula="sqrt(sum_{i<j}(δ_ij−d_ij)^2 / sum_{i<j} d_ij^2); d = input, δ = 2D",
            kruskal_stress_1=_relative_error(full_pairs, reduced_pairs),
            kruskal_stress_1_formula="sqrt(sum_{i<j}(δ_ij−d_ij)^2 / sum_{i<j} δ_ij^2)",
            strongest_pair_contractions=contractions,
            loadings=axes2.tolist(),
            points=points,
            supplemental=supplemental,
        ),
        sensitivity=dict(
            unscaled_distance_shape_relative_error=_relative_error(raw * mult, d[tri]),
            unscaled_distance_units_caveat="diagnostic only: native axes may use different units",
            leave_one_airframe_out=loo,
        ),
    )


def compare_distances(a: dict, b: dict) -> dict:
    """Shape perturbation after one rescaling, never aligning display axes."""
    shared = [r for r in CENSUS if r in a["included"] and r in b["included"]]
    if len(shared) < 3 or any(block["status"] != "fit" for block in (a, b)):
        return dict(shared_airframes=shared, status="fewer than three shared fitted rows")
    selectors = [np.array([c["included"].index(r) for r in shared]) for c in (a, b)]
    upper = np.triu_indices(len(shared), 1)
    da, db = [
        np.asarray(c["mds"]["distances"])[np.ix_(idx, idx)][upper]
        for c, idx in zip((a, b), selectors, strict=True)
    ]
    result: dict[str, Any] = dict(
        shared_airframes=shared,
        pair_count=len(da),
        method="shared fitted-rig pairs; compare full standardized distances, not 2D positions",
    )
    if np.dot(db, db) > 0 and np.linalg.norm(da) > 0:
        s = float(np.dot(da, db) / np.dot(db, db))
        result.update(
            distance_shape_relative_error=_relative_error(db * s, da), alt_to_base_scale=s
        )
    if da.std() > 0 and db.std() > 0:
        result["distance_pearson_r"] = float(np.corrcoef(da, db)[0, 1])
    return result


def style_document() -> dict:
    return dict(
        schema="stationary-calibration-parameter-atlas/1",
        airframes=[
            dict(id=k, label=label, color=color, marker=MARKERS[k], in_census=k in CENSUS)
            for k, (label, color) in LABELS.items()
        ],
        helmert_gauge=dict(
            formula="Zero-based H[i,j]: (1/√((i+1)(i+2))) if j≤i; −(i+1)/√((i+1)(i+2)) for j=i+1; 0 otherwise.",
            positive_power_inverse="After inverse standardization, Hᵀc gives zero-mean log-power dB. Convert with 10^(dB/10) for relative power only.",
            caution="The inverse does not undo earlier microphone/source/context pooling or restore arbitrary recorder gain.",
        ),
        notes=[
            "Each panel is a different native parameter block; distances and axes are not cross-family scores.",
            "Digital full-scale gains are not calibrated SPL; per-mic frequency-independent gain is removed from shape contrasts.",
            "Geometry, capsule and direction, recorder, distance, room, background and operating speed may affect fitted coordinates. No shared microphone setup is assumed.",
            "Each Gaussian is descriptive empirical shrinkage, not a validated drone population prior, and does not estimate fit uncertainty.",
            "When only two evidenced airframes exist, a rank-one descriptive fit is retained in JSON, never presented as a comparative 2D map.",
            "Marked AGH motor 4 is a supplemental within-airframe arrangement, never an eleventh airframe or a Gaussian/MDS fit row.",
        ],
    )


def render(
    path: Path, blocks: list[dict], *, headline: str, note: str = "", plate: bool = False
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    active = [b for b in blocks if b["status"] == "fit"]
    if not active:
        return
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "stationary-parameter-atlas",
        }
    )

    def percentage(fraction: float) -> str:
        return "<1%" if 0.0 < fraction < 0.01 else f"{fraction:.0%}"

    if plate and len(active) not in (2, 3):
        raise ValueError("paper/slide plates require two or three evidenced panels")
    columns = 2 if len(active) in (2, 4) else min(len(active), 3)
    rows = (len(active) + columns - 1) // columns
    size = (8.6, 4.8) if plate else (4.4 * columns, 4.0 * rows + 0.85)
    fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False)
    pts = set()
    for i, (ax, block) in enumerate(zip(axes.flat, active)):
        m = block["mds"]
        ax.set_title(
            f"{chr(97 + i)}   {block['title']}",
            loc="left",
            fontweight="bold",
            pad=21 if plate else 25,
            fontsize=10 if plate else 11,
        )
        subtitle = (
            f"{len(block['included'])}/10 · error {m['relative_rms_distance_error']:.2f} · variance {percentage(m['cumulative_2d_variance'])}"
            if plate
            else f"{len(block['included'])}/10 · distance error {m['relative_rms_distance_error']:.2f} · 2D variance {percentage(m['cumulative_2d_variance'])}"
        )
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color="#4A4A4A")
        for rig, point in m["points"].items():
            color = LABELS[rig][1]
            pts.add(rig)
            ax.scatter(
                point["x"],
                point["y"],
                s=57,
                marker=MARKERS[rig],
                facecolors=color if point["in_fit"] else "none",
                edgecolors="#ffffff" if point["in_fit"] else color,
                zorder=4,
                linewidths=0.9 if point["in_fit"] else 1.6,
            )
        ax.axhline(0, linewidth=0.7, color="#9D9D9D", zorder=1)
        ax.axvline(0, linewidth=0.7, color="#9D9D9D", zorder=1)
        ax.grid(True, color="#E5E5E5", linewidth=0.55)
        ax.set_axisbelow(True)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel(f"MDS 1  ({percentage(m['axis_variance_fraction'][0])})", labelpad=2)
        ax.set_ylabel(f"MDS 2  ({percentage(m['axis_variance_fraction'][1])})", labelpad=2)
        ax.margins(0.16)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    for ax in axes.flat[len(active) :]:
        ax.set_axis_off()
    legend = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=MARKERS[rig],
            markersize=7,
            markeredgecolor=color if rig == SUPPLEMENT else "white",
            markerfacecolor="none" if rig == SUPPLEMENT else color,
            label=label + (" (not in fit)" if rig == SUPPLEMENT else ""),
        )
        for rig, (label, color) in LABELS.items()
        if rig in pts
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.112 if plate else 0.065 if rows == 1 else 0.04),
        ncol=min(6, max(3, 2 * columns)),
        frameon=False,
        fontsize=9,
        handletextpad=0.4,
        columnspacing=1.25,
    )
    disclosure = (
        "Independent axes in standardized distance units. Fit count / 10. Error and variance refer to the 2D map."
        if plate
        else "Separate axes in standardized distance units. Gain normalization does not remove geometry or speed effects."
    )
    fig.text(
        0.5,
        0.064 if plate else 0.032 if rows == 1 else 0.022,
        disclosure,
        ha="center",
        fontsize=8.0,
        color="#505050",
    )
    if note:
        fig.text(0.5, 0.023 if plate else 0.010, note, ha="center", fontsize=8.0, color="#505050")
    fig.suptitle(headline, x=0.075, ha="left", y=0.975, fontsize=14, weight="bold")
    fig.subplots_adjust(
        left=0.095 if plate else 0.09,
        right=0.978 if plate else 0.985,
        bottom=0.32 if plate else 0.29 if rows == 1 else 0.17,
        top=0.80 if plate else 0.81 if rows == 1 else 0.88,
        hspace=0.53,
        wspace=0.39 if plate else 0.36,
    )
    with TemporaryDirectory(dir=path.parent) as tmp:
        for ext in ("pdf", "svg", "png"):
            dest = path.with_suffix(f".{ext}")
            tags: dict[str, str | None] = {"Title": headline}
            if ext == "pdf":
                tags.update(CreationDate=None, ModDate=None)
            elif ext == "svg":
                tags.update(Date=None)
            stage = Path(tmp) / dest.name
            fig.savefig(stage, dpi=225, metadata=tags)
            stage.replace(dest)
    plt.close(fig)


# v4: native v4 calibration coordinates.
EDGES_HZ = (125, 250, 500, 1000, 2000, 3200)
INNER_EDGES_HZ = (250, 500, 1000, 2000, 3000)
BPF_MULTIPLES = (1, 2, 4)


def _read(path: Path) -> tuple[dict, str]:
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def _matched_settings(record: dict) -> dict[str, list[float]]:
    by_setting = {}
    for b in record["train_blocks"]:
        by_setting.setdefault(str(b["setting"]), []).append(b["mean_speed_rps"])
    return {k: np.median(v, axis=0).tolist() for k, v in by_setting.items()}


def _floor_coords(
    par: V4Params, rates: np.ndarray, f: np.ndarray, edges: tuple[int, ...]
) -> np.ndarray:
    from data_processing.noise_model.v4 import FLOOR_RULE_SUM

    # Reconstruct the fitted moving floor only. The static-share multiplier
    # and wind are not shared identifiable coordinates. Analytic law, no FFT,
    # auralization, random draw, periodogram, or observed PSD.
    s = par.speed(rates)
    transfer = 10.0 ** (par.mic.db(f) / 10.0)
    if par.floor.rule == FLOOR_RULE_SUM:
        floor = np.einsum("rmf,rf->mf", transfer, par.floor.rotor_psd(f, s))
    else:
        floor = 10.0 ** (par.mic.array_db(f) / 10.0) * par.floor.mean_speed_psd(f, s)
    return contrast(10.0 * np.log10(floor), edges)


def _line_coords(par: V4Params, rates: np.ndarray, orders: np.ndarray) -> np.ndarray:
    line = par.line_power(par.speed(rates))[0][:, orders - 1]
    # Observed total aerodynamic line power per mic, integrated analytically
    # over the zero-lag line family. Sum physical rotor powers before forming
    # ratios. No unstable phase references or raw hidden rotor coordinates.
    eq = np.stack([par.mic.db(orders * rps)[r] for r, rps in enumerate(rates)])
    levels = 10.0 * np.log10((line[:, None, :] * 10.0 ** (eq / 10.0)).sum(axis=0))
    return np.median(levels @ helmert(len(orders)).T, axis=0)


def extract(
    results: Path, *, edges: tuple[int, ...], matched: Path | None = None
) -> tuple[list[Block], dict]:
    from data_processing.noise_model.v4 import V4Params

    bank = results / "stationary_all/bank"
    catalog, catalog_sha = _read(bank / "catalog.json")
    if set(catalog["rigs"]) != CENSUS.keys() or set(catalog["additional_configurations"]) != {
        SUPPLEMENT
    }:
        raise ValueError("bank does not match the frozen ten-airframe census")
    audit = {}
    floor_rows, floor_omit = {}, {}
    line_rows, line_omit = {}, {}
    speed_rows, speed_omit = {}, {}
    native_rows, native_level_rows, native_omit = {}, {}, {}
    f = band_grid(edges)
    for rid, r in (catalog["rigs"] | catalog["additional_configurations"]).items():
        dregon_matched = matched if rid == "dregon" else None
        replace = dregon_matched is not None
        model_path = dregon_matched if replace else bank / r["payload"]
        payload, sha = _read(model_path)
        if not replace and sha != r["sha256"]:
            raise ValueError(f"released payload changed: {rid}")
        par = V4Params.from_payload(payload)
        audit_path = (
            dregon_matched.with_name("fit_metrics.json")
            if replace
            else results / r["release_sidecars"]["response_and_fit_metrics"] / "fit_metrics.json"
        )
        # Historical DREGON's Fisher evidence is for pedestal dynamics, not
        # the per-source order powers. Do not treat it as a line-level mask.
        historic = rid == "dregon" and not replace
        record, record_sha = (None, None) if historic else _read(audit_path)
        if replace:
            assert record is not None  # replace implies not historic, so record was read
            settings = _matched_settings(record)
        else:
            settings = r["calibration_setting_median_rev_s"]
        rates_by_setting = {k: np.asarray(v) for k, v in settings.items()}
        if not settings or any(
            v.shape != (par.n_rotors,) or not np.isfinite(v).all() or np.min(v) <= 0
            for v in rates_by_setting.values()
        ):
            raise ValueError(f"invalid train setting speeds: {rid}")
        life = payload.get("estimation", {})
        p = payload["params"]
        laws = (
            r["speed_laws"]
            if not replace
            else {
                k: dict(value=v, status=life[s], estimated=str(life[s]).startswith("fitted"))
                for k, v, s in (
                    ("alpha_aero", par.alpha_aero, "alpha_aero"),
                    ("floor_b0", par.floor.b0, "floor_b0"),
                    ("floor_b1", par.floor.b1, "floor_b1"),
                )
            }
        )
        in_band = bool(
            par.band_hz[0] <= edges[0] < edges[-1] <= par.band_hz[1]
            and par.floor.ctrl_hz[0] <= edges[0] < edges[-1] <= par.floor.ctrl_hz[-1]
        )
        if in_band:
            floor_rows[rid] = np.median(
                [_floor_coords(par, rates, f, edges) for rates in rates_by_setting.values()], axis=0
            )
            # Project the native spline coefficients to shared knots before
            # any RPM law, microphone EQ, sidebands or predicted response.
            native_knots_db = 10.0 * np.log10(par.floor.psd(np.asarray(edges, dtype=float)))
            shape = helmert(len(edges)) @ native_knots_db
            native_rows[rid] = shape
            native_level_rows[rid] = np.r_[shape, native_knots_db.mean()]
        else:
            floor_omit[rid] = "outside measured fit band or fitted floor-control span"
            native_omit[rid] = floor_omit[rid]
        orders = par.blades * np.asarray(BPF_MULTIPLES)
        line_sets = [
            k
            for k, rates in rates_by_setting.items()
            if np.min(rates[:, None] * orders[None, :]) >= edges[0]
            and np.max(rates[:, None] * orders[None, :]) <= edges[-1]
        ]
        support = None
        if not historic and orders[-1] <= par.k_max:
            assert record is not None  # not historic, so record was read
            visibility = np.asarray(record["joint"]["line_visibility_by_rotor_order"])
            if visibility.shape != (par.n_rotors, par.k_max):
                raise ValueError(f"visibility and released profile disagree: {rid}")
            support = visibility[:, orders - 1]
        if rid == "nss":
            line_omit[rid] = (
                "structural: one aggregate family, no resolved per-rotor aerodynamic order levels"
            )
        elif support is None:
            line_omit[rid] = (
                "historical fit lacks equivalent line-level evidence mask"
                if historic
                else "selected BPF order outside fitted line model"
            )
        elif not line_sets:
            line_omit[rid] = "no fitted setting with every selected line centre in common band"
        elif not np.all(support > 0):
            line_omit[rid] = (
                "one or more rotor/order cells lack isolated training support; no overlap/prior-only powers included"
            )
        else:
            line_rows[rid] = np.median(
                [_line_coords(par, rates_by_setting[k], orders) for k in line_sets], axis=0
            )
        if all(v["estimated"] for v in laws.values()):
            speed_rows[rid] = np.array([par.alpha_aero, par.floor.b0, par.floor.b1])
        else:
            speed_omit[rid] = "; ".join(
                f"{k}: {v['status']}" for k, v in laws.items() if not v["estimated"]
            )
        obs = payload.get("source", {}).get("fit_supports", [])
        mic_meta_keys = ("publisher_mic_distance_cm", "geometry_basis", "speed_geometry_basis")
        mic_meta = {k: obs[0][k] for k in mic_meta_keys if obs and k in obs[0]}
        audit[rid] = dict(
            fit_payload=str(model_path),
            fit_sha256=sha,
            evidence_path=str(audit_path) if record else None,
            evidence_sha256=record_sha,
            airframe=r["airframe"],
            setting_train_ref_rev_s=settings,
            fit_support_ids=(
                [x.get("id", x["key"]) for x in payload["source"]["fit_supports"]]
                if not historic
                else [x["key"] for x in payload["recordings"]]
                + ["motor_allMotors_70::7–17s (gain/downwash only)"]
            ),
            physical_rotors=r["physical_rotors"],
            modeled_sources=par.n_rotors,
            microphone_count=par.n_mics,
            microphone_ids=payload.get("mics", list(range(par.n_mics))),
            blade_count=par.blades,
            measured_band_hz=list(par.band_hz),
            floor_rule=par.floor.rule,
            floor_status=life.get(
                "floor_spectrum", "joint posterior MAP on isolated motor ladders"
            ),
            scalar_level_omitted_from_shape_blocks=True,
            source_scope=payload.get(
                "qualification",
                "historical isolated-motor ladders + all-on gain/downwash adjustment",
            ),
            microphone_provenance=mic_meta,
            native_floor_level_units="10log10 of native periodogram variance ordinate in digital full scale; not SPL, band RMS, or per-Hz density",
            native_floor_ordinate_to_one_sided_density_db=10.0 * np.log10(2.0 / par.sr),
            optimizer_status=record["joint"]["message"] if record else payload["optimiser"]["stop"],
            native_reference_rps=par.f_ref_rev_s,
            line_selected_shaft_orders=orders.tolist(),
            line_at_band_settings=line_sets,
            line_evidence_by_source_order=support.tolist() if support is not None else None,
            line_evidence_codes={
                "0": "no isolated level evidence",
                "1": "isolated in one setting",
                "2": "isolated in multiple settings",
            },
            speed_laws={
                k: dict(value=v["value"] if v["estimated"] else None, status=v["status"])
                for k, v in laws.items()
            },
            excluded_parameters=dict(
                static_rel="not independently identified across all rigs; omitted even from floor shape evaluation",
                wind="structurally unavailable except historical DREGON; not used even where fitted",
                phase_and_amplitude_pedestals="mix of held priors, conditional dynamics and non-equivalent evidence across rigs",
                shaft="held slopes or conditional width and non-equivalent laws; no common evidence",
                electric_family="separate coincident/geared family only on historical DREGON and Maverick; never projected into blade-pass profile",
                pair_eq="used to obtain gain-robust received power; not a common mic geometry coordinate",
                floor_shape_z="whitened spline gauge and nonidentical knot grids; evaluate the physical log-floor law instead",
            ),
            fit_limitations=(
                [
                    "Matched single all-on 7–17 s support, no isolated-motor ladders.",
                    "No separate wind/downwash fit; static relative share held, and broadband may include unresolved ambient.",
                ]
                if replace
                else r["limitations"]
            ),
            n_fitted_settings=len(settings),
            historical_dregon_asymmetric=historic,
            matched_dregon_replace=replace,
            fixed_dynamics=life.get("phase_variance", p["pedestal"].get("held_by_evidence")),
        )
    floor_band_text = "–".join(str(x) for x in (edges[0], edges[-1]))
    floor_cols = tuple(f"floor_log_power_helmert_{i + 1}_db" for i in range(len(edges) - 2))
    native_cols = tuple(f"native_log_floor_knot_helmert_{i + 1}_db" for i in range(len(edges) - 1))
    line_cols = ("BPF_1_vs_2_log_power_helmert_db", "BPF_1_and_2_vs_4_log_power_helmert_db")
    return [
        Block(
            "v4_native_floor",
            "v4 · native floor spline",
            f"Reference log-floor coefficients projected on shared {floor_band_text} Hz knots, before RPM scaling, EQ or renders. Remove the scalar gain by c = H·log_floor_db; Hᵀc reconstructs zero-mean selected knot ordinates. For standardized z use Hᵀ(mean + mle_sd ⊙ z). This is a projection, not inversion to the complete original spline or a measurement at a common observed speed.",
            native_cols,
            native_rows,
            native_omit,
        ),
        Block(
            "v4_floor",
            "v4 · moving-floor shape",
            f"Analytic v4 moving-floor law at each rig's own observed train setting speeds. Per-mic log-band means on equal-weight log-frequency bands in {floor_band_text} Hz; remove common level before mic median, rotate to Helmert contrasts, then median settings. No explicit wind or static term is added; the fitted continuum can still include unresolved ambient power. NSS has one effective aggregate floor, not four per-rotor measurements.",
            floor_cols,
            floor_rows,
            floor_omit,
        ),
        Block(
            "v4_harmonic",
            "v4 · BPF profile",
            "Fixed blade-pass multiples 1, 2 and 4 (true blade count × index in shaft orders). Every selected source/order cell has isolated train evidence pooled across settings, not necessarily in every setting. Compare summed fitted received shaft-synchronous powers in the v4 aero family, not independently separated aerodynamic power. Use median mic and in-band train settings with the shared fitted law, no out-of-training RPM probes. Order 3 is not independently visible in every relevant 3DR IRIS and KU Leuven row.",
            line_cols,
            line_rows,
            line_omit,
        ),
        Block(
            "v4_power",
            "v4 · fitted speed laws",
            "Three native power-law exponents: line power alpha, floor b0 at 2 kHz, and floor b1 per octave. Only complete independently calibrated rows. F330 alpha is an aggregate received-tone contrast, not a separately identified per-order law. Speed spans, thermal state and geometry confound all exponents.",
            (
                "aero_power_exponent",
                "floor_exponent_at_2kHz",
                "floor_exponent_derivative_per_octave",
            ),
            speed_rows,
            speed_omit,
        ),
        Block(
            "v4_native_floor_with_level",
            "v4 · native spline with level",
            "Sensitivity only: restore the mean of log native periodogram variance ordinates at selected knots. Not SPL, band RMS or one-sided density per Hz; the latter applies 10·log10(2/Fs) to these native dB values. Placement, distance, gain and source-count gauge confound comparison, especially NSS's aggregate versus per-source floor laws.",
            (*native_cols, "reference_floor_knot_mean_native_periodogram_db"),
            native_level_rows,
            native_omit,
        ),
    ], dict(
        catalog=str(bank / "catalog.json"),
        catalog_sha256=catalog_sha,
        common_band_hz=[edges[0], edges[-1]],
        floor_edges_hz=list(edges),
        floor_logband_helmert=helmert(len(edges) - 1).tolist(),
        native_floor_knots_hz=list(edges),
        native_floor_knot_helmert=helmert(len(edges)).tolist(),
        bpf_multiples=list(BPF_MULTIPLES),
        bpf_helmert=helmert(len(BPF_MULTIPLES)).tolist(),
        rigs=audit,
    )


# baselines: baseline parameter atlases from portable fit receipts.
YANG = ("yang2025", "yang2025_phase")
LEE = ("lee2026_gp", "lee2026_gp_colored")
EONE = "doerfler2026_eone"
PTR = "doerfler2026_ptr"
HPN = "doerfler2026_hpn"
PIANO = "renault2023_piano"
METHODS = (*YANG, *LEE, EONE, PTR, HPN, PIANO)
NAMES = {
    YANG[0]: "Yang",
    YANG[1]: "Yang phase-carry",
    LEE[0]: "Lee GP · white",
    LEE[1]: "Lee GP · coloured",
    EONE: "EONE",
    PTR: "PTR",
    HPN: "HPN",
    PIANO: "DDSP-Piano",
}
F = band_grid(EDGES_HZ)
COMMON_BAND_HZ = (EDGES_HZ[0], EDGES_HZ[-1])
LEARNED_SHAPE_COLS = tuple(f"band_helmert_{i + 1}_db" for i in range(len(EDGES_HZ) - 2))
EQ_KNOTS_HZ = np.array([125, 250, 500, 1000, 2000, 3150])
EQ_SHAPE_COLS = tuple(f"native_eq_knot_helmert_{i + 1}_db" for i in range(EQ_KNOTS_HZ.size - 1))
BPF_COLS = ("BPF_1_vs_2_log_power_helmert_db", "BPF_1_and_2_vs_4_log_power_helmert_db")

HPN_COMPONENT_MIN_POWER = 1e-3
EONE_MOMENT_KEYS = {
    "knot_training_second_moment",
    "knot_training_frame_count",
    "knot_bpf125_3200_second_moment",
    "knot_bpf125_3200_frame_count",
}
EXCLUSION = {
    PTR: "Eight native engine firing slots are not independently measured rotor sources. Their neural gains multiply ordered, shaped pulses and interfere before the observed sum; noise terms have further pulse/filter mixing. RPM and torque are supplied/fixed, and hidden units admit latent reparameterizations. No uniquely anchored rotor excitation or receiver coefficient shared by these fits.",
    PIANO: "Native frequency tuning is learned, not fixed. The bass inharmonicity modifier is a product of a shared weight and an environment embedding, with exact reciprocal scale freedom; detuner affine biases and environment shifts can trade at a stationary pitch. Effective resonance shifts are observable only where both substrings and relevant partials have independent evidence, not established by this pooled amplitude/reverb fit. Flexible environment IRs trade receive colour with excitation. No Gaussian of raw tuning weights, reverb embeddings or emitted sound.",
}
PINNED_HEAD_SOURCE = {
    PTR: "https://github.com/rdoerfler/ptr-model/tree/9eed6b0d26e1d65cb6b892a125215dca32c97a37/src/models",
    HPN: "https://github.com/rdoerfler/ptr-model/tree/9eed6b0d26e1d65cb6b892a125215dca32c97a37/src/models",
    PIANO: "https://github.com/lrenault/ddsp-piano/blob/e868b7ccd3fe31b39132048a72561d7fcf1b465f/ddsp_piano/modules/sub_modules.py",
}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _strict_range(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> bool:
    return min(a) <= min(b) < max(b) <= max(a)


def _training_band(meta: dict, fallback: dict) -> tuple[float, float]:
    if "band_hz_by_support" in meta:
        bands = list(meta["band_hz_by_support"].values())
        return max(float(b[0]) for b in bands), min(float(b[1]) for b in bands)
    for name in ("band_hz", "analysis_band_hz", "fit_band_hz", "native_band_hz"):
        if name in meta:
            return cast(tuple[float, float], tuple(float(v) for v in meta[name]))
    # Corpus measurement ceiling from released v4 train-band metadata, not
    # the 16-kHz render rate. Intersect with baseline-native EQ/filter support.
    return tuple(fallback["measured_band_hz"])


def _report(record: dict) -> dict:
    for key in ("fit_report", "native_report", "report", "calibration", "native"):
        if isinstance(record.get(key), dict):
            return record[key]
    return record


def _receipt(directory: Path) -> Path | None:
    for name in ("fit_receipt.json", "fit.json"):
        path = directory / name
        if path.is_file():
            return path
    return None


def _load(
    method: str, directory: Path, fallback: dict, expected_manifest: str | None
) -> tuple[dict, dict, dict, dict]:
    receipt = _receipt(directory)
    if receipt is None:
        return {}, {}, {}, dict(status="missing", reason="no native fit receipt materialized")
    record = _read_json(receipt)
    status = record.get("status")
    manifest_sha = record.get("staged_manifest_sha256") or record.get("manifest_sha256")
    record_info = dict(
        receipt=str(receipt),
        receipt_sha256=_sha(receipt),
        status=status,
        method=method,
        reason=record.get("reason"),
        manifest_sha256=manifest_sha,
        fit_sha256=record.get("state_sha256")
        or record.get("fit_state_sha256")
        or record.get("fit_sha256"),
        native_checkpoint_sha256=record.get("native_checkpoint_sha256"),
    )
    if (
        record.get("method") != method
        or record.get("rig") != directory.name
        or status not in ("trained", "completed", "inapplicable")
    ):
        return (
            record,
            {},
            {},
            record_info
            | dict(
                status="missing",
                reason="receipt identity or completion state does not match its fit directory",
            ),
        )
    if expected_manifest and manifest_sha != expected_manifest:
        return (
            record,
            {},
            {},
            record_info
            | dict(
                status="missing",
                reason="fit receipt is not for the current matched DREGON manifest",
            ),
        )
    if method in (EONE, PTR, HPN):
        record_info["native_fit_exposure"] = dict(
            runtime=record.get("native_runtime"),
            framing=record.get("framing"),
            epoch_budget=record.get("epochs"),
            optimizer_updates=record.get("optimizer_updates"),
            planned_gain_grid=record.get("gain_grid"),
            train_supports=[
                {
                    k: s.get(k)
                    for k in (
                        "id",
                        "setting",
                        "n_samples",
                        "used_samples",
                        "exposure_samples",
                        "status",
                        "reason",
                    )
                }
                for s in record.get("training_supports", [])
            ],
        )
    if status == "inapplicable":
        return record, {}, {}, record_info
    if method in EXCLUSION:
        return record, {}, {}, record_info
    m, a = directory / "geometry.json", directory / "geometry.npz"
    if not m.is_file() or not a.is_file():
        return (
            record,
            {},
            {},
            record_info
            | dict(status="missing", reason="native fit receipt has no complete portable geometry"),
        )
    meta = _read_json(m)
    geom_sha, meta_sha = _sha(a), _sha(m)
    if method in (EONE, HPN):
        expected = record.get("geometry_sha256")
        if expected != {"geometry.json": meta_sha, "geometry.npz": geom_sha} or any(
            meta.get(k) != record.get(k)
            for k in ("method", "rig", "manifest_sha256", "state_sha256")
        ):
            return (
                record,
                {},
                {},
                record_info
                | dict(
                    status="missing",
                    reason="engine geometry not yet bound to this verified fit receipt",
                ),
            )
    elif meta.get("geometry_npz_sha256") != geom_sha or any(
        meta.get(k) != record.get(k)
        for k in ("method", "rig", "fit_state_sha256", "staged_manifest_sha256")
    ):
        return (
            record,
            {},
            {},
            record_info
            | dict(status="missing", reason="classical geometry digest or fit binding mismatch"),
        )
    with np.load(a, allow_pickle=False) as arrays:
        vals = {key: arrays[key] for key in arrays if key not in ("train_x", "train_y")}
    record_info.update(
        status="available",
        native_measured_band_hz=_training_band(meta, fallback),
        geometry=str(a),
        geometry_sha256=geom_sha,
        geometry_metadata_sha256=meta_sha,
        blade_count=meta.get("blades", fallback["blade_count"]),
        n_track_rows=meta.get("n_tracks", fallback["modeled_sources"]),
        microphone_count=fallback["microphone_count"],
    )
    if method in LEE:
        probe_receipt = directory / "atlas_probe.json"
        probe_data = directory / "atlas_probe.npz"
        if probe_receipt.is_file():
            probe_meta = _read_json(probe_receipt)
            record_info["lee_portable_probe_receipt_sha256"] = _sha(probe_receipt)
            binding = dict(
                fit_state_sha256=record_info["fit_sha256"],
                fit_receipt_sha256=record_info["receipt_sha256"],
                staged_manifest_sha256=manifest_sha,
                method=method,
                rig=directory.name,
                orders=list(BPF_MULTIPLES),
                common_band_hz=list(COMMON_BAND_HZ),
            )
            if any(probe_meta.get(k) != v for k, v in binding.items()):
                record_info["lee_probe_pending"] = (
                    "supplemental Lee probe not bound to current fit, supports, and declared band/order set"
                )
            elif probe_meta.get("atlas_probe_frame") is None:
                record_info["lee_probe_excluded"] = (
                    probe_meta.get("reason") or "no in-band full-rank fitted frame"
                )
            elif not probe_data.is_file() or probe_meta.get("atlas_probe_npz_sha256") != _sha(
                probe_data
            ):
                record_info["lee_probe_pending"] = (
                    "missing or mismatched supplemental native probe archive"
                )
            else:
                with np.load(probe_data, allow_pickle=False) as z:
                    vals.update(probe_coeffs=z["atlas_probe_coeffs"], probe_x=z["atlas_probe_x"])
                meta["probe_frame"] = probe_meta["atlas_probe_frame"]
                record_info["lee_portable_probe_npz_sha256"] = probe_meta["atlas_probe_npz_sha256"]
        else:
            record_info["lee_probe_pending"] = (
                "no checkpoint-bound supplemental in-band Lee probe receipt"
            )
    return record, meta, vals, record_info


def _eq_data(vals: dict, field: str) -> np.ndarray:
    axis = vals["eq_centres_hz"]
    idx = np.searchsorted(axis, EQ_KNOTS_HZ)
    if np.any(idx >= len(axis)) or not np.array_equal(axis[idx], EQ_KNOTS_HZ):
        raise ValueError("native EQ is missing a selected common knot; no interpolation")
    return vals[field][:, idx]


def _segment_spread(record: dict, vals: dict, bank: dict) -> tuple[float, int]:
    # The emitted segment ledger or actual selected frame grid is preferred
    # to a span from unused samples in a nominal manifest.
    segment = None
    if record.get("calibration_segments"):
        segment = [np.mean(item["mean_rpm"]) for item in record["calibration_segments"]]
    elif "bb_rps_grid" in vals:
        segment = 60.0 * vals["bb_rps_grid"]
    settings = bank["setting_train_ref_rev_s"]
    if segment is None and "train_mean_rpm" in vals:
        segment = np.asarray(vals["train_mean_rpm"]).mean(axis=-1)
    if segment is None:
        return 1.0, len(settings)
    segment = np.asarray(segment)
    if segment.size < 2 or not np.isfinite(segment).all() or segment.min() <= 0:
        return 1.0, len(settings)
    return float(segment.max() / segment.min()), len(settings)


def _line_gate(rid: str, bank: dict) -> str | None:
    if rid == "nss":
        return "structural: aggregate BPF track, not independently resolved physical sources"
    visible = bank["line_evidence_by_source_order"]
    if visible is None or not np.all(np.asarray(visible) > 0):
        return "fixed BPF order set lacks independent isolated train evidence in at least one source row"
    return None


def _lee_harmonic(vals: dict, info: dict) -> tuple[np.ndarray | None, str | None]:
    if "probe_coeffs" not in vals or "probe_x" not in vals:
        return None, "no verified native posterior coefficient probe in portable fit"
    coeff = np.asarray(vals["probe_coeffs"])
    r, b = int(info["n_track_rows"]), int(info["blade_count"])
    h = (coeff.shape[-1] - 1) // (2 * r)
    if h < max(BPF_MULTIPLES):
        return None, "native harmonic order count does not cover fixed blade-pass multiples"
    rates = np.asarray(vals["probe_x"])[..., -r:]
    if not np.all(
        (rates[..., None] * (b * np.asarray(BPF_MULTIPLES)) >= COMMON_BAND_HZ[0])
        & (rates[..., None] * (b * np.asarray(BPF_MULTIPLES)) <= COMMON_BAND_HZ[1])
    ):
        return None, "trained posterior probe contains a selected order outside the common band"
    power = (coeff[..., 1:].reshape(coeff.shape[:-1] + (r, h, 2)) ** 2).sum(axis=-1) / 2
    summed = power[..., np.asarray(BPF_MULTIPLES) - 1].sum(axis=-2)
    if np.any(summed <= 0):
        return None, "zero selected posterior line power"
    mic = np.median(10 * np.log10(summed) @ helmert(len(BPF_MULTIPLES)).T, axis=-2)
    return np.median(mic.reshape(-1, mic.shape[-1]), axis=0), None


def _eone_coordinates(vals: dict, info: dict) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Exact training-frame moments of native piecewise-linear gain weights."""
    train_cov = vals["knot_training_second_moment"]
    train_n = vals["knot_training_frame_count"]
    bpf_cov = vals["knot_bpf125_3200_second_moment"]
    bpf_n = vals["knot_bpf125_3200_frame_count"]
    knot = vals["knot_rps"]
    freq = vals["band_center_hz"]
    support = (freq >= COMMON_BAND_HZ[0]) & (freq <= COMMON_BAND_HZ[1])
    if np.count_nonzero(support) < 3:
        raise ValueError(
            "EONE native noise-band centres do not cover enough common-band shape coordinates"
        )
    horders = vals["shaft_order"]
    order = int(info["blade_count"]) * np.asarray(BPF_MULTIPLES)
    oid = np.searchsorted(horders, order)
    if np.any(oid >= len(horders)) or not np.array_equal(horders[oid], order):
        raise ValueError("EONE native harmonics unexpectedly omit the fixed low BPF orders")
    r = info["n_track_rows"]
    k = len(knot)
    for q, n in ((train_cov, train_n), (bpf_cov, bpf_n)):
        if (
            q.shape != (r, k, k)
            or n.shape != (r,)
            or np.min(q) < 0
            or np.min(n) < 0
            or not np.allclose(q.sum(axis=(1, 2)), n, rtol=1e-5)
            or not np.allclose(q, q.transpose(0, 2, 1), rtol=1e-5)
        ):
            raise ValueError("malformed EONE native mask moments")
    if np.any(train_n <= 0) or np.any(bpf_n > train_n):
        raise ValueError("EONE native frame-count evidence is inconsistent")
    if not np.allclose(train_cov.sum(axis=-1), vals["knot_training_weight"], rtol=1e-5, atol=1e-4):
        raise ValueError("EONE second-moment marginals disagree with native fit coverage")
    # For a curve vector a and frame interpolation weights w, E[(a·w)^2]
    # is aᵀG a, with G the mean of w wᵀ. Nothing from unvisited knots enters.
    noise = vals["noise_band_rms"][:, :, support, :].astype(float)
    noise_sum = np.einsum(
        "mrbi,rij,mrbj,r->mb", noise, train_cov, noise, 1 / train_n, optimize=True
    )
    harmonic_sum = None
    if np.all(bpf_n > 0):
        peak = vals["harmonic_peak"][:, :, oid, :].astype(float)
        harmonic_sum = 0.5 * np.einsum(
            "mrbi,rij,mrbj,r->mb", peak, bpf_cov, peak, 1 / bpf_n, optimize=True
        )
    if np.any(noise_sum <= 0):
        raise ValueError("nonpositive fitted EONE band-power contrast")
    noise = np.median(10 * np.log10(noise_sum) @ helmert(noise_sum.shape[1]).T, axis=0)
    harmonic = (
        np.median(10 * np.log10(harmonic_sum) @ helmert(len(order)).T, axis=0)
        if harmonic_sum is not None and np.all(harmonic_sum > 0)
        else None
    )
    return (
        noise,
        harmonic,
        dict(
            noise_band_centres_hz=freq[support].tolist(),
            n_native_train_frames=train_n.tolist(),
            n_bpf_admissible_train_frames=bpf_n.tolist(),
            fraction_bpf_admissible_train_frames=(bpf_n / train_n).tolist(),
            native_mask_quadrature="explicit training-frame second moments, no sampled RPM surrogate or extrapolation",
        ),
    )


def _hpn_harmonic(vals: dict, info: dict) -> tuple[np.ndarray | None, str | None, dict]:
    """Covary HPN's condition-fixed cosine controls, not its latent weights."""
    nominal = int(info["blade_count"]) * np.asarray(BPF_MULTIPLES)
    idx = nominal - 1
    rates = vals["probe_rps"]
    frame_counts = vals["probe_native_frame_count"]
    gains, orders = vals["excitation_harmonic_gain"], vals["harmonic_shaft_order"]
    groups = []
    track_evidence = []
    for r, (probes, coverage) in enumerate(zip(rates, frame_counts, strict=True)):
        chosen = np.flatnonzero(coverage > 0)
        if not chosen.size:
            return None, f"track {r} has no native observed train-frame speed probe", {}
        g, f = gains[:, r, chosen, :], orders[:, r, chosen, :] * probes[chosen][None, :, None]
        inside = (f >= COMMON_BAND_HZ[0]) & (f <= COMMON_BAND_HZ[1])
        valid = np.all(inside[..., idx], axis=(0, 2))
        if not valid.any():
            return (
                None,
                f"track {r} has no occupied probe covering all displaced BPF slots in band",
                {},
            )
        w = coverage[chosen][valid].astype(float)
        track_evidence.append(
            dict(
                used_probe_rps=probes[chosen][valid].tolist(),
                represented_native_frame_count=int(w.sum()),
            )
        )
        w /= w.sum()
        total = (np.where(inside[:, valid], 0.5 * g[:, valid] ** 2, 0) * w[None, :, None]).sum(
            axis=1
        )
        groups.append((total[..., idx], total.sum(axis=-1)))
    selected, total = [np.sum(x, axis=0) for x in zip(*groups, strict=True)]
    active_fraction = np.median(selected / total[:, None], axis=0)
    detail = dict(
        nominal_shaft_order=nominal.tolist(),
        min_selected_power_fraction=HPN_COMPONENT_MIN_POWER,
        selected_median_power_fraction=active_fraction.tolist(),
        track_evidence=track_evidence,
        conditioning="native half-second held-speed head probes at actual training-frame rates, one representative from each of up to five largest occupied 1-RPS bins; weight by native frame count in each eligible bin",
    )
    if np.any(active_fraction < HPN_COMPONENT_MIN_POWER) or np.any(selected <= 0):
        return None, "conditional native HPN selected slot below active-power gate", detail
    row = np.median(10 * np.log10(selected) @ helmert(len(idx)).T, axis=0)
    return row, None, detail


def build_families(fits: Path, v4: dict, dregon_manifest_sha: str | None) -> dict:
    blocks = {method: {} for method in METHODS}
    evidence = {method: {} for method in METHODS}
    original = v4["evidence"]["rigs"]
    matched = v4["sensitivities"]["replace_historical_dregon_with_matched"].get("evidence")
    v4_train = original | ({"dregon": matched} if matched else {})
    # Naming, display description, columns. Multiple eligible blocks per
    # native fit, never copied as independent drones or pseudo-fits.
    specs = {}

    def add(method, kind, rid, row=None, reason=None, *, cols, caption, description):
        specs.setdefault((method, kind), (cols, caption, description))
        slot = blocks[method].setdefault(kind, ({}, {}))
        if row is None:
            slot[1][rid] = reason
        else:
            slot[0][rid] = np.asarray(row, dtype=float)

    for method in METHODS:
        for rid in (*CENSUS, SUPPLEMENT):
            bank = v4_train[rid]
            record, meta, vals, info = _load(
                method, fits / method / rid, bank, dregon_manifest_sha if rid == "dregon" else None
            )
            evidence[method][rid] = info
            if method in EXCLUSION:
                continue
            available = bool(vals)
            freason = None if available else info.get("reason", "unavailable")
            if available and not _strict_range(info["native_measured_band_hz"], COMMON_BAND_HZ):
                freason = "fixed 125–3200 Hz band not present in the measured training support"
                available = False
            report = _report(record)
            if method in YANG:
                row = None
                controls = None
                if available:
                    try:
                        row = np.median(
                            _eq_data(vals, "offset_db") @ helmert(EQ_KNOTS_HZ.size).T, axis=0
                        )
                    except ValueError as e:
                        freason = str(e)
                    if row is not None:
                        candidates = sorted(
                            report["calibration_candidates"], key=lambda c: c["calibration_lsd_db"]
                        )
                        ratio = float(candidates[0]["white_ratio"])
                        mod = float(vals["modulation_range_hz"])
                        controls = np.r_[row, mod, 20 * np.log10(ratio)]
                        info.update(
                            reference_rps=float(vals["reference_rps"]),
                            modulation_range_hz=mod,
                            white_ratio=ratio,
                            phase_carry=bool(vals["phase_carry"]),
                            selection_margin_db=candidates[1]["calibration_lsd_db"]
                            - candidates[0]["calibration_lsd_db"],
                        )
                add(
                    method,
                    "eq",
                    rid,
                    row,
                    freason,
                    cols=EQ_SHAPE_COLS,
                    caption=f"{NAMES[method]} · EQ shape",
                    description="Native fitted EQ intercept at six fixed measured knots (125–3150 Hz) at its training reference speed. Median of per-mic orthonormal Helmert contrasts; Hᵀ recovers the selected pooled knots in the zero-mean gauge. Fixed pulse width, fixed low-pass and fixed phase mode are not sampled coordinates.",
                )
                add(
                    method,
                    "eq_controls",
                    rid,
                    controls,
                    freason,
                    cols=(*EQ_SHAPE_COLS, "selected_modulation_hz", "white_to_pulse_scale_db"),
                    caption=f"{NAMES[method]} · EQ and source grid",
                    description="Sensitivity extending EQ shape by the train-selected native micromodulation range and white gain. Discrete candidate selections, not smooth physically identified rotor properties; Gaussian is only a descriptive approximation.",
                )
                row = None
                reason = freason
                if available:
                    ratio, settings = _segment_spread(record, vals, bank)
                    candidate_ranks = {
                        v["eq_design_rank"] for v in report.get("calibration_candidates", [])
                    }
                    rank_ok = 2 in candidate_ranks
                    info.update(
                        train_segment_rps_ratio=ratio,
                        independent_nominal_train_settings=settings,
                        native_slope_rank_supported=rank_ok,
                    )
                    info["reference_rps"] = float(vals["reference_rps"])
                    if not rank_ok or settings < 2 or ratio < 1.10:
                        reason = "speed derivative not independently supported (native rank, two nominal settings, >=10% training speed span required)"
                    else:
                        try:
                            slopes = (
                                _eq_data(vals, "slope_db_per_rpm")
                                * float(vals["reference_rps"])
                                * (60 * np.log(2))
                            )
                            # Unlike an offset, a global speed sensitivity is
                            # not altered by a per-mic constant intercept.
                            mean = np.median(slopes.mean(axis=-1))
                            row = np.r_[
                                mean, np.median(slopes @ helmert(EQ_KNOTS_HZ.size).T, axis=0)
                            ]
                        except ValueError as e:
                            reason = str(e)
                add(
                    method,
                    "speed_eq",
                    rid,
                    row,
                    reason,
                    cols=("mean_dB_per_log2RPM", *EQ_SHAPE_COLS),
                    caption=f"{NAMES[method]} · speed EQ",
                    description="Native slope at six fixed EQ knots, expressed as dB per doubling tangent at the train reference speed. Hᵀ applied to the pooled contrasts plus the pooled mean inverts on those knots; divide by 60·reference_RPS·ln(2) for native dB/RPM.",
                )
            if method in LEE:
                h, hreason = None, freason
                if available:
                    hreason = _line_gate(rid, bank)
                    if hreason is None:
                        if info.get("lee_probe_pending") or info.get("lee_probe_excluded"):
                            hreason = info.get("lee_probe_pending") or info.get(
                                "lee_probe_excluded"
                            )
                        else:
                            frame_meta = meta["probe_frame"]
                            frame = frame_meta["frame"]
                            probe = next(
                                (x for x in report["extraction"]["frames"] if x["frame"] == frame),
                                None,
                            )
                            full_rank = bool(probe and probe["rank"] == probe["design_columns"])
                            info.update(
                                native_probe=frame_meta,
                                native_probe_full_projection_rank=full_rank,
                                microphone_geometry_role=record.get("geometry_eligibility"),
                            )
                            if full_rank:
                                h, hreason = _lee_harmonic(vals, info)
                            else:
                                hreason = "native GP posterior probe lacks a full-rank direct train projection"
                add(
                    method,
                    "bpf",
                    rid,
                    h,
                    hreason,
                    cols=BPF_COLS,
                    caption="Lee GP · BPF profile",
                    description="Native coefficient-GP posterior at the first selected full-rank calibration frame with every chosen carrier in band, filtered by independent train line support. Sum mean-square sine/cosine powers across sources, take median mic contrasts of fixed BPF 1/2/4. Rotation-invariant for fixed coefficient pairs, not necessarily equivariant to refitting independent GP tasks after rephasing. Some fits use categorical or assumed microphone features; no latent metre-scale geometry. Both modes share one fit.",
                )
                if method == LEE[1]:
                    row, reason = None, freason
                    if available:
                        freq, power = vals["psd_freqs"], vals["psd_shape"]
                        if not _strict_range(freq, COMMON_BAND_HZ):
                            reason = "native residual-filter grid does not cover the common band"
                        else:
                            q = np.stack([np.interp(F, freq, a) for a in power])
                            if np.all(q > 0):
                                row = contrast(10 * np.log10(q), EDGES_HZ)
                            else:
                                reason = "nonpositive in-band fitted residual-filter density"
                    add(
                        method,
                        "filter",
                        rid,
                        row,
                        reason,
                        cols=LEARNED_SHAPE_COLS,
                        caption="Lee GP · residual colour",
                        description="Directly calibrated residual PSD filter in the coloured mode, not a validation or synthesized spectrum. Common-band log-density Helmert contrasts after per-mic gain removal. Residual includes unmodelled structure, not a uniquely separated acoustic floor. White mode does not activate the filter and is not given a zero-valued surrogate.",
                    )
                speed_row = None
                speed_reason = freason
                if available:
                    grid = vals["bb_rps_grid"]
                    sd = vals["bb_sigma"]
                    exposure_ratio, settings = _segment_spread(record, vals, bank)
                    speed_law: dict[str, Any] = dict(
                        train_grid_rps=[float(grid.min()), float(grid.max())],
                        n_unique_grid_points=len(grid),
                        independently_supported=settings >= 2 and exposure_ratio >= 1.10,
                    )
                    info["residual_sd_speed_law"] = speed_law
                    if (
                        len(grid) >= 2
                        and settings >= 2
                        and exposure_ratio >= 1.10
                        and np.all(sd[:, [0, -1]] > 0)
                    ):
                        slope = 20 * np.log10(sd[:, -1] / sd[:, 0]) / np.log2(grid[-1] / grid[0])
                        speed_law["endpoint_log_power_db_per_octave"] = float(np.median(slope))
                        speed_row = np.array([np.median(slope)])
                    else:
                        speed_reason = "fewer than two independent train settings, <10% fitted speed span, or nonpositive residual gain"
                if method == LEE[0]:
                    add(
                        method,
                        "residual_speed",
                        rid,
                        speed_row,
                        speed_reason,
                        cols=("residual_log_power_db_per_octave",),
                        caption="Lee GP · residual gain slope",
                        description="Shared one-dimensional gain-free endpoint log variance contrast of the native residual-variance table, using its actual selected training RPS grid. Require independent settings and >=10% speed span. Not plot-worthy 2D geometry; not a claim the native piecewise interpolant is a power law.",
                    )
            if method == HPN:
                row, reason = None, freason
                if available:
                    reason = _line_gate(rid, bank)
                    if reason is None:
                        if "probe_native_frame_count" not in vals:
                            reason = "bound HPN geometry lacks occupied native-frame RPM probes"
                            info.update(status="missing", reason=reason)
                        else:
                            row, reason, details = _hpn_harmonic(vals, info)
                            info.update(conditional_excitation=details)
                add(
                    method,
                    "excitation",
                    rid,
                    row,
                    reason,
                    cols=BPF_COLS,
                    caption="HPN · conditional excitation",
                    description="Sensitivity on direct post-normalized cosine gains, not neural weights or emitted sound. At occupied native training-frame speed representatives, average phase-invariant gain²/2 of fixed nominal BPF slots with native bin counts, sum source powers, then mic-robust relative contrasts. All selected oscillators must lie in band and contribute appreciable conditional harmonic power, with independent train line support. Slots may drift, and imposing held speed for a half-second probes an HPN-specific controller, not a uniquely measured rotor comb or cross-model-equivalent BPF profile.",
                )
            if method == EONE:
                row, h, hreason = None, None, freason
                if available and not vals.keys() >= EONE_MOMENT_KEYS:
                    info.update(
                        status="missing",
                        reason="bound EONE geometry lacks exact native training interpolation moments",
                    )
                    freason = hreason = info["reason"]
                elif available:
                    row, h, details = _eone_coordinates(vals, info)
                    details["native_parameter_layout"] = dict(
                        shaft_orders=vals["harmonic_peak"].shape[2],
                        noise_bands=vals["noise_band_rms"].shape[2],
                        rpm_knots=len(vals["knot_rps"]),
                        rpm_grid_limits=(60 * vals["knot_rps"][[0, -1]]).tolist(),
                    )
                    info.update(details)
                    hreason = _line_gate(rid, bank)
                    if hreason is not None:
                        h = None
                    elif h is None:
                        hreason = "not every track has supported train exposure at all selected in-band frequencies"
                add(
                    method,
                    "noise",
                    rid,
                    row,
                    freason,
                    cols=(),
                    caption="EONE · noise-band gains",
                    description="Directly fitted RMS controls of native unit-RMS ERB bands with centres in 125–3200 Hz. For each track and band, average squared gain exactly over native training-frame interpolation weights through their second moment; sum track powers, then take mic-median log-power contrasts. Hᵀ recovers pooled dB in the zero-mean gauge. NSS uses the trained terminal knot, not an interior speed law. Single-setting knots are not individually identified. These are gain coordinates, not output PSD.",
                )
                add(
                    method,
                    "bpf",
                    rid,
                    h,
                    hreason,
                    cols=BPF_COLS,
                    caption="EONE · BPF profile",
                    description="Direct fitted peak cosines at blade-pass multiples 1/2/4. Average half the squared gains over exact native training-frame weights, restricted to frames where all selected BPF carriers are in 125–3200 Hz for that track. Sum track powers and use Helmert contrasts with median microphones. Independent training line evidence gates inclusion; it does not guarantee unique EONE decomposition of overlapping harmonics.",
                )
    families = {}
    for method in METHODS:
        if method in EXCLUSION:
            families[method] = dict(
                title=NAMES[method],
                status="parameters not comparable",
                reason=EXCLUSION[method],
                architecture_source=PINNED_HEAD_SOURCE[method],
                evidence=evidence[method],
                blocks=[],
            )
            continue
        out = []
        for kind, (rows, omitted) in blocks[method].items():
            cols, caption, desc = specs[(method, kind)]
            key = f"{method}_{kind}"
            if method == EONE and kind == "noise":
                neighbourhoods = {tuple(evidence[method][k]["noise_band_centres_hz"]) for k in rows}
                if len(neighbourhoods) > 1:
                    raise ValueError("EONE native noise-band layout differs between participants")
                cols = (
                    tuple(
                        f"ERB_band_helmert_{i + 1}_db"
                        for i in range(len(next(iter(neighbourhoods))) - 1)
                    )
                    if rows
                    else ()
                )
            out.append(analyze(Block(key, caption, desc, cols, rows, omitted)))
        reason = {
            LEE[
                0
            ]: "White residual spectral shape is fixed, not fitted; coloured and white share the complete GP and variance table.",
            LEE[
                1
            ]: "Phase-dependent task ARD, likelihood and y-standardization scales do not share a rotor/mic gauge. Native coefficient-pair powers and active residual-filter shape are the comparable blocks; table slope kept as a single diagnostic where supported.",
            HPN: "No comparable Gaussian over raw GRU/head weights, Gaussian deviation-lobe parameters, or pulse and noise internals. Of transformed heads, only active in-band direct cosine multipliers can be compared conditionally: they enter the harmonic summation unchanged, with phase removed by squared amplitudes. No audio-spectrum surrogate.",
            EONE: "Directly fitted repository RPS curve bank (not a private encoder/decoder). NSS supplies one aggregate mode above the gain-grid cap: trained terminal gain only, not interior speed dependence; frequencies use actual RPS.",
        }.get(method)
        families[method] = dict(
            title=NAMES[method],
            status="descriptive parameter geometry",
            evidence=evidence[method],
            blocks=out,
            reason=reason,
        )
        if method in PINNED_HEAD_SOURCE:
            families[method]["architecture_source"] = PINNED_HEAD_SOURCE[method]
    return families


def _shared_lee_states(families: dict) -> None:
    for rig in (*CENSUS, SUPPLEMENT):
        a, b = (families[k]["evidence"][rig] for k in LEE)
        if a["status"] == b["status"] == "available" and (
            not a["fit_sha256"]
            or a["fit_sha256"] != b["fit_sha256"]
            or a["geometry_sha256"] != b["geometry_sha256"]
            or (
                a.get("lee_portable_probe_npz_sha256") is not None
                and b.get("lee_portable_probe_npz_sha256") is not None
                and a["lee_portable_probe_npz_sha256"] != b["lee_portable_probe_npz_sha256"]
            )
        ):
            raise ValueError(
                f"Lee residual variants do not share one portable fitted geometry for {rig}"
            )


def _common_distance_comparison(blocks: list[dict]) -> list[dict]:
    """Compare pair ordering only for homologous BPF coordinates, matched IDs."""
    from itertools import combinations

    eligible = [b for b in blocks if "BPF" in b["title"] and b["status"] == "fit"]
    out = []
    for a, b in combinations(eligible, 2):
        ids = [k for k in CENSUS if k in a["included"] and k in b["included"]]
        if len(ids) < 3:
            continue
        x, y = (np.stack([c["native_rows"][k] for k in ids]) for c in (a, b))
        xs, ys = x.std(0), y.std(0)
        ix = np.triu_indices(len(ids), 1)
        # Re-standardize only the common complete cohort; compare unitless
        # Pearson agreement of distances rather than MDS coordinate alignment.
        dx, dy = (paired_dist(q[:, s > 1e-9] / s[s > 1e-9])[ix] for q, s in ((x, xs), (y, ys)))
        if not dx.std() or not dy.std():
            continue
        out.append(
            dict(
                block_a=a["key"],
                block_b=b["key"],
                shared_airframes=ids,
                pair_count=len(dx),
                distance_pearson_r=float(np.corrcoef(dx, dy)[0, 1]),
                interpretation="Descriptive agreement of native BPF profile distances, not held-out fidelity or significance.",
            )
        )
    return out


def v4_command(args) -> None:
    """Extract identifiable native v4 coordinates from released calibration payloads.

    No held-out audio, PSD, or predictions are read. Run with PYTHONPATH=src.
    Writes <results>/stationary_generator_comparison/atlas/v4_atlas.json and v4_parameter_atlas.*.
    """
    campaign = args.results / "stationary_generator_comparison"
    out = campaign / "atlas"
    matched = campaign / "fits/ours_matched/dregon/rig.json"
    blocks, audit = extract(args.results, edges=EDGES_HZ)
    primary = [analyze(block) for block in blocks if block.key != "v4_native_floor_with_level"]
    inner, inner_audit = extract(args.results, edges=INNER_EDGES_HZ)
    base = {b["key"]: b for b in primary}
    inner_blocks = [analyze(b) for b in inner if b.key in ("v4_native_floor", "v4_floor")]
    level = analyze(next(b for b in blocks if b.key == "v4_native_floor_with_level"))
    variations = {
        "native_floor_with_confounded_absolute_level": dict(
            block=level, distance_change=compare_distances(base["v4_native_floor"], level)
        ),
        "floor_band_250_to_3000_hz": dict(
            blocks=inner_blocks,
            edges_hz=inner_audit["floor_edges_hz"],
            helmert=inner_audit["floor_logband_helmert"],
            native_knot_helmert=inner_audit["native_floor_knot_helmert"],
            distance_changes={b["key"]: compare_distances(base[b["key"]], b) for b in inner_blocks},
        ),
    }
    if matched.is_file():
        matched_blocks, matched_audit = extract(args.results, edges=EDGES_HZ, matched=matched)
        alternates = [analyze(block) for block in matched_blocks if block.key in base]
        variations["replace_historical_dregon_with_matched"] = dict(
            blocks=alternates,
            evidence=matched_audit["rigs"]["dregon"],
            distance_changes={b["key"]: compare_distances(base[b["key"]], b) for b in alternates},
        )
    else:
        variations["replace_historical_dregon_with_matched"] = dict(
            status="matched payload not present"
        )
    mds = base["v4_native_floor"]["mds"]
    i, j = (base["v4_native_floor"]["included"].index(r) for r in ("salford", "3dr_iris"))
    d_full = mds["distances"][i][j]
    a, b = (mds["points"][r] for r in ("salford", "3dr_iris"))
    d_plot = np.hypot(a["x"] - b["x"], a["y"] - b["y"])
    note = f"DREGON: historical bank fit. Native-floor Salford–3DR IRIS distance: {d_full:.2f} full-space → {d_plot:.2f} in 2D."
    emit(
        out / "v4_atlas.json",
        style_document()
        | {"blocks": primary, "evidence": audit, "sensitivities": variations, "figure_note": note},
    )
    render(
        out / "v4_parameter_atlas.png",
        primary,
        headline="Stationary v4 calibration parameter atlas",
        note=note,
    )
    for block in primary:
        print(
            block["key"],
            block["included"],
            block["status"],
            {k: block["mds"][k] for k in ("relative_rms_distance_error", "cumulative_2d_variance")}
            if block["status"] == "fit"
            else "",
        )


def baselines_command(args) -> None:
    """Build the stationary parameter atlas from portable *training* fit receipts.

    Load geometry JSON/NPZ only; do not extract checkpoint bundles or read PCM.
    The combined atlas uses the v4 primary artifact as another input.
    """
    out = args.campaign / "atlas"
    v4 = _read_json(out / "v4_atlas.json")
    dm = args.campaign / "input/dregon/manifest.json"
    if args.require_complete and not dm.is_file():
        raise ValueError("staged matched DREGON manifest is required to certify fit evidence")
    families = build_families(
        args.fits or args.campaign / "fits", v4, _sha(dm) if dm.is_file() else None
    )
    _shared_lee_states(families)
    pending = {
        method: [r for r, info in family["evidence"].items() if info["status"] == "missing"]
        for method, family in families.items()
    }
    pending = {m: r for m, r in pending.items() if r}
    missing_parameters = {m: r for m, r in pending.items() if m not in EXCLUSION}
    for method in LEE:
        evidence = families[method]["evidence"]
        needed = {
            r
            for r, why in families[method]["blocks"][0]["omitted"].items()
            if why == evidence[r].get("lee_probe_pending")
        }
        if needed:
            missing_parameters[method] = [
                r
                for r in (*CENSUS, SUPPLEMENT)
                if r in needed or r in missing_parameters.get(method, ())
            ]
    if missing_parameters and args.require_complete:
        raise ValueError(f"missing certified parameter evidence: {missing_parameters}")
    definition = dict(
        common_band_hz=list(COMMON_BAND_HZ),
        log_power_bands_hz=list(EDGES_HZ),
        native_eq_knots_hz=EQ_KNOTS_HZ.tolist(),
        native_eq_helmert=helmert(EQ_KNOTS_HZ.size).tolist(),
        log_band_helmert=helmert(len(EDGES_HZ) - 1).tolist(),
        bpf_multiples=list(BPF_MULTIPLES),
        bpf_helmert=helmert(len(BPF_MULTIPLES)).tolist(),
    )
    base = style_document() | {"transforms": definition}
    for method, family in families.items():
        emit(out / "families" / f"{method}.json", base | {"method": method, **family})
    baseline = [b for fam in families.values() for b in fam["blocks"] if b["status"] == "fit"]
    primary = [
        b
        for b in baseline
        if not b["key"].endswith(("_eq_controls", "_speed_eq", "_excitation"))
        and b["key"] != f"{LEE[1]}_bpf"
    ]
    secondary = [
        b for b in baseline if b["key"].endswith(("_eq_controls", "_speed_eq", "_excitation"))
    ]
    selected = [*v4["blocks"], *primary]
    yang_distance_check = compare_distances(*(families[m]["blocks"][0] for m in YANG))
    keyed = {b["key"]: b for b in (*selected, *secondary)}
    colour_note = "Lee residual filters and EONE ERB-band gains are not equivalent parameters."
    eone = keyed.get(f"{EONE}_noise")
    if eone and eone["mds"]["strongest_pair_contractions"]:
        pair = eone["mds"]["strongest_pair_contractions"][0]
        colour_note += (
            f" EONE worst contraction: {pair['full_distance']:.2f} → {pair['mds_distance']:.2f}."
        )
    plates = (
        (
            "v4_floor_plate",
            "v4: floor parameters and received shape",
            ("v4_native_floor", "v4_floor"),
            v4["figure_note"],
        ),
        (
            "v4_lines_plate",
            "v4: supported harmonics and speed laws",
            ("v4_harmonic", "v4_power"),
            "DREGON uses the historical bank fit. No held or unsupported coordinates enter these fits.",
        ),
        (
            "yang_eq_plate",
            "Yang: fitted EQ across phase implementations",
            tuple(f"{k}_eq" for k in YANG),
            "Six native knots, no frequency extrapolation. DREGON uses matched all-on training.",
        ),
        (
            "baseline_colour_plate",
            "Baseline colour parameters: Lee GP and EONE",
            (f"{LEE[1]}_filter", f"{EONE}_noise"),
            colour_note,
        ),
        (
            "supported_bpf_plate",
            "Blade-pass profiles from fitted parameters",
            ("v4_harmonic", f"{LEE[0]}_bpf", f"{EONE}_bpf"),
            "Independent train line support, fixed BPF 1/2/4; method-specific cohorts and receiver effects.",
        ),
        (
            "conditional_head_plate",
            "EONE and HPN: native harmonic controls",
            (f"{EONE}_bpf", f"{HPN}_excitation"),
            "HPN is an occupied-speed conditional-head sensitivity, not measured rotor coefficients.",
        ),
        (
            "yang_laws_plate",
            "Yang: fitted EQ speed dependence",
            tuple(f"{k}_speed_eq" for k in YANG),
            "Native slope shown only with independent speed evidence.",
        ),
    )
    plate_pairs = {}
    for stem, title, keys, note in plates:
        eligible = [keyed[k] for k in keys if k in keyed and keyed[k]["status"] == "fit"]
        if len(eligible) < 2:
            continue
        plate_pairs[stem] = dict(
            panels=[b["key"] for b in eligible],
            title=title,
            note=note,
            files=[f"{stem}.{ext}" for ext in ("pdf", "svg", "png")],
        )
        render(out / f"{stem}.png", eligible, headline=title, note=note, plate=True)
    ledger = {}
    for method, family in families.items():
        ledger[method] = dict(
            eligible_blocks=[b["key"] for b in family["blocks"] if b["status"] == "fit"],
            parameter_eligibility=family["status"],
            unavailable_native_fits=[
                r for r, info in family["evidence"].items() if info["status"] == "inapplicable"
            ],
            pending_native_evidence=pending.get(method, []),
        )
    base["engine_training_scope"] = {
        EONE: "One native positive curve bank per rig, 128 shaft orders / 64 ERB bands / 40 RPM knots. In NSS the terminal 10,000-RPM gain is held while the actual trajectory sets oscillation frequency.",
        "PTR_and_HPN": "Native minimum contiguous training span 16,640 samples. KU Leuven has only separate 8,320-sample fit supports. F330 excludes three separate 16,000-sample spans too short for PTR/HPN. Same supplied training data does not imply identical effective exposure, as logged. Short test clips do not have this training-frame restriction.",
    }
    note = (
        "Provisional evidence: pending parameter receipts are listed separately from exclusions in JSON."
        if missing_parameters
        else "DREGON: historical v4 bank; matched all-on baseline fits. JSON details evidence exclusions."
    )
    emit(
        out / "baseline_atlas.json",
        base
        | {
            "families": families,
            "pending_fit_evidence": pending,
            "pending_parameter_evidence": missing_parameters,
        },
    )
    emit(
        out / "comparison_atlas.json",
        base
        | {
            "headlines": selected,
            "secondary_baseline_blocks": secondary,
            "unplotted_families": {
                k: dict(reason=v["reason"], block_status=[b["status"] for b in v["blocks"]])
                for k, v in families.items()
                if not any(b["status"] == "fit" for b in v["blocks"])
            },
            "pending_fit_evidence": pending,
            "fit_status_by_family": ledger,
            "pending_parameter_evidence": missing_parameters,
            "homologous_bpf_distance_agreement": _common_distance_comparison(selected),
            "yang_eq_variant_distance_agreement": yang_distance_check,
            "publication_plates": plate_pairs,
            "figure_note": note,
            "source_documents": ["v4_atlas.json", "baseline_atlas.json"],
        },
    )
    render(
        out / "comparison_parameter_atlas.png",
        selected,
        headline="Stationary generator parameter atlases",
        note=note,
    )
    render(
        out / "baseline_speed_eq_atlas.png",
        secondary,
        headline="Native baseline parameter sensitivities",
    )
    # List only emitted files; an older campaign directory may hold other snapshots.
    stems = (
        "v4_parameter_atlas",
        "comparison_parameter_atlas",
        "baseline_speed_eq_atlas",
        *plate_pairs,
    )
    files = [f"{stem}.{ext}" for ext in ("pdf", "png", "svg") for stem in sorted(stems)]
    files += ["baseline_atlas.json", "comparison_atlas.json", "v4_atlas.json"]
    files += [f"families/{method}.json" for method in sorted(families)]
    (out / "SHA256SUMS").write_text("".join(f"{_sha(out / path)}  {path}\n" for path in files))
    for method, family in families.items():
        print(
            method,
            family["status"],
            [(b["key"], len(b["included"]), b["status"]) for b in family["blocks"]],
        )


def main() -> None:
    cli = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = cli.add_subparsers(dest="cmd", required=True)

    def command(name, func):
        doc = func.__doc__
        cmd_parser = sub.add_parser(name, help=doc.splitlines()[0], description=doc)
        cmd_parser.set_defaults(func=func)
        return cmd_parser

    parser = command("v4", v4_command)
    parser.add_argument("--results", type=Path, default=Path("results"))
    p = command("baselines", baselines_command)
    p.add_argument("--campaign", type=Path, default=Path("results/stationary_generator_comparison"))
    p.add_argument("--fits", type=Path, help="portable campaign fit directories; no PCM inputs")
    p.add_argument(
        "--require-complete",
        action="store_true",
        help="refuse a comparison until every family with an eligible coordinate block has certified fit evidence",
    )
    args = cli.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
