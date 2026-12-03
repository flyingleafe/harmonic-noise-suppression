#!/usr/bin/env python
"""Local backend of the harmonic-noise dataset browser
(``docs/explainers/harmonic-noise-datasets.qmd``).

It lists every harmonic-noise dataset of the project's dload store, groups the
samples of each into the subcategories the page shows, and on request decodes
an excerpt of ONE sample: a mono WAV of one channel and its spectrogram in two
frequency-axis views. Nothing is fetched before a request asks for it.

DATA ACCESS. Only ranged reads, never a whole shard: a shard's msgpack index is
read from its footer (``<u64 index length> DLOADPK1`` in the last 16 bytes); a
``tdframe-v1`` sample's ``_frame`` JSON gives the audio field's time grid; its
``.npy`` header gives shape and memory order, and only the bytes of the
requested channel and time span are read (C order: one contiguous range of the
channel; Fortran order: one contiguous range of all channels, every C-th value
kept). Raw-file datasets store a file per sample (field ``wav``): a PCM or
float WAV is read the same way (its header, then the byte range of the excerpt);
any other format is decoded by ``soundfile`` through a seekable ranged view that
fetches only the 256 KiB blocks the decoder touches. One sample request reads at
most :data:`MAX_FETCH_BYTES` of
audio and :data:`MAX_EXCERPT_SAMPLES` samples per channel; a longer request is
shortened, with a note. A shard already in the local dload cache is read from
disk; with ``--preview-store ROOT`` (a read-only dload directory store, the
``LocalRemote`` layout, e.g. a mount of the staged candidates), a shard found
there is read from it by seek and range; otherwise each read is one ``GET`` with a ``Range`` header to the object
store, and the reply must be ``206`` with exactly the requested
``Content-Range`` and ``Content-Length`` (a whole-object ``200`` is accepted
only when the whole object was requested). Any other reply is closed unread
and the request fails: there is no fallback that downloads a shard, and
nothing is ever written to the dload cache or the preview store. Every response of a sample request
states its remote reads (count, bytes requested, bytes received), the
local-cache and preview-store bytes; ``/api/status`` keeps the totals since start.

AUDIO ROLES. Every ``tdframe-v1`` Series of a sample whose field path has a
component naming audio (``audio``, ``reference_audio``, ``array_sum_audio``,
``external/audio``, ...), on a sample-rate grid with time last, is a role the
page can select; its grid ``t_start`` places it on the recording clock, which
is the time axis of the excerpt controls and the spectrogram. A Frame without
any is listed as log-only and shows its series and metadata. Per-channel valid
lengths named in the metadata (``channel_frames``, ``*valid*`` ends and
``*start_samples`` starts, from the recording start) are reported.

VERSIONS. A dataset's version is its ``refs/latest`` in the preview store when
it has one there, else its ``dload.lock`` pin, re-read on every
catalogue and entry request (an unpinned name of a hand-written entry resolves
to ``refs/latest``, as ``dload`` does). Datasets of the acoustic browse
contract (``derivations.SPECS`` entries with ``gen.browse_key ==
ACOUSTIC_BROWSE_KEY``, and any dataset of the preview store) are listed only when pinned or
previewed, and only when that manifest carries the same ``browse_key``; their keys are
``<mic placement>/<condition>/<subcategory>/<recording>[/cNNNN]`` (first three
components URL-quoted), so their sections and rows come from the shard footers
alone, with no per-sample metadata read until a sample is loaded.

CACHE. A dataset's index (keys, field byte ranges and, where the grouping needs
it, the per-sample metadata) is built on first use with a thread pool and kept
as ``<cache>/index/<dataset>@<version[:12]>.json``; manifests are kept as
``<cache>/manifests/<dataset>@<version[:12]>.json`` (a version is immutable).
Clips and images live under ``<cache>/{clips,spec,samples}``. The whole cache
(``.cache/noise-browser`` unless ``--cache-dir``) is held under
:data:`CACHE_CAP_BYTES` by deleting the least recently used files: clips,
images and sample records first, then indexes and manifests (indexes alone are
held under :data:`INDEX_CAP_BYTES`). Annotation databases, unpacked from the
release into ``<cache>/annotations/``, are held apart under :data:`ANNOT_CAP_BYTES`.

RECORDING CONDITIONS. The annotation release ``drone-recording-annotations``
(its ``dload.lock`` pin or preview-store candidate, never an unpinned
refs/latest; ``--annotations-staging DIR`` searches staged
``<dataset>@<version>.sqlite`` files instead) holds one SQLite index per
annotated (dataset, exact version), read through
``data_processing.recording_annotations``. Its manifest lists the annotated
versions; a dataset's index is fetched (one ranged read of its ``sqlite.gz``
field), checked against the manifest's size and sha256 and opened only when a
search names that dataset or asks for all of them. Search and counts read only
these indexes, never audio; a page of matches is at most
:data:`SEARCH_MAX_LIMIT` rows. A sample is annotated only for the exact version
its index names: a sample of another version says so.

SIGNALS (as in ``writing/reports/2026-11-25_november-cruise-generator``, with a
frame that follows short excerpts): an excerpt of 10 s (or the whole role if
shorter, at most 30 s) centred on the middle of the role by default; analysed
at the native rate or at 16 kHz through ``scipy.signal.resample_poly``; NaN
samples set to 0 and counted. ``scipy.signal.spectrogram`` with a Hann frame
of 0.128 s, or 1/16 of a shorter excerpt (at least 64 samples), or the
request's ``frame_ms``; hop 1/8 frame; ``scaling="spectrum"``, ``mode="psd"``,
no detrending; frames are centred on the excerpt's samples from the first one
and computed from the real samples around the excerpt (read as context); a
frame that would need samples before or after the role is left blank, never
zero-padded. dB re full scale² with a floor of 1e-30; ``magma``, 70 dB range,
top ``ceil(99.5th percentile + 3 dB)`` over the complete frames' bins from
40 Hz (or the bin spacing) up (for tracks shown together, the largest track's
percentile). Each image row is the largest bin of its band (400 logarithmic
or linear bands up to sr/2); beside it, on the same axis, the mean power of
every bin over the complete frames. WAVs are 16-bit mono, peak-normalised to
-1 dBFS (tracks shown together share one gain): the analysis-rate excerpt; and
above :data:`PLAY_SR`, an audible preview resampled to :data:`PLAY_SR` with
``resample_poly`` (own gain) and, served on request from the analysis-rate
WAV with only its header rate changed, a ×:data:`TE_FACTOR` time expansion.

HTTP (``python docs/explainers/harmonic-noise-datasets/server.py --port 8767``,
bound to 127.0.0.1; the Host header must name that address; GET only):

* ``GET /`` redirects to ``/harmonic-noise-datasets.html``; other paths serve
  generated web assets under ``docs/explainers`` (no sources, no dotfiles);
  ``/app.js`` and ``/style.css`` are the frontend's files.
* ``GET /api/catalog``: ``{families: [{title, entries: [{id, name, header,
  july, used, datasets: [manifest facts]}]}], unpublished: [names]}``;
  manifests only, no indexing. ``unpublished`` lists browse-contract
  datasets registered in ``derivations.SPECS`` without a ``dload.lock`` pin.
* ``GET /api/entry/<id>``: ``{id, sections: [{title, note, rows: [{id, label,
  flags, note, n, samples}]}], datasets: [{name, version, samples_indexed,
  index_build_s}], unmatched}``; builds or loads the indexes (MIMII: about 20 s
  the first time). ``samples`` lists the sample labels when ``n <= 12``.
* ``GET /api/status``: ``{indexing: {dataset: {stage, done, total}}, fetch:
  {remote_requests, requested_bytes, received_bytes, local_bytes,
  preview_bytes, refused_requests}, cache: {bytes, cap_bytes, index_bytes, files}}``.
* ``GET /api/sample?entry=&row=&pick=&role=&start=&dur=&ch=&frame_ms=&rate=native|16k``,
  or ``?dataset=&version=&key=&...`` for one exact sample of a listed dataset, or of an
  annotated dataset the page does not list when the sample is a WAV or an MP4 (its AAC
  track: ``moov``, then only the excerpt's AAC frames by range, decoded by ``ffmpeg``)
  (``version`` omitted: the page's):
  ``{key, dataset, version, log_only, role, roles: [{path, sr, samples, t0_s,
  duration_s, dims}], native_sr, sr, channels, samples_total, valid_samples,
  duration_s, t0_s, excerpt: {start_s, dur_s, samples, whole, rate}, stft:
  {frame, hop, frame_s, df_hz, auto, frames, blank_frames, f_lo_hz}, playback:
  {analysis_sr, audible_sr, te_factor, te_sr}, meta, meta_line, description,
  nan_samples, notes, colour_range_db, series, fetch, cache, conditions, tracks: [{name,
  audio_url, audible_url, te_url, spec_log_url, spec_linear_url, peak_dbfs,
  rms_dbfs, gain_db, audible_peak_dbfs, audible_gain_db}]}``. ``pick`` is the
  position in the row's sample order (0-based); ``role`` an audio field path
  (omitted: ``audio``, else the first); ``start`` in seconds of the role's
  recording clock and ``dur`` in seconds (omitted: the defaults above). ``fetch``
  is what this request read (zero when served from the page cache, with
  ``fetch_at_render`` from the render). A log-only Frame answers ``log_only:
  true`` with no tracks. ``conditions``: ``{state: annotated | other_version |
  not_covered | missing_key | absent | unavailable | error, message, record?}``.
* ``GET /api/spectrum?dataset=&version=&key=&role=&ch=&track=&rate=native|16k
  &mode=frame|overall&center=&window_s=&fmin=&fmax=&axis=linear|log&points=``:
  one Hann FFT of the selected rendered track (zero-based), at the exact
  source clock or the corresponding 16 kHz grid, independent of the excerpt.
  ``center`` and ``window_s`` are required for frame mode; overall mode uses
  the whole track, or refuses it if it exceeds the FFT memory budget.
  Returns the analysed limits, sample/rate/bin metadata, peak-preserving
  ``freq_hz`` and ``amplitude`` (linear PCM full-scale fractions), and up to
  16 actual in-band local maxima as ``peaks: [{hz, amplitude}]``.
* ``GET /api/conditions/status``: ``{state, message, release: {name, version,
  version_source, created}, filters: [{name, values, help}], parents: [{dataset,
  annotated_version, page_version, rows, state: current | other_version |
  not_on_page}], not_covered: [dataset]}``; the release manifest only.
* ``GET /api/conditions/search?dataset=a,b|all=1&<filter>=v1,v2&limit=&offset=``:
  ``{total, offset, limit, counts: {filter: {value: n}}, parents: [{dataset,
  version, total}], rows: [{dataset, version, key, facets, n_rotors, n_active,
  supplied_kind, provenance_kind, has_audio, duration_s, tach: {status,
  n_windows}}], cached, elapsed_s}``. Values of one filter are alternatives,
  filters must all hold; ``role_motion``/``role_wind`` values are ``role=value``;
  each count is taken under every filter but its own.
* ``GET /api/conditions/record?dataset=&version=&key=``: ``{dataset, version, key,
  release, record: {facets, evidence, ..., tach: {status, reason, identity,
  n_expected, tach_role, windows: [{start_s, end_s, center_s, accepted,
  rates_rev_s, uncertainty_rev_s, order_support, reason}]}}}``; window times on
  the Frame clock, rates and uncertainties at their slot (ascending rank within
  the window, or physical rotor when ``identity`` is physical), None where
  unresolved. ``listen``: ``{mode: direct | native | canonical | corresponding | none,
  dataset, version, key, role, ch, message, alt?}``: how the page plays it (``canonical``:
  media the record's ``parent`` links for a raw sample the page cannot seek;
  ``corresponding``: a different signal of the same take, with the clock offset).
* ``GET /api/audio/<id>.wav``, ``/api/audio/<id>-a48.wav`` (audible preview),
  ``/api/audio/<id>-te10.wav`` (time expansion), ``GET
  /api/spec/<id>-{log|linear}.png``: the cached artefacts a sample response names.

Errors are ``{"error": message}`` with a 4xx/5xx status.

``python server.py --selftest`` checks the ranged reads against full decodes of
one C-order and one Fortran-order multichannel field and two raw WAV fields.
"""

from __future__ import annotations

import argparse
import ast
import base64
import ctypes
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import wave
import zlib
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext, suppress
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import boto3
import dload
import dotenv
import matplotlib
from dload.remote import S3Remote

matplotlib.use("Agg")
import msgpack  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402
from scipy import signal  # noqa: E402

from data_processing import derivations  # noqa: E402  (torch-free)
from data_processing.derivations import ACOUSTIC_BROWSE_KEY  # noqa: E402
from data_processing.fft_spectrum import (  # noqa: E402
    BLOCK as FFT_BLOCK,
)
from data_processing.fft_spectrum import (
    FFT_WORKSPACE,
    hann_fft,
    resample_bounds,
    resampled_blocks,
    sample_span,
    spectrum_band,
    workspace_bytes,
)
from data_processing.recording_annotations.media import (  # noqa: E402
    Mp4Audio,
    aac_runs,
    append_adts,
    parse_mp4_audio,
)

HERE = Path(__file__).resolve().parent
EXPLAINERS = HERE.parent
REPO_ROOT = HERE.parents[2]

# ── cache ───────────────────────────────────────────────────────────────────
CACHE_DIR = REPO_ROOT / ".cache" / "noise-browser"
INDEX_DIR = CACHE_DIR / "index"
MANIFEST_DIR = CACHE_DIR / "manifests"
CLIP_DIR = CACHE_DIR / "clips"
SPEC_DIR = CACHE_DIR / "spec"
SAMPLE_DIR = CACHE_DIR / "samples"
#: Annotation indexes (one SQLite per annotated dataset version), unpacked from the release.
ANNOT_DIR = CACHE_DIR / "annotations"
CACHE_CAP_BYTES = 500 * 1024 * 1024
#: Indexes and manifests are evicted (least recently used first) beyond this
#: share of the cache, so they never crowd out the clips of the session.
INDEX_CAP_BYTES = 150 * 1024 * 1024
#: Unpacked annotation databases (one per annotated dataset version), held apart from
#: :data:`CACHE_CAP_BYTES` since one can be large (many acoustic-estimate windows).
ANNOT_CAP_BYTES = 1024 * 1024 * 1024
#: Bump when the clip or image recipe or the sample response changes: it is part of every
#: artefact id.
RENDER_VERSION = "12"
#: 3: the fields kept are :data:`FIELDS` plus every audio field (:func:`is_indexed_field`).
#: 4: :data:`FIELDS` gains ``mp4`` (raw video files whose AAC track the page decodes).
INDEX_FORMAT = 4


def use_cache_dir(path: Path) -> None:
    """Point every cache path at ``path`` (``--cache-dir``)."""
    global CACHE_DIR, INDEX_DIR, MANIFEST_DIR, CLIP_DIR, SPEC_DIR, SAMPLE_DIR, ANNOT_DIR
    CACHE_DIR = path.resolve()
    INDEX_DIR = CACHE_DIR / "index"
    MANIFEST_DIR = CACHE_DIR / "manifests"
    CLIP_DIR = CACHE_DIR / "clips"
    SPEC_DIR = CACHE_DIR / "spec"
    SAMPLE_DIR = CACHE_DIR / "samples"
    ANNOT_DIR = CACHE_DIR / "annotations"


# ── data access ─────────────────────────────────────────────────────────────
PACK_MAGIC = b"DLOADPK1"
#: Tail bytes read for a shard's footer; a longer footer costs one more ranged GET.
FOOTER_GUESS = 64 * 1024
INDEX_WORKERS = 32
#: Concurrent file operations on the preview store (``--preview-concurrency``).
PREVIEW_CONCURRENCY = 2
STREAM_CHUNK = 4 * 1024 * 1024
#: Audio bytes one field read may fetch (all channels of a Fortran-order span count).
MAX_FETCH_BYTES = 64 * 1024 * 1024
#: Samples per channel of one excerpt (16 MiB of float32; bounds the spectrogram).
MAX_EXCERPT_SAMPLES = 4 * 1024 * 1024
#: Sample fields an index always keeps (byte ranges); see :func:`is_indexed_field`.
FIELDS = ("audio", "mixture", "target", "wav", "mp4", "_frame", "meta")


def is_audio_field(name: str) -> bool:
    """A field that may hold audio: ``mixture``/``wav`` or a ``tdframe-v1`` Series path
    with a component naming audio (``audio``, ``reference_audio``, ``external/audio``);
    never a ``#`` index array."""
    if "#" in name:
        return False
    return name in ("mixture", "wav") or any("audio" in p.lower() for p in name.split("/"))


def is_indexed_field(name: str) -> bool:
    """Fields whose byte ranges an index keeps: :data:`FIELDS` and every audio field."""
    return name in FIELDS or is_audio_field(name)


#: Datasets whose grouping needs each sample's ``_frame`` meta / ``meta`` JSON.
FRAME_META = frozenset({"AVQ", "SPCUP19-frames", "AeroSonicDB"})
JSON_META = frozenset({"drone-egonoise", "jasa-flyovers"})
#: Lists longer than this are summarised in returned metadata.
META_LIST_MAX = 16
#: Registered datasets grouped from their sample keys alone: the ``derivations.SPECS``
#: entries whose ``gen.browse_key`` is ``ACOUSTIC_BROWSE_KEY`` (read at start).
BROWSE_SPECS = tuple(
    sorted(
        name
        for name, spec in derivations.SPECS.items()
        if (spec.get("gen") or {}).get("browse_key") == ACOUSTIC_BROWSE_KEY
    )
)
#: Native rates above this are labelled "high sample rate" (not proof that the
#: audible band is missing or present: that is the hardware's response).
HIGH_RATE_HZ = 48000

# ── signals ─────────────────────────────────────────────────────────────────
DEFAULT_DUR_S = 10.0
MAX_DUR_S = 30.0
MODEL_SR = 16000
#: Audible preview of a recording above this rate: anti-aliased to this rate.
PLAY_SR = 48000
#: Time-expansion factor of the alternative preview (native samples at rate / factor).
TE_FACTOR = 10
#: tdseries ticks per second (frame and grid start times).
TICKS_PER_S = 1_000_000_000
#: STFT frame: :data:`SPEC_FRAME_S`, shortened to 1/:data:`SPEC_AUTO_DIV` of a shorter
#: excerpt (at least :data:`SPEC_MIN_FRAME` samples) unless the request sets one.
SPEC_FRAME_S = 0.128
SPEC_AUTO_DIV = 16
SPEC_MIN_FRAME = 64
SPEC_HOP_DIV = 8
SPEC_RANGE_DB = 70.0
SPEC_TOP_PERCENTILE = 99.5
SPEC_TOP_MARGIN_DB = 3.0
F_MIN_PLOT = 40.0
IMAGE_ROWS = 400
IMAGE_MAX_COLS = 1200
#: Frames per ``scipy.signal.spectrogram`` call (bounds the complex STFT in memory).
SPEC_CHUNK_FRAMES = 128
FIG_SIZE_IN = (10.0, 3.4)
DPI = 150
PEAK_TARGET_DBFS = -1.0
#: Two sample decodes at a time keep the resident memory well below 600 MB.
SAMPLE_SLOTS = threading.BoundedSemaphore(2)
SPECTRUM_REQUESTS = threading.BoundedSemaphore(4)  # one transform plus bounded waiting
SPECTRUM_READ_BYTES = 4 << 20
RENDER_LOCK = threading.Lock()


def _libc() -> Any:
    try:
        return ctypes.CDLL("libc.so.6")
    except OSError:
        return None


LIBC = _libc()


def release_memory() -> None:
    """Return freed heap pages to the OS (glibc), keeping the resident size low
    after a large decode."""
    if LIBC is not None:
        LIBC.malloc_trim(0)


# ── HTTP ────────────────────────────────────────────────────────────────────
HOST = "127.0.0.1"
PAGE = "/harmonic-noise-datasets.html"
EXPLAINERS_ROOT = EXPLAINERS.resolve()
FRONTEND_FILES = {
    "/app.js": HERE / "app.js",
    "/fft-inspector.js": HERE / "fft-inspector.js",
    "/style.css": HERE / "style.css",
}
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".map": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".otf": "font/otf",
    ".eot": "application/vnd.ms-fontobject",
}
ARTEFACT_RE = re.compile(
    rf"^/api/(audio|spec)/([0-9a-f]{{24}})(\.wav|-a{PLAY_SR // 1000}\.wav|-te{TE_FACTOR}\.wav"
    r"|-log\.png|-linear\.png)$"
)


class ApiError(Exception):
    """A request the server answers with ``status`` and ``{"error": message}``."""

    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def dumps(obj: Any) -> bytes:
    return json.dumps(obj, allow_nan=False, separators=(",", ":")).encode("utf-8")


# ════════════════════════════════════════════════════════════════════════════
# dload access
# ════════════════════════════════════════════════════════════════════════════


@dataclass
class DatasetIndex:
    """Keys and field byte ranges of every sample of one dataset version."""

    name: str
    version: str
    shards: list[tuple[str, int]]
    fields: tuple[str, ...]
    keys: list[str]
    shard: np.ndarray  # (N,) int32 shard position
    ranges: np.ndarray  # (N, len(fields), 2) int64 [offset, length]; -1 when absent
    meta: list[Any] | None  # per-sample metadata (FRAME_META / JSON_META), else None
    build_s: float

    @property
    def audio_fields(self) -> tuple[str, ...]:
        return tuple(f for f in self.fields if is_audio_field(f))

    def has(self, i: int, name: str) -> bool:
        return name in self.fields and self.ranges[i, self.fields.index(name), 0] >= 0

    def locate(self, i: int, name: str) -> tuple[str, int, int, int]:
        """``(shard digest, shard size, offset, length)`` of field ``name`` of sample ``i``."""
        if not self.has(i, name):
            raise ApiError(
                HTTPStatus.UNPROCESSABLE_ENTITY, f"{self.name}/{self.keys[i]} has no field {name}"
            )
        digest, size = self.shards[int(self.shard[i])]
        off, length = (int(v) for v in self.ranges[i, self.fields.index(name)])
        return digest, size, off, length

    def write(self, path: Path) -> None:
        """Store as JSON; the integer arrays as base64 little-endian bytes."""
        d = {
            "format": INDEX_FORMAT,
            "dataset": self.name,
            "version": self.version,
            "shards": [list(s) for s in self.shards],
            "fields": list(self.fields),
            "keys": self.keys,
            "shard_i4": base64.b64encode(self.shard.astype("<i4").tobytes()).decode("ascii"),
            "ranges_i8": base64.b64encode(self.ranges.astype("<i8").tobytes()).decode("ascii"),
            "meta": self.meta,
            "build_s": self.build_s,
        }
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        with open(tmp, "w") as fh:
            json.dump(d, fh, separators=(",", ":"))
        tmp.replace(path)

    @classmethod
    def read(cls, path: Path) -> DatasetIndex:
        with open(path) as fh:
            d = json.load(fh)
        fmt = d.get("format")
        # Only AVQ-raw uses the new MP4 field. Do not rebuild large existing browse
        # indexes at cutover just to add a field their ranged readers never use.
        if fmt != INDEX_FORMAT and not (fmt == 3 and d["dataset"] != "AVQ-raw"):
            raise ValueError(f"{path.name}: index format {fmt}")
        fields = tuple(d["fields"])
        n = len(d["keys"])
        return cls(
            name=d["dataset"],
            version=d["version"],
            shards=[(s[0], int(s[1])) for s in d["shards"]],
            fields=fields,
            keys=d["keys"],
            shard=np.frombuffer(base64.b64decode(d.pop("shard_i4")), dtype="<i4").copy(),
            ranges=np.frombuffer(base64.b64decode(d.pop("ranges_i8")), dtype="<i8")
            .reshape(n, len(fields), 2)
            .copy(),
            meta=d["meta"],
            build_s=float(d["build_s"]),
        )


def compact_frame(desc: dict[str, Any]) -> dict[str, Any]:
    """A ``tdframe-v1`` frame description with value leaves replaced by their values."""
    out: dict[str, Any] = {}
    for k, e in desc["entries"].items():
        if e.get("kind") == "value":
            out[k] = e.get("value")
        elif e.get("kind") == "frame":
            out[k] = compact_frame(e)
        else:
            out[k] = {kk: vv for kk, vv in e.items() if kk != "kind"}
    return out


def slim(obj: Any) -> Any:
    """``obj`` with long lists summarised (metadata for the page, not data)."""
    if isinstance(obj, dict):
        return {str(k): slim(v) for k, v in obj.items()}
    if isinstance(obj, list):
        if len(obj) > META_LIST_MAX:
            return f"[{len(obj)} values]"
        return [slim(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    return obj


class RangeRefused(OSError):
    """The object store did not answer a ranged GET with exactly the requested bytes."""


#: Ranges listed per request in a fetch log (the counts cover all of them).
FETCH_LOG_RANGES = 16


@dataclass
class FetchLog:
    """What one request (or the whole server, for the totals) read."""

    remote_requests: int = 0  # ranged GETs of shard bytes
    requested_bytes: int = 0
    received_bytes: int = 0
    refused_requests: int = 0  # replies closed unread (range not honoured)
    local_bytes: int = 0  # read from shards already in the local dload cache
    preview_bytes: int = 0  # read by range from shards in the preview store
    manifest_requests: int = 0  # manifest and refs/latest GETs (whole small objects)
    ranges: list[list[Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "remote_requests": self.remote_requests,
            "requested_bytes": self.requested_bytes,
            "received_bytes": self.received_bytes,
            "refused_requests": self.refused_requests,
            "local_bytes": self.local_bytes,
            "preview_bytes": self.preview_bytes,
            "manifest_requests": self.manifest_requests,
            "ranges": [list(r) for r in self.ranges],
        }


class Store:
    """dload manifests, lazily built indexes and audited ranged field reads."""

    def __init__(
        self, preview: Path | None = None, preview_concurrency: int = PREVIEW_CONCURRENCY
    ) -> None:
        dotenv.load_dotenv(REPO_ROOT / ".env")
        self.repo = dload.Repository.open(dload.Config.load(cwd=REPO_ROOT))
        #: A read-only dload directory store (``LocalRemote`` layout) of candidate
        #: versions: a dataset with ``refs/latest`` there is shown at that version
        #: instead of its pin, and shards found there are read from it by range.
        self.preview = preview
        self._preview_shards: dict[str, Path] = {}
        #: Concurrent file operations on the preview store: a network mount shares one
        #: connection budget (e.g. an SSH master), so index builds must not fan out there.
        self._preview_io = threading.BoundedSemaphore(preview_concurrency)
        remote = self.repo.remote
        if not isinstance(remote, S3Remote):
            raise RuntimeError(f"ranged reads need an S3 dload remote, got {type(remote).__name__}")
        self._remote = remote
        self.bucket = remote.bucket
        self.s3 = boto3.client("s3", endpoint_url=remote.endpoint_url)
        self._lock = threading.Lock()
        self._latest: dict[str, str] = {}  # unpinned name -> refs/latest at first use
        self._manifests: dict[tuple[str, str], Any] = {}
        self._indexes: dict[tuple[str, str], DatasetIndex] = {}
        self._index_locks: dict[str, threading.Lock] = {}
        self.progress: dict[str, dict[str, Any]] = {}
        self.totals = FetchLog()
        self._tls = threading.local()

    # ── fetch accounting ──
    def audit(self) -> FetchLog:
        """Start a fresh log of this thread's reads (one per HTTP request)."""
        log = FetchLog()
        self._tls.log = log
        return log

    def current(self) -> FetchLog:
        """This thread's log (a fresh one if none was started)."""
        log = getattr(self._tls, "log", None)
        return log if log is not None else self.audit()

    def _note(self, **counts: int) -> list[FetchLog]:
        logs = [self.totals]
        mine = getattr(self._tls, "log", None)
        if mine is not None:
            logs.append(mine)
        with self._lock:
            for log in logs:
                for k, v in counts.items():
                    setattr(log, k, getattr(log, k) + v)
        return logs

    def _note_range(self, digest: str, a: int, b: int, status: int, received: int) -> None:
        for log in self._note(requested_bytes=b - a, received_bytes=received):
            if log is not self.totals and len(log.ranges) < FETCH_LOG_RANGES:
                log.ranges.append([digest[:12], a, b - 1, status, received])

    # ── versions and manifests ──
    def pin(self, name: str) -> str | None:
        """The ``dload.lock`` pin of ``name`` (the file is re-read on every call)."""
        return self.repo._read_lock().get(name)

    def preview_version(self, name: str) -> str | None:
        """``refs/latest`` of ``name`` in the preview store (re-read on every call)."""
        if self.preview is None:
            return None
        try:
            with self._preview_io:
                ref = (self.preview / dload.repo._ref_key(name)).read_text().strip()
        except OSError:
            return None
        if not re.fullmatch(r"[0-9a-f]{64}", ref):
            raise OSError(f"preview store: refs/latest of {name} is not a version id: {ref[:80]!r}")
        return ref

    def version_source(self, name: str) -> str:
        preview, pinned = self.preview_version(name), self.pin(name)
        if preview is not None:
            if preview == pinned:
                return "dload.lock (read from the preview store)"
            return "preview store: candidate, not pinned or published"
        return "dload.lock" if pinned is not None else "refs/latest (not pinned)"

    def version(self, name: str) -> str:
        """The preview store's candidate, else the pin, else ``refs/latest`` as
        resolved at first use."""
        preview = self.preview_version(name)
        if preview is not None:
            return preview
        pinned = self.pin(name)
        if pinned is not None:
            return pinned
        with self._lock:
            hit = self._latest.get(name)
        if hit is None:
            self._note(manifest_requests=1)
            hit = self.repo.resolve(name)
            with self._lock:
                self._latest[name] = hit
        return hit

    def manifest(self, name: str, version: str | None = None) -> tuple[str, Any]:
        """The manifest of ``version`` of ``name`` (default: :meth:`version`)."""
        version = version or self.version(name)
        with self._lock:
            hit = self._manifests.get((name, version))
        if hit is not None:
            return version, hit
        path = MANIFEST_DIR / f"{name}@{version[:12]}.json"
        m = None
        if path.is_file():
            with suppress(ValueError, KeyError, TypeError, OSError):
                m = dload.manifest.Manifest.from_json(path.read_text())
                if m.version != version:
                    m = None
                else:
                    os.utime(path)
        if m is None:
            self._note(manifest_requests=1)
            key = dload.repo._manifest_key(name, version)
            if self.preview_version(name) == version:
                with self._preview_io:
                    text = (self.preview / key).read_text()  # type: ignore[operator]
            else:
                text = self._remote.get_bytes(key).decode()
            m = dload.manifest.Manifest.from_json(text)
            if m.version != version:
                raise OSError(f"{name}: manifest hashes to {m.version[:12]}, not {version[:12]}")
            MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".tmp{threading.get_ident()}")
            tmp.write_text(text)
            tmp.replace(path)
        with self._lock:
            self._manifests[(name, version)] = m
        return version, m

    # ── byte ranges ──
    def _local_shard(self, digest: str, size: int) -> tuple[Path, str] | None:
        """A readable file of the shard and the fetch-log counter its reads go to:
        the local dload cache, else the preview store."""
        path = Path(self.repo.cache._shard_path(digest))
        try:
            if path.stat().st_size == size:
                return path, "local_bytes"
        except OSError:
            pass
        hit = self._preview_shard(digest, size)
        return (hit, "preview_bytes") if hit is not None else None

    def _preview_shard(self, digest: str, size: int) -> Path | None:
        """The shard in the preview store (hits are remembered; a miss is looked up
        again, since candidates land while the server runs)."""
        if self.preview is None:
            return None
        with self._lock:
            hit = self._preview_shards.get(digest)
        if hit is not None:
            return hit
        path = self.preview / dload.repo._shard_key(digest)
        try:
            with self._preview_io:
                if path.stat().st_size != size:
                    return None
        except OSError:
            return None
        with self._lock:
            self._preview_shards[digest] = path
        return path

    def _io(self, kind: str) -> Any:
        """The concurrency bound of reads from a shard file of source ``kind``."""
        return self._preview_io if kind == "preview_bytes" else nullcontext()

    def _object(self, digest: str, size: int, a: int, b: int) -> tuple[Any, int]:
        """The body of a ranged GET of bytes ``[a, b)`` and its status. Fails
        closed: a reply that is not exactly those bytes is closed unread."""
        key = self._remote._full_key(dload.repo._shard_key(digest))
        self._note(remote_requests=1)
        resp = self.s3.get_object(Bucket=self.bucket, Key=key, Range=f"bytes={a}-{b - 1}")
        body = resp["Body"]
        status = int(resp["ResponseMetadata"]["HTTPStatusCode"])
        length = int(resp.get("ContentLength", -1))
        crange = resp.get("ContentRange")
        exact = status == 206 and crange == f"bytes {a}-{b - 1}/{size}" and length == b - a
        whole = status == 200 and a == 0 and b == size and length == size
        if not (exact or whole):
            body.close()
            self._note(refused_requests=1)
            self._note_range(digest, a, b, status, 0)
            raise RangeRefused(
                f"shard {digest[:12]}: asked for bytes {a}-{b - 1}, the store answered "
                f"{status} with Content-Range {crange!r} and Content-Length {length}; "
                "closed unread (no whole-shard fallback)"
            )
        return body, status

    def read(self, digest: str, size: int, a: int, b: int) -> bytes:
        """Bytes ``[a, b)`` of a shard."""
        if not 0 <= a <= b <= size:
            raise ValueError(f"range {a}..{b} outside shard {digest[:12]} of {size} bytes")
        if a == b:
            return b""
        local = self._local_shard(digest, size)
        if local is not None:
            with self._io(local[1]), open(local[0], "rb") as fh:
                fh.seek(a)
                data = fh.read(b - a)
            self._note(**{local[1]: len(data)})
        else:
            body, status = self._object(digest, size, a, b)
            try:
                data = body.read(b - a)
            finally:
                body.close()
            self._note_range(digest, a, b, status, len(data))
        if len(data) != b - a:
            raise OSError(f"short read of shard {digest[:12]}: {len(data)} of {b - a} bytes")
        return data

    def stream(self, digest: str, size: int, a: int, b: int) -> Iterator[bytes]:
        """Bytes ``[a, b)`` of a shard in chunks of at most :data:`STREAM_CHUNK`."""
        if not 0 <= a <= b <= size:
            raise ValueError(f"range {a}..{b} outside shard {digest[:12]} of {size} bytes")
        if a == b:
            return
        got = 0
        local = self._local_shard(digest, size)
        if local is not None:
            with self._io(local[1]), open(local[0], "rb") as fh:
                fh.seek(a)
                while got < b - a:
                    chunk = fh.read(min(STREAM_CHUNK, b - a - got))
                    if not chunk:
                        break
                    got += len(chunk)
                    yield chunk
            self._note(**{local[1]: got})
        else:
            body, status = self._object(digest, size, a, b)
            try:
                for chunk in body.iter_chunks(STREAM_CHUNK):
                    got += len(chunk)
                    if got > b - a:
                        break
                    yield chunk
            finally:
                body.close()
                self._note_range(digest, a, b, status, got)
        if got != b - a:
            raise OSError(f"short read of shard {digest[:12]}: {got} of {b - a} bytes")

    def footer(self, digest: str, size: int) -> dict[str, Any]:
        """The msgpack index ``{keys, samples}`` of one shard."""
        n = min(size, FOOTER_GUESS)
        body = self.read(digest, size, size - n, size)
        if body[-8:] != PACK_MAGIC:
            raise OSError(f"shard {digest[:12]} does not end in {PACK_MAGIC!r}")
        ilen = struct.unpack("<Q", body[-16:-8])[0]
        if ilen + 16 > len(body):
            body = self.read(digest, size, size - 16 - ilen, size - n) + body
        return msgpack.unpackb(body[len(body) - 16 - ilen : -16], raw=False)

    # ── indexes ──
    def index(self, name: str, version: str | None = None) -> DatasetIndex:
        """The index of ``version`` of ``name`` (default: the preview candidate, the
        pin, else refs/latest)."""
        version, m = self.manifest(name, version)
        with self._lock:
            hit = self._indexes.get((name, version))
            lock = self._index_locks.setdefault(name, threading.Lock())
        if hit is not None:
            return hit
        with lock:
            with self._lock:
                hit = self._indexes.get((name, version))
            if hit is not None:
                return hit
            path = INDEX_DIR / f"{name}@{version[:12]}.json"
            idx = None
            if path.is_file():
                with suppress(ValueError, KeyError, TypeError, OSError):
                    idx = DatasetIndex.read(path)
                    if idx.version != version:
                        idx = None
                    else:
                        os.utime(path)
            if idx is None:
                idx = self._build_index(name, version, m)
                INDEX_DIR.mkdir(parents=True, exist_ok=True)
                idx.write(path)
                enforce_cache_cap()
            if len(idx.keys) != m.num_samples:
                raise OSError(
                    f"{name}@{version[:12]}: the shard footers list {len(idx.keys)} samples, "
                    f"the manifest {m.num_samples}"
                )
            with self._lock:
                self._indexes[(name, version)] = idx
            release_memory()
            return idx

    def _pool_map(self, name: str, stage: str, fn: Callable[[Any], Any], items: list[Any]) -> list:
        prog = {"stage": stage, "done": 0, "total": len(items)}
        with self._lock:
            self.progress[name] = prog

        parent_log = getattr(self._tls, "log", None)

        def one(item: Any) -> Any:
            self._tls.log = parent_log  # the reads count toward the request that asked
            out = fn(item)
            with self._lock:
                prog["done"] += 1
            return out

        try:
            with ThreadPoolExecutor(max(1, min(INDEX_WORKERS, len(items)))) as ex:
                return list(ex.map(one, items))
        finally:
            with self._lock:
                self.progress.pop(name, None)

    def _build_index(self, name: str, version: str, m: Any) -> DatasetIndex:
        t0 = time.perf_counter()
        shards = [(s.digest, int(s.size)) for s in m.shards]

        def compact(shard: tuple[str, int]) -> tuple[list[str], list[dict[str, tuple[int, int]]]]:
            """One shard's keys and, per sample, ``{field: (offset, length)}`` of the
            fields :func:`is_indexed_field` keeps."""
            ft = self.footer(*shard)
            keys, samples = ft["keys"], ft["samples"]
            if len(keys) != len(samples):
                raise OSError(
                    f"{name}: shard {shard[0][:12]} lists {len(keys)} keys and "
                    f"{len(samples)} samples"
                )
            kept = [
                {f: (int(v[0]), int(v[1])) for f, v in s.items() if is_indexed_field(f)}
                for s in samples
            ]
            return keys, kept

        parts = self._pool_map(name, "shard indexes", compact, shards)
        keys = [k for ks, _r in parts for k in ks]
        shard_pos = np.concatenate(
            [np.full(len(ks), si, dtype=np.int32) for si, (ks, _r) in enumerate(parts)]
        )
        seen = {f for _ks, kept in parts for s in kept for f in s}
        fields = tuple(
            [f for f in FIELDS if f in seen] + sorted(f for f in seen if f not in FIELDS)
        )
        col = {f: k for k, f in enumerate(fields)}
        ranges = np.full((len(keys), len(fields), 2), -1, dtype=np.int64)
        j = 0
        for _ks, kept in parts:
            for s in kept:
                for f, v in s.items():
                    ranges[j, col[f]] = v
                j += 1
        del parts
        idx = DatasetIndex(
            name=name,
            version=version,
            shards=shards,
            fields=fields,
            keys=keys,
            shard=shard_pos,
            ranges=ranges,
            meta=None,
            build_s=0.0,
        )
        if name in FRAME_META or name in JSON_META:
            source = "_frame" if name in FRAME_META else "meta"

            def read_meta(i: int) -> Any:
                if not idx.has(i, source):
                    return None
                raw = self.read(*_span(idx.locate(i, source)))
                d = json.loads(raw)
                if source == "_frame":
                    d = compact_frame(d["frame"]).get("meta")
                return slim(d)

            idx.meta = self._pool_map(name, "sample metadata", read_meta, list(range(len(keys))))
        idx.build_s = time.perf_counter() - t0
        return idx


def _span(loc: tuple[str, int, int, int]) -> tuple[str, int, int, int]:
    digest, size, off, length = loc
    return digest, size, off, off + length


# ════════════════════════════════════════════════════════════════════════════
# reading one channel of an excerpt
# ════════════════════════════════════════════════════════════════════════════


@dataclass
class Excerpt:
    """One channel of a time span of one sample field, at the native rate, with up
    to ``Span.ctx`` real samples of context on each side (never padding)."""

    x: np.ndarray  # float64: context + excerpt + context
    sr: Fraction
    channels: int
    total: int  # samples per channel of the whole field
    a: int  # first sample of the excerpt in the field
    lo: int  # position of sample ``a`` in ``x``
    n: int  # samples of the excerpt
    nan: int  # non-finite samples set to 0 (context included)
    layout: str  # "npy C order", "npy Fortran order", "wav (ranged)", "wav (whole file)"
    notes: list[str] = field(default_factory=list)

    @property
    def core(self) -> np.ndarray:
        return self.x[self.lo : self.lo + self.n]


@dataclass
class Span:
    """A requested excerpt: start, duration (s of the field; None = default), channel,
    and the context samples to read on each side for the analysis (``ctx(n, sr)``
    of an excerpt of ``n`` samples at ``sr``; None = none)."""

    start_s: float | None
    dur_s: float | None
    ch: int
    ctx: Callable[[int, Fraction], int] | None = None

    def context(self, a: int, b: int, total: int, sr: Fraction) -> tuple[int, int]:
        """``[a0, b0)``: ``[a, b)`` widened by the context, clamped to the field."""
        c = max(0, self.ctx(b - a, sr)) if self.ctx is not None else 0
        return max(0, a - c), min(total, b + c)


def excerpt_bounds(
    total: int, sr: Fraction, span: Span, frame_bytes: int
) -> tuple[int, int, str | None]:
    """``[a, b)`` sample range of the requested excerpt, clamped to the recording,
    and a note when it was shortened to the read caps (``frame_bytes``: bytes that
    must be fetched per sample of the excerpt)."""
    rec_s = total / float(sr)
    dur = min(DEFAULT_DUR_S, rec_s) if span.dur_s is None else min(span.dur_s, MAX_DUR_S, rec_s)
    n = max(1, min(total, int(round(dur * float(sr)))))
    cap = max(1, min(MAX_EXCERPT_SAMPLES, MAX_FETCH_BYTES // max(1, frame_bytes)))
    note = None
    if n > cap:
        note = (
            f"Excerpt shortened from {n / float(sr):.3g} s to {cap / float(sr):.3g} s: one "
            f"request reads at most {MAX_EXCERPT_SAMPLES:,} samples per channel and "
            f"{MAX_FETCH_BYTES // 2**20} MiB of audio ({frame_bytes} B per sample here)."
        )
        n = cap
    a = (total - n) // 2 if span.start_s is None else int(round(span.start_s * float(sr)))
    a = max(0, min(a, total - n))
    return a, a + n, note


#: ``.npy`` audio dtypes read by range: item size and the full-scale divisor of integers.
NPY_AUDIO_DTYPES = {"<f4": None, "<f8": None, "<i2": 2.0**15, "<i4": 2.0**31}


def parse_npy_header(head: bytes) -> tuple[int, dict[str, Any]]:
    """``(data offset, header dict)`` of ``.npy`` bytes starting at ``head``."""
    if head[:6] != b"\x93NUMPY":
        raise OSError("field is not .npy data")
    major = head[6]
    if major == 1:
        hlen, start = struct.unpack("<H", head[8:10])[0], 10
    elif major in (2, 3):
        hlen, start = struct.unpack("<I", head[8:12])[0], 12
    else:
        raise OSError(f"unsupported .npy version {major}")
    if start + hlen > len(head):
        raise OSError("npy header longer than the bytes read")
    hdr = ast.literal_eval(head[start : start + hlen].decode("latin1"))
    return start + hlen, hdr


@dataclass(frozen=True)
class NpyAudio:
    offset: int  # in the field
    dtype: np.dtype
    full_scale: float | None
    channels: int
    total: int
    fortran: bool

    @property
    def contiguous(self) -> bool:
        return self.channels == 1 or not self.fortran

    @property
    def frame_bytes(self) -> int:
        return self.dtype.itemsize * (1 if self.contiguous else self.channels)


def npy_audio(store: Store, idx: DatasetIndex, i: int, field_name: str) -> NpyAudio:
    digest, size, off, length = idx.locate(i, field_name)
    head = store.read(digest, size, off, off + min(length, 4096))
    data0, hdr = parse_npy_header(head)
    descr = hdr.get("descr")
    if descr not in NPY_AUDIO_DTYPES:
        raise ApiError(
            HTTPStatus.UNPROCESSABLE_ENTITY,
            f"{idx.keys[i]}.{field_name}: dtype {descr!r} is not supported "
            f"({', '.join(NPY_AUDIO_DTYPES)})",
        )
    dtype = np.dtype(descr)
    full_scale = NPY_AUDIO_DTYPES[descr]
    shape = tuple(int(v) for v in hdr["shape"])
    fortran = bool(hdr["fortran_order"])
    if len(shape) == 1:
        channels, total = 1, shape[0]
    elif len(shape) == 2:
        channels, total = shape
    else:
        raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, f"unexpected audio shape {shape}")
    if total < 1 or channels < 1 or data0 + dtype.itemsize * channels * total != length:
        raise OSError(f"{idx.keys[i]}.{field_name}: header shape {shape} does not fill {length} B")
    return NpyAudio(data0, dtype, full_scale, channels, total, fortran)


def read_npy_channel(
    store: Store, idx: DatasetIndex, i: int, field_name: str, sr: Fraction, span: Span
) -> Excerpt:
    digest, size, off, _length = idx.locate(i, field_name)
    desc = npy_audio(store, idx, i, field_name)
    data0, descr, full_scale = desc.offset, desc.dtype, desc.full_scale
    item, channels, total, fortran = descr.itemsize, desc.channels, desc.total, desc.fortran
    if not 0 <= span.ch < channels:
        raise ApiError(
            HTTPStatus.BAD_REQUEST, f"channel {span.ch} out of range: the sample has {channels}"
        )
    a, b, note = excerpt_bounds(total, sr, span, desc.frame_bytes)
    a0, b0 = span.context(a, b, total, sr)
    base = off + data0
    if desc.contiguous:
        lo = base + item * (span.ch * total + a0)
        x = np.frombuffer(store.read(digest, size, lo, lo + item * (b0 - a0)), dtype=descr)
        layout = "npy C order" if channels > 1 or not fortran else "npy (one channel)"
    else:
        # Fortran order: (c, t) at t*C + c.
        x = np.empty(b0 - a0, dtype=descr)
        frame = item * channels
        buf = bytearray()
        pos = 0
        for chunk in store.stream(digest, size, base + frame * a0, base + frame * b0):
            buf += chunk
            n = len(buf) // frame
            if n:
                block = np.frombuffer(bytes(buf[: n * frame]), dtype=descr).reshape(n, channels)
                x[pos : pos + n] = block[:, span.ch]
                pos += n
                del buf[: n * frame]
        if pos != b0 - a0 or buf:
            raise OSError(f"{idx.keys[i]}.{field_name}: read {pos} of {b0 - a0} frames")
        layout = "npy Fortran order"
    notes = [note] if note else []
    if full_scale is not None:
        x = x / full_scale
        notes.append(f"Stored as {descr} integers; shown divided by {full_scale:g} (full scale).")
    return _finish(x, sr, channels, total, a, a - a0, b - a, layout, notes)


#: Bytes read first from a WAV field (its header); later chunks cost one more GET each.
WAV_HEAD_BYTES = 16 * 1024
#: RIFF chunks walked before the ``data`` chunk at most.
WAV_MAX_CHUNKS = 64


def wav_layout(
    store: Store, digest: str, size: int, off: int, length: int
) -> tuple[bytes, int, int] | None:
    """``(fmt chunk, absolute data offset, data bytes)`` of a PCM or float WAV
    field read by range, or None when the field is another format."""
    head = store.read(digest, size, off, off + min(length, WAV_HEAD_BYTES))
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        return None

    def get(p: int, n: int) -> bytes:
        if p + n <= len(head):
            return head[p : p + n]
        return store.read(digest, size, off + p, off + min(length, p + n))

    fmt = None
    pos = 12
    for _ in range(WAV_MAX_CHUNKS):
        if pos + 8 > length:
            return None
        hdr = get(pos, 8)
        cid, clen = hdr[:4], struct.unpack("<I", hdr[4:8])[0]
        if cid == b"fmt ":
            if not 16 <= clen <= WAV_HEAD_BYTES:
                return None
            fmt = get(pos + 8, clen)
        elif cid == b"data":
            if fmt is None or len(fmt) < 16:
                return None
            tag, channels, _sr, _rate, align, bits = struct.unpack("<HHIIHH", fmt[:16])
            if tag == 0xFFFE and len(fmt) >= 26:
                tag = struct.unpack("<H", fmt[24:26])[0]
            ok = (tag == 1 and bits in (8, 16, 24, 32)) or (tag == 3 and bits in (32, 64))
            if not ok or channels < 1 or align != channels * (bits // 8):
                return None
            data_len = min(clen, length - pos - 8)
            return fmt, off + pos + 8, data_len - data_len % align
        pos += 8 + clen + (clen & 1)
    return None


def _decode_channel(fh: Any, n: int, ch: int, what: str) -> np.ndarray:
    """Channel ``ch`` of the next ``n`` frames of an open ``soundfile`` handle."""
    x = np.empty(n, dtype=np.float32)
    pos = 0
    while pos < n:
        block = fh.read(min(16384, n - pos), dtype="float32", always_2d=True)
        if not len(block):
            break
        x[pos : pos + len(block)] = block[:, ch]
        pos += len(block)
    if pos != n:
        raise OSError(f"{what}: decoded {pos} of {n} frames")
    return x


#: Block size and block count of :class:`RangedFile`'s read cache.
RANGED_BLOCK = 256 * 1024
RANGED_BLOCKS_KEPT = 8


class RangedFile(io.RawIOBase):
    """A read-only, seekable view of bytes ``[off, off + length)`` of a shard that
    fetches only the aligned blocks ``soundfile`` actually reads, and refuses to
    fetch more than ``budget`` bytes in total."""

    def __init__(
        self,
        store: Store,
        digest: str,
        size: int,
        off: int,
        length: int,
        budget: int | None,
        what: str,
    ) -> None:
        super().__init__()
        self.store, self.digest, self.size = store, digest, size
        self.off, self.length, self.budget, self.what = off, length, budget, what
        self.pos = 0
        self.fetched = 0
        self._blocks: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.length}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def _block(self, k: int) -> bytes:
        hit = self._blocks.pop(k, None)
        if hit is None:
            a = k * RANGED_BLOCK
            b = min(self.length, a + RANGED_BLOCK)
            if self.budget is not None and self.fetched + (b - a) > self.budget:
                raise ApiError(
                    HTTPStatus.UNPROCESSABLE_ENTITY,
                    f"{self.what}: decoding this excerpt would read more than "
                    f"{self.budget:,} B of the file; refused",
                )
            hit = self.store.read(self.digest, self.size, self.off + a, self.off + b)
            self.fetched += b - a
            while len(self._blocks) >= RANGED_BLOCKS_KEPT:
                self._blocks.pop(next(iter(self._blocks)))
        self._blocks[k] = hit  # most recently used last
        return hit

    def read(self, n: int = -1) -> bytes:
        end = self.length if n is None or n < 0 else min(self.length, self.pos + n)
        if self.budget is None and end - self.pos > SPECTRUM_READ_BYTES:
            raise OSError(f"{self.what}: decoder requested an unbounded file read")
        out = bytearray()
        while self.pos < end:
            k, r = divmod(self.pos, RANGED_BLOCK)
            piece = self._block(k)[r : r + end - self.pos]
            out += piece
            self.pos += len(piece)
        return bytes(out)

    def readinto(self, buf: Any) -> int:
        data = self.read(len(buf))
        buf[: len(data)] = data
        return len(data)


def decode_wav_pcm(fmt: bytes, data: bytes, n: int, ch: int, what: str) -> np.ndarray:
    """Decode a bounded range of PCM behind the file's original `fmt` chunk."""
    fpad = fmt + b"\0" * (len(fmt) & 1)
    riff = (
        b"RIFF"
        + struct.pack("<I", 4 + 8 + len(fpad) + 8 + len(data))
        + b"WAVEfmt "
        + struct.pack("<I", len(fmt))
        + fpad
        + b"data"
        + struct.pack("<I", len(data))
    )
    with sf.SoundFile(io.BytesIO(riff + data)) as fh:
        return _decode_channel(fh, n, ch, what)


def read_wav_channel(store: Store, idx: DatasetIndex, i: int, span: Span) -> Excerpt:
    """One channel of a raw audio file field. PCM/float WAV: the header, then only
    the excerpt's bytes, decoded by ``soundfile`` behind a copy of the file's
    ``fmt`` chunk (identical to decoding the whole file). Any other format:
    ``soundfile`` on a seekable ranged view (:class:`RangedFile`) that fetches
    only the blocks the decoder reads, at most :data:`MAX_FETCH_BYTES`."""
    digest, size, off, length = idx.locate(i, "wav")
    what = f"{idx.keys[i]}.wav"
    lay = wav_layout(store, digest, size, off, length)
    if lay is not None:
        fmt, data_off, data_len = lay
        channels, sr_i = struct.unpack("<HI", fmt[2:8])
        align = struct.unpack("<H", fmt[12:14])[0]
        sr, total = Fraction(sr_i), data_len // align
        if total < 1:
            raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, f"{what}: no audio frames")
        if not 0 <= span.ch < channels:
            raise ApiError(
                HTTPStatus.BAD_REQUEST, f"channel {span.ch} out of range: the sample has {channels}"
            )
        a, b, note = excerpt_bounds(total, sr, span, align)
        a0, b0 = span.context(a, b, total, sr)
        data = store.read(digest, size, data_off + a0 * align, data_off + b0 * align)
        x = decode_wav_pcm(fmt, data, b0 - a0, span.ch, what)
        notes = [note] if note else []
        return _finish(x, sr, channels, total, a, a - a0, b - a, "wav (ranged)", notes)
    return read_file_view_channel(store, idx, i, span)


def read_file_view_channel(store: Store, idx: DatasetIndex, i: int, span: Span) -> Excerpt:
    """One channel of a raw audio file field of any ``soundfile`` format, decoded
    through :class:`RangedFile` (only the blocks the decoder reads are fetched)."""
    digest, size, off, length = idx.locate(i, "wav")
    what = f"{idx.keys[i]}.wav"
    view = RangedFile(store, digest, size, off, length, MAX_FETCH_BYTES, what)
    with sf.SoundFile(view) as fh:
        sr, channels, total, fmt = Fraction(fh.samplerate), fh.channels, fh.frames, fh.format
        if not 0 <= span.ch < channels:
            raise ApiError(
                HTTPStatus.BAD_REQUEST, f"channel {span.ch} out of range: the sample has {channels}"
            )
        frame_bytes = max(1, math.ceil(length / max(1, total)))
        a, b, note = excerpt_bounds(total, sr, span, frame_bytes)
        a0, b0 = span.context(a, b, total, sr)
        fh.seek(a0)
        x = _decode_channel(fh, b0 - a0, span.ch, what)
    notes = [note] if note else []
    notes.append(
        f"{fmt} file decoded through a seekable ranged view: {view.fetched:,} of "
        f"{length:,} B fetched."
    )
    return _finish(x, sr, channels, total, a, a - a0, b - a, f"{fmt} (ranged view)", notes)


def _finish(
    x: np.ndarray,
    sr: Fraction,
    channels: int,
    total: int,
    a: int,
    lo: int,
    n: int,
    layout: str,
    notes: list[str],
) -> Excerpt:
    y = np.asarray(x, dtype=np.float64)
    bad = ~np.isfinite(y)
    nan = int(bad[lo : lo + n].sum())  # in the excerpt; context is zeroed too
    if bad.any():
        if not y.flags.writeable:  # float64 straight from the read buffer
            y = y.copy()
        y[bad] = 0.0
    return Excerpt(y, sr, channels, total, a, lo, n, nan, layout, notes)


# ── the AAC track of an MP4 field ──
#: Parsed sample tables kept (``(shard digest, field offset)`` -> :class:`Mp4Audio`).
MP4_TABLES_KEPT = 16
MP4_TABLE_CACHE_BYTES = 64 << 20
#: Concurrent ranged reads of one excerpt's AAC chunks (interleaved with video).
MP4_READ_WORKERS = 8

_MP4_TABLES: dict[tuple[str, int], Mp4Audio] = {}
_MP4_LOCK = threading.Lock()


def mp4_audio(store: Store, digest: str, size: int, off: int, length: int, what: str) -> Mp4Audio:
    """The sound track tables of the MP4 file stored at ``[off, off + length)`` of a
    shard, read by range: the top-level box headers, then the whole ``moov`` box."""
    with _MP4_LOCK:
        hit = _MP4_TABLES.get((digest, off))
    if hit is not None:
        return hit

    def read(a: int, b: int) -> bytes:
        if b - a <= SPECTRUM_READ_BYTES:
            return store.read(digest, size, off + a, off + b)
        return b"".join(
            store.read(digest, size, off + p, off + min(b, p + SPECTRUM_READ_BYTES))
            for p in range(a, b, SPECTRUM_READ_BYTES)
        )

    try:
        track = parse_mp4_audio(read, length)
    except ValueError as exc:
        raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, f"{what}: {exc}") from exc
    with _MP4_LOCK:
        _MP4_TABLES[(digest, off)] = track
        while (
            len(_MP4_TABLES) > MP4_TABLES_KEPT
            or sum(
                v.offsets.nbytes + v.sizes.nbytes + v.starts.nbytes for v in _MP4_TABLES.values()
            )
            > MP4_TABLE_CACHE_BYTES
        ):
            _MP4_TABLES.pop(next(iter(_MP4_TABLES)))
    return track


def read_mp4_channel(store: Store, idx: DatasetIndex, i: int, span: Span) -> Excerpt:
    """One channel of the AAC track of an MP4 field: the sample tables (``moov``),
    then only the AAC frames of the excerpt, its context and one frame before (the
    decoder's overlap), each read by range; wrapped in ADTS headers and decoded by
    the ``ffmpeg`` executable. Times are on the track's presentation clock (the edit
    list's priming removed)."""
    digest, size, off, length = idx.locate(i, "mp4")
    what = f"{idx.keys[i]} (mp4)"
    t = mp4_audio(store, digest, size, off, length, what)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ApiError(
            HTTPStatus.SERVICE_UNAVAILABLE, f"{what}: decoding AAC needs the ffmpeg executable"
        )
    if not 0 <= span.ch < t.channels:
        raise ApiError(
            HTTPStatus.BAD_REQUEST, f"channel {span.ch} out of range: the track has {t.channels}"
        )
    sr, total = Fraction(t.sr), t.total
    # Bytes per decoded sample bound the excerpt like the other readers (float32 PCM).
    a, b, note = excerpt_bounds(total, sr, span, 4 * t.channels)
    a0, b0 = span.context(a, b, total, sr)
    m0, m1 = a0 + t.skip, b0 + t.skip
    first = max(0, int(np.searchsorted(t.starts, m0, side="right")) - 2)
    last = min(len(t.sizes), int(np.searchsorted(t.starts, m1, side="left")))
    want = int(t.sizes[first:last].sum())
    if want > MAX_FETCH_BYTES:
        raise ApiError(
            HTTPStatus.UNPROCESSABLE_ENTITY, f"{what}: {want:,} B of AAC frames exceed the read cap"
        )
    # Audio chunks sit between video chunks: one ranged read each, a few at a time.
    log = store.current()

    def read_run(run: tuple[int, int]) -> tuple[int, int, bytes]:
        store._tls.log = log  # the reads count toward this request
        k, j = run
        data = store.read(
            digest, size, off + int(t.offsets[k]), off + int(t.offsets[j - 1] + t.sizes[j - 1])
        )
        return k, j, data

    adts = bytearray()
    with ThreadPoolExecutor(MP4_READ_WORKERS) as ex:
        for k, j, data in ex.map(read_run, aac_runs(t, first, last)):
            append_adts(adts, t, k, j, data)
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "aac", "-i", "pipe:0"]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]
    proc = subprocess.run(cmd, input=bytes(adts), capture_output=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise ApiError(
            HTTPStatus.UNPROCESSABLE_ENTITY,
            f"{what}: ffmpeg could not decode the AAC frames: {proc.stderr.decode()[-400:]}",
        )
    pcm = np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, t.channels)
    expect = int(t.starts[last] - t.starts[first])
    # The decoder emits whole frames; only the track's last frame may be shorter
    # (its stts duration), and its tail is then cut.
    if len(pcm) != expect and not (last == len(t.sizes) and len(pcm) > expect):
        raise ApiError(
            HTTPStatus.UNPROCESSABLE_ENTITY,
            f"{what}: ffmpeg decoded {len(pcm)} samples from frames holding {expect}; the "
            "excerpt cannot be placed on the track's clock",
        )
    base = int(t.starts[first])
    x = pcm[m0 - base : m1 - base, span.ch]
    notes = [note] if note else []
    notes.append(
        f"AAC track ({t.channels} channel{'s' if t.channels > 1 else ''}, {t.sr} Hz) decoded "
        f"by ffmpeg from {last - first} frames read by range ({want:,} B)"
        + (f"; its edit list drops the first {t.skip} samples (encoder priming)" if t.skip else "")
        + ". Lossy compressed audio: the spectrogram shows the codec's band limit and artefacts. "
        "Decoding starts one frame before the excerpt, so bands the encoder coded as "
        "perceptual noise substitution carry fresh noise of the same level, not the samples "
        "a whole-file decode would give."
    )
    return _finish(x, sr, t.channels, total, a, a - a0, b - a, "AAC in MP4 (ranged)", notes)


def aac_range_runs(t: Mp4Audio, first: int, last: int) -> Iterator[tuple[int, int]]:
    """Preserve MP4 packet boundaries even when one contiguous AAC run is large."""
    for k, j in aac_runs(t, first, last):
        while int(t.offsets[j - 1] + t.sizes[j - 1] - t.offsets[k]) > SPECTRUM_READ_BYTES:
            edge = int(t.offsets[k]) + SPECTRUM_READ_BYTES
            stop = k + int(np.searchsorted(t.offsets[k:j], edge, side="right")) - 1
            if stop <= k:
                raise OSError("AAC packet exceeds the range read limit")
            yield k, stop
            k = stop
        yield k, j


def spectrum_aac_chunks(
    store: Store, digest: str, size: int, off: int, t: Mp4Audio, a: int, b: int, ch: int, what: str
) -> Generator[np.ndarray, None, None]:
    """Decode a continuous AAC stream, without video or full-track PCM buffers."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, f"{what}: decoding AAC needs ffmpeg")
    m0, m1 = a + t.skip, b + t.skip
    first = max(0, int(np.searchsorted(t.starts, m0, side="right")) - 2)
    last = min(len(t.sizes), int(np.searchsorted(t.starts, m1, side="left")))
    log = store.current()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-xerror",
        "-threads",
        "1",
        "-f",
        "aac",
        "-i",
        "pipe:0",
        "-filter_threads",
        "1",
        "-af",
        f"pan=mono|c0=c{ch}",
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    failures: list[Exception] = []

    def fetch(run: tuple[int, int]) -> tuple[int, int, bytes]:
        store._tls.log = log
        k, j = run
        lo = off + int(t.offsets[k])
        hi = off + int(t.offsets[j - 1] + t.sizes[j - 1])
        return k, j, store.read(digest, size, lo, hi)

    with (
        tempfile.TemporaryFile() as err,
        subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err) as proc,
    ):
        assert proc.stdin is not None and proc.stdout is not None
        stdin = proc.stdin

        def feed() -> None:
            try:
                with stdin, ThreadPoolExecutor(MP4_READ_WORKERS) as pool:
                    runs = aac_range_runs(t, first, last)
                    while batch := list(islice(runs, MP4_READ_WORKERS)):
                        for k, j, payload in pool.map(fetch, batch):
                            adts = bytearray()
                            append_adts(adts, t, k, j, payload)
                            stdin.write(adts)
            except Exception as exc:
                failures.append(exc)

        writer = threading.Thread(target=feed)
        writer.start()
        try:
            prefix = m0 - int(t.starts[first])
            if len(proc.stdout.read(4 * prefix)) == 4 * prefix:
                for p in range(a, b, FFT_BLOCK):
                    count = min(b - p, FFT_BLOCK)
                    data = proc.stdout.read(4 * count)
                    if len(data) != 4 * count:
                        break
                    yield np.frombuffer(data, dtype="<f4")
                else:
                    # AAC emits whole frames; the last frame's container duration
                    # may be shorter than its decoded extent.
                    tail = int(t.starts[last]) - m1
                    allowed = tail + (1024 if last == len(t.sizes) else 0)
                    rest = len(proc.stdout.read(4 * (allowed + 1)))
                    if rest % 4 == 0 and tail <= rest // 4 <= allowed:
                        writer.join()
                        if proc.wait() == 0 and not failures:
                            return
        finally:
            if proc.poll() is None:
                proc.kill()
            writer.join()
        if failures and not isinstance(failures[0], BrokenPipeError):
            raise failures[0]
        err.seek(max(0, err.seek(0, io.SEEK_END) - 400))
        detail = err.read().decode(errors="replace").strip()
        raise ApiError(
            HTTPStatus.UNPROCESSABLE_ENTITY,
            f"{what}: AAC did not decode to the expected sample range on the track clock"
            + (f": {detail}" if detail else ""),
        )


def frame_info(store: Store, idx: DatasetIndex, i: int) -> dict[str, Any] | None:
    """The compact ``_frame`` of a ``tdframe-v1`` sample, or None."""
    if not idx.has(i, "_frame"):
        return None
    d = json.loads(store.read(*_span(idx.locate(i, "_frame"))))
    return compact_frame(d["frame"])


def frame_entry(frame: dict[str, Any] | None, path: str) -> Any:
    """The entry at ``/``-joined ``path`` of a compact ``_frame`` (None if absent)."""
    node: Any = frame
    for part in path.split("/"):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def grid_sr(frame: dict[str, Any] | None, field_name: str) -> Fraction | None:
    try:
        t = frame_entry(frame, field_name)["indexes"]["time"]  # type: ignore[index]
    except (KeyError, TypeError):
        return None
    if t.get("type") != "grid":
        return None
    return Fraction(int(t["sr_num"]), int(t.get("sr_den", 1)))


def frame_signals(node: dict[str, Any], prefix: str = "") -> Iterator[tuple[str, dict[str, Any]]]:
    """``(path, Series descriptor)`` of every Series of a compact ``_frame``, nested
    Frames included (``meta`` excluded)."""
    for key, entry in node.items():
        if key == "meta" or not isinstance(entry, dict):
            continue
        path = prefix + key
        if "dims" in entry and isinstance(entry.get("indexes"), dict):
            yield path, entry
        else:
            yield from frame_signals(entry, path + "/")


@dataclass(frozen=True)
class Role:
    """One audio Series of a Frame: its field path, rate, samples per channel and
    the recording time of its first sample (grid ``t_start``, seconds)."""

    path: str
    sr: Fraction
    samples: int
    t0: float
    dims: tuple[str | None, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sr": float(self.sr),
            "samples": self.samples,
            "t0_s": self.t0,
            "duration_s": self.samples / float(self.sr),
            "dims": list(self.dims),
        }


def audio_roles(frame: dict[str, Any] | None, idx: DatasetIndex, i: int) -> list[Role]:
    """Every audio Series of sample ``i`` that can be played: an audio field
    (:func:`is_audio_field`) stored with this sample, on a sample-rate grid, time
    last, one or two dimensions. ``audio`` first, then in path order."""
    out = []
    for path, e in frame_signals(frame or {}):
        t = e["indexes"].get("time")
        dims = tuple(e["dims"])
        if (
            not is_audio_field(path)
            or not idx.has(i, path)
            or not isinstance(t, dict)
            or t.get("type") != "grid"
            or not 1 <= len(dims) <= 2
            or dims[-1] != "time"
        ):
            continue
        sr = Fraction(int(t["sr_num"]), int(t.get("sr_den", 1)))
        t0 = int(t.get("t_start_ticks", 0)) / TICKS_PER_S
        out.append(Role(path, sr, int(t.get("size", 0)), t0, dims))
    out.sort(key=lambda r: (r.path != "audio", r.path))
    return out


def sample_audio_fields(
    tracks: str, idx: DatasetIndex, i: int, frame: dict[str, Any] | None, role: str | None
) -> tuple[list[Role], list[tuple[str, str]]]:
    """Underlying waveform fields in render order; SE noise is derived separately."""
    if tracks == "se":
        if not idx.has(i, "mixture") and not idx.has(i, "target"):
            return [], []
        if not idx.has(i, "mixture") or not idx.has(i, "target"):
            raise ApiError(
                HTTPStatus.UNPROCESSABLE_ENTITY, "SE sample is missing mixture or target"
            )
        return [], [("Mixture", "mixture"), ("Clean speech (target)", "target")]
    if idx.has(i, "wav"):
        return [], [("Audio", "wav")]
    if idx.has(i, "mp4"):
        return [], [("AAC audio track of the MP4", "mp4")]
    roles = audio_roles(frame, idx, i)
    if not roles:
        return [], []
    paths = [r.path for r in roles]
    if role is not None and role not in paths:
        raise ApiError(
            HTTPStatus.BAD_REQUEST,
            f"{idx.keys[i]} has no audio role {role!r} (roles: {', '.join(paths)})",
        )
    path = role or paths[0]
    return roles, [(path, path)]


@dataclass(frozen=True)
class SpectrumSource:
    sr: Fraction
    t0: Fraction
    total: int
    channels: int
    chunks: Callable[[int, int, int], Generator[np.ndarray, None, None]]


def spectrum_chunk_size(frame_bytes: int) -> int:
    if not 0 < frame_bytes <= SPECTRUM_READ_BYTES:
        raise ApiError(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "one audio frame exceeds the read budget"
        )
    return min(FFT_BLOCK, SPECTRUM_READ_BYTES // frame_bytes)


def spectrum_source(
    store: Store, idx: DatasetIndex, i: int, frame: dict[str, Any] | None, field_name: str
) -> SpectrumSource:
    """Open one exact source field, with bounded sample/byte blocks and no excerpt caps."""
    digest, size, off, length = idx.locate(i, field_name)
    what = f"{idx.keys[i]}.{field_name}"
    if field_name == "mp4":
        t = mp4_audio(store, digest, size, off, length, what)

        def aac(a: int, b: int, ch: int) -> Generator[np.ndarray, None, None]:
            return spectrum_aac_chunks(store, digest, size, off, t, a, b, ch, what)

        return SpectrumSource(Fraction(t.sr), Fraction(str(t.delay_s)), t.total, t.channels, aac)

    if field_name == "wav":
        lay = wav_layout(store, digest, size, off, length)
        if lay is not None:
            fmt, data_off, data_len = lay
            channels, sr_i = struct.unpack("<HI", fmt[2:8])
            align = struct.unpack("<H", fmt[12:14])[0]
            step = spectrum_chunk_size(align)

            def pcm(a: int, b: int, ch: int) -> Generator[np.ndarray, None, None]:
                for p in range(a, b, step):
                    q = min(p + step, b)
                    x = store.read(digest, size, data_off + p * align, data_off + q * align)
                    yield decode_wav_pcm(fmt, x, q - p, ch, what)

            return SpectrumSource(Fraction(sr_i), Fraction(0), data_len // align, channels, pcm)

        view = RangedFile(store, digest, size, off, length, None, what)
        with sf.SoundFile(view) as fh:
            sr_i, total, channels = fh.samplerate, fh.frames, fh.channels
        step = spectrum_chunk_size(4 * channels)

        def decoded(a: int, b: int, ch: int) -> Generator[np.ndarray, None, None]:
            view.seek(0)
            with sf.SoundFile(view) as fh:
                if fh.seek(a) != a:
                    raise OSError(f"{what}: decoder could not seek to sample {a}")
                for p in range(a, b, step):
                    yield _decode_channel(fh, min(step, b - p), ch, what)

        return SpectrumSource(Fraction(sr_i), Fraction(0), total, channels, decoded)

    sr = grid_sr(frame, field_name)
    if sr is None:
        raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, f"{what}: no sample-rate grid in _frame")
    t_ix = frame_entry(frame, field_name)["indexes"]["time"]
    t0 = Fraction(int(t_ix.get("t_start_ticks", 0)), TICKS_PER_S)
    desc = npy_audio(store, idx, i, field_name)
    stride = desc.frame_bytes
    step = spectrum_chunk_size(stride)

    def npy(a: int, b: int, ch: int) -> Generator[np.ndarray, None, None]:
        base = off + desc.offset + (ch * desc.total * stride if desc.contiguous else 0)
        for p in range(a, b, step):
            q = min(p + step, b)
            data = store.read(digest, size, base + p * stride, base + q * stride)
            y = np.frombuffer(data, dtype=desc.dtype)
            if not desc.contiguous:
                y = y[ch :: desc.channels]
            if desc.full_scale is None:
                yield y.astype(np.float32, copy=False)
            else:
                yield np.multiply(y, 1.0 / desc.full_scale, dtype=np.float32)

    return SpectrumSource(sr, t0, desc.total, desc.channels, npy)


def spectrum_track_chunks(
    sources: list[SpectrumSource], a: int, b: int, ch: int
) -> Generator[np.ndarray, None, None]:
    """Read one waveform, or subtract two tracks on their shared native grid."""
    with closing(sources[0].chunks(a, b, ch)) as first:
        if len(sources) == 1:
            for x in first:
                good = np.isfinite(x)
                yield x if good.all() else np.where(good, x, 0)
        else:
            with closing(sources[1].chunks(a, b, ch)) as second:
                # One field may be interleaved or have a different stored type.
                x, y = next(first, None), next(second, None)
                while x is not None and y is not None:
                    n = min(len(x), len(y))
                    u, v = x[:n], y[:n]
                    yield np.where(np.isfinite(u), u, 0) - np.where(np.isfinite(v), v, 0)
                    x = x[n:] if n < len(x) else next(first, None)
                    y = y[n:] if n < len(y) else next(second, None)
                if x is not None or y is not None:
                    raise OSError("SE mixture and target decoded to different sample lengths")


#: Metadata key fragments of per-channel sample indexes of an audio field, counted from
#: the recording start: the exclusive end of the recorded samples, and the first one.
VALID_LENGTH_WORDS = ("channel_frames", "valid")
START_WORDS = ("start_samples",)


def channel_index_lists(
    meta: Any, channels: int, words: tuple[str, ...], path: str = "meta"
) -> list[tuple[str, list[int]]]:
    """``(path, values)`` of every metadata list of ``channels`` integers (or a
    ``;``/``,``-separated string of them) whose key contains one of ``words``
    (per-channel sample indexes, as the source builders record them)."""
    out: list[tuple[str, list[int]]] = []
    if isinstance(meta, dict):
        for k, v in meta.items():
            p = f"{path}.{k}"
            if any(w in str(k).lower() for w in words):
                if isinstance(v, str) and re.fullmatch(r"\d+([;,]\d+)*", v):
                    v = [int(s) for s in re.split(r"[;,]", v)]
                if (
                    isinstance(v, list)
                    and len(v) == channels
                    and all(isinstance(n, int) and not isinstance(n, bool) for n in v)
                ):
                    out.append((p, v))
                    continue
            out.extend(channel_index_lists(v, channels, words, p))
    return out


def key_owner(path: str, others: set[str]) -> str:
    """The audio role a metadata key belongs to: the longest of the other roles'
    names it contains (``additional_audio`` before ``audio``), else ``audio``."""
    named = [o for o in others if o in path]
    return max(named, key=len) if named else "audio"


#: Metadata key fragments of per-channel string lists (one string per row): names,
#: and notes shown with the selected channel (e.g. a clock caveat; empty = none).
CHANNEL_NAME_WORDS = ("channel_names",)
CHANNEL_NOTE_WORDS = ("channel_notes",)


def channel_name_lists(
    meta: Any, channels: int, words: tuple[str, ...] = CHANNEL_NAME_WORDS, path: str = "meta"
) -> list[tuple[str, list[str]]]:
    """``(path, strings)`` of every metadata list of ``channels`` strings whose key
    contains one of ``words``."""
    out: list[tuple[str, list[str]]] = []
    if isinstance(meta, dict):
        for k, v in meta.items():
            p = f"{path}.{k}"
            if (
                any(w in str(k).lower() for w in words)
                and isinstance(v, list)
                and len(v) == channels
                and all(isinstance(s, str) for s in v)
            ):
                out.append((p, v))
            else:
                out.extend(channel_name_lists(v, channels, words, p))
    return out


def channel_labels(
    frame: dict[str, Any] | None, role: str, meta: Any, channels: int, others: set[str]
) -> tuple[list[str], str] | None:
    """Names of the rows of audio role ``role`` and where they come from: the label
    index of its channel dimension; else a top-level metadata key that names the role
    directly (``channel_labels``/``channel_names`` for ``audio``,
    ``<role>_labels``/``<role>_channel_labels``/``<role>_channel_names`` otherwise);
    else any ``*channel_names`` list of the right length (a list whose key names
    another role belongs to that role)."""
    e = frame_entry(frame, role)
    dims = e.get("dims") if isinstance(e, dict) else None
    if dims and len(dims) == 2 and dims[0] is not None:
        ix = (e.get("indexes") or {}).get(dims[0])
        if isinstance(ix, dict) and ix.get("type") == "label":
            labels = [str(s) for s in ix.get("labels", [])]
            if len(labels) == channels:
                return labels, f"`{role}` dimension `{dims[0]}` labels"
    leaf = role.rsplit("/", 1)[-1]
    direct = (
        ("channel_labels", "channel_names")
        if leaf == "audio"
        else (f"{leaf}_labels", f"{leaf}_channel_labels", f"{leaf}_channel_names")
    )
    if isinstance(meta, dict):
        for k in direct:
            v = meta.get(k)
            if isinstance(v, list) and len(v) == channels and all(isinstance(s, str) for s in v):
                return v, f"`meta.{k}`"
    for path, names in channel_name_lists(meta, channels):
        if key_owner(path, others) == leaf:
            return names, f"`{path}`"
    return None


def series_summary(frame: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Signal paths and clocks from ``_frame`` alone, including nested telemetry."""
    out = []
    for name, e in frame_signals(frame or {}):
        idx = []
        for dim, ix in e["indexes"].items():
            kind = ix.get("type")
            if kind == "grid":
                rate = int(ix["sr_num"]) / int(ix.get("sr_den", 1))
                idx.append(f"{dim}: {rate:g} Hz grid, {int(ix.get('size', 0)):,} points")
            elif kind == "stamps":
                idx.append(f"{dim}: own timestamps")
            elif kind == "spans":
                idx.append(f"{dim}: spans")
            else:
                idx.append(f"{dim}: {kind}")
        out.append({"name": name, "dims": e["dims"], "index": "; ".join(idx)})
    return out


#: Metadata key fragments that document a filter or band limit of the recording chain.
BAND_WORDS = (
    "highpass",
    "high_pass",
    "lowpass",
    "low_pass",
    "cutoff",
    "bandwidth",
    "passband",
    "frequency_response",
    "frequency_note",
    "freq_response",
    "filter",
)


def band_evidence(meta: Any, path: str = "meta") -> list[str]:
    """``path: value`` of every metadata entry whose key names a filter or band
    limit (what the source documents; nothing is inferred)."""
    out: list[str] = []
    if isinstance(meta, dict):
        for k, v in meta.items():
            p = f"{path}.{k}"
            if any(w in str(k).lower() for w in BAND_WORDS) and not isinstance(v, dict):
                out.append(f"{p}: {v}")
            else:
                out.extend(band_evidence(v, p))
    return out


def first_sample_info(store: Store, idx: DatasetIndex) -> dict[str, Any] | None:
    """Sample rate and channel count of the first sample with audio, read from its
    headers (for datasets whose manifest does not state them)."""
    audio = idx.audio_fields
    i = next((j for j in range(len(idx.keys)) if any(idx.has(j, f) for f in audio)), None)
    if i is None:
        return None
    try:
        if idx.has(i, "wav"):
            digest, size, off, length = idx.locate(i, "wav")
            head = store.read(digest, size, off, off + min(length, 65536))
            with sf.SoundFile(io.BytesIO(head)) as fh:
                sr, channels = float(fh.samplerate), fh.channels
        else:
            name = next(f for f in audio if idx.has(i, f))
            grid = grid_sr(frame_info(store, idx, i), name)
            digest, size, off, length = idx.locate(i, name)
            head = store.read(digest, size, off, off + min(length, 4096))
            shape = parse_npy_header(head)[1]["shape"]
            sr = float(grid) if grid is not None else None
            channels = 1 if len(shape) == 1 else int(shape[0])
    except Exception as exc:  # informative only: the entry still lists its rows
        return {"key": idx.keys[i], "error": f"{type(exc).__name__}: {exc}"}
    return {"key": idx.keys[i], "sample_rate": sr, "channels": channels}


# ════════════════════════════════════════════════════════════════════════════
# clips and spectrograms
# ════════════════════════════════════════════════════════════════════════════


def resample_excerpt(
    x: np.ndarray, lo: int, n: int, sr: Fraction, out: Fraction
) -> tuple[np.ndarray, int, int]:
    """``x`` (an excerpt of ``n`` samples at ``lo`` within its context) resampled
    from ``sr`` to ``out`` with ``scipy.signal.resample_poly`` (its default Kaiser
    anti-aliasing filter), and the excerpt's position and length at ``out``. The
    context is resampled too, so the filter's edges fall outside the excerpt."""
    if out == sr:
        return x, lo, n
    r = out / sr
    y = signal.resample_poly(x, r.numerator, r.denominator)
    lo2 = min(len(y), int(round(lo * r)))
    return y, lo2, max(0, min(len(y) - lo2, int(round(n * r))))


def level_dbfs(v: float) -> float | None:
    return 20.0 * math.log10(v) if v > 0.0 else None


def stft_frame(n: int, sr: float, frame_s: float | None) -> int:
    """STFT frame (samples) for an excerpt of ``n`` samples at ``sr``: ``frame_s`` when
    the request sets it, else :data:`SPEC_FRAME_S` or 1/:data:`SPEC_AUTO_DIV` of a
    shorter excerpt; at least :data:`SPEC_MIN_FRAME` samples."""
    if frame_s is None:
        frame_s = min(SPEC_FRAME_S, n / sr / SPEC_AUTO_DIV)
    return max(SPEC_MIN_FRAME, int(round(frame_s * sr)))


@dataclass
class Spec:
    """An STFT of one excerpt: bin frequencies, frame centres (s from the excerpt's
    first sample), dB (bins, frames) float32 with NaN columns where the frame runs
    past the recorded samples, frame and hop (samples), and the mean power per bin
    over the complete frames in dB (None when there is none)."""

    f: np.ndarray
    t: np.ndarray
    s_db: np.ndarray
    frame: int
    hop: int
    mean_db: np.ndarray | None
    complete: np.ndarray  # (frames,) bool


def spectrogram_db(x: np.ndarray, lo: int, n: int, sr: float, frame: int) -> Spec:
    """The module recipe on the excerpt ``x[lo : lo + n]``: Hann frames of ``frame``
    samples, hop ``frame // SPEC_HOP_DIV``, centred on the excerpt's samples from the
    first one. A frame is computed from the real samples around the excerpt
    (``x`` carries them as context); a frame that would need samples before the
    start or after the end of the recording is left blank (NaN), never padded.
    Computed :data:`SPEC_CHUNK_FRAMES` frames at a time (frames are independent:
    no detrending), so a long excerpt never holds the whole complex STFT."""
    hop = max(1, frame // SPEC_HOP_DIV)
    n_frames = max(1, (n - 1) // hop + 1)
    starts = lo + np.arange(n_frames) * hop - frame // 2
    complete = (starts >= 0) & (starts + frame <= len(x))
    pre = max(0, -int(starts[0]))
    post = max(0, int(starts[-1]) + frame - len(x))
    xp = np.concatenate([np.zeros(pre), x, np.zeros(post)]) if pre or post else x
    starts = starts + pre
    s_db = np.empty((frame // 2 + 1, n_frames), dtype=np.float32)
    power = np.zeros(frame // 2 + 1)
    f = np.fft.rfftfreq(frame, 1.0 / sr)
    for k0 in range(0, n_frames, SPEC_CHUNK_FRAMES):
        k1 = min(n_frames, k0 + SPEC_CHUNK_FRAMES)
        f, _t, s = signal.spectrogram(
            xp[starts[k0] : starts[k1 - 1] + frame],
            fs=sr,
            window="hann",
            nperseg=frame,
            noverlap=frame - hop,
            detrend=False,  # pyright: ignore[reportArgumentType]  # scipy is unannotated: detrend inferred str from its default; False is documented
            scaling="spectrum",
            mode="psd",
        )
        if s.shape[1] != k1 - k0:
            raise RuntimeError(f"spectrogram block of {s.shape[1]} frames, expected {k1 - k0}")
        power += s[:, complete[k0:k1]].sum(axis=1)
        s_db[:, k0:k1] = 10.0 * np.log10(np.maximum(s, 1e-30))
    s_db[:, ~complete] = np.nan
    k = int(complete.sum())
    mean_db = 10.0 * np.log10(np.maximum(power / k, 1e-30)) if k else None
    return Spec(f, np.arange(n_frames) * hop / sr, s_db, frame, hop, mean_db, complete)


def spec_f_lo(spec: Spec, sr: float) -> float:
    """Lowest frequency shown: :data:`F_MIN_PLOT`, or the bin spacing of a short frame."""
    return max(F_MIN_PLOT, sr / spec.frame)


def spec_top(spec: Spec, sr: float) -> float | None:
    """The 99.5th percentile of the complete frames' bins from :func:`spec_f_lo` up."""
    keep = spec.f >= spec_f_lo(spec, sr)
    if not keep.any():
        keep = np.ones_like(spec.f, dtype=bool)
    vals = spec.s_db[keep][:, spec.complete]
    return float(np.percentile(vals, SPEC_TOP_PERCENTILE)) if vals.size else None


def pool_rows(
    f: np.ndarray, s_db: np.ndarray, edges: np.ndarray, centres: np.ndarray
) -> np.ndarray:
    """Image rows: the largest bin with ``edges[j] <= f < edges[j+1]``, or the
    bin nearest ``centres[j]`` when the band holds none."""
    lo = np.searchsorted(f, edges[:-1], side="left")
    hi = np.searchsorted(f, edges[1:], side="left")
    near = np.clip(np.searchsorted(f, centres), 1, len(f) - 1)
    near = np.where(np.abs(f[near - 1] - centres) <= np.abs(f[near] - centres), near - 1, near)
    out = np.empty((len(centres), s_db.shape[1]))
    for j in range(len(centres)):
        out[j] = s_db[lo[j] : hi[j]].max(axis=0) if hi[j] > lo[j] else s_db[near[j]]
    return out


def pool_cols(img: np.ndarray) -> np.ndarray:
    """At most :data:`IMAGE_MAX_COLS` columns: the largest of each group of frames
    (a blank frame counts only when its whole group is blank)."""
    k = math.ceil(img.shape[1] / IMAGE_MAX_COLS)
    if k <= 1:
        return img
    pad = (-img.shape[1]) % k
    if pad:
        img = np.concatenate([img, np.repeat(img[:, -1:], pad, axis=1)], axis=1)
    return np.fmax.reduce(img.reshape(img.shape[0], -1, k), axis=2)


LOG_TICKS = (50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000)
#: Upper limit of human hearing, marked on the mean-spectrum panel of high-rate excerpts.
HEARING_HZ = 20000.0


def _hz(v: float) -> str:
    return f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"


def spectrogram_pngs(
    spec: Spec,
    sr: float,
    n_samples: int,
    t0: float,
    title: str,
    scale: tuple[float, float],
    out_stem: Path,
) -> tuple[dict[str, float], dict[str, list[float]]]:
    """Write ``<stem>-log.png`` and ``<stem>-linear.png`` of ``spec`` (from
    :func:`spectrogram_db`): the spectrogram, and beside it on the same frequency
    axis the mean power per FFT bin (not pooled into image rows). ``t0`` is the
    recording time of the excerpt's first sample. Returns timings and the
    actual time-frequency axes positions in image fractions (top-left origin)."""
    nyq = sr / 2.0
    f_lo = spec_f_lo(spec, sr)
    half = spec.hop / (2.0 * sr)
    x_extent = (t0 + float(spec.t[0]) - half, t0 + float(spec.t[-1]) + half)
    cmap = matplotlib.colormaps["magma"].with_extremes(bad="#d4d4d8")
    band = spec.f >= f_lo
    times = {}
    axes = {}
    edges_inclusive = 1.0 + 1e-9
    for mode in ("log", "linear"):
        tic = time.perf_counter()
        if mode == "log":
            edges = np.geomspace(f_lo, nyq * edges_inclusive, IMAGE_ROWS + 1)
            centres = np.sqrt(edges[:-1] * edges[1:])
            y_extent = (math.log10(f_lo), math.log10(nyq))
            fy = np.log10(spec.f[band])
        else:
            edges = np.linspace(f_lo, nyq * edges_inclusive, IMAGE_ROWS + 1)
            centres = 0.5 * (edges[:-1] + edges[1:])
            y_extent = (f_lo, nyq)
            fy = spec.f[band]
        img = pool_cols(pool_rows(spec.f, spec.s_db, edges, centres))
        fig = Figure(figsize=FIG_SIZE_IN, dpi=DPI, layout="constrained")
        gs = fig.add_gridspec(1, 2, width_ratios=(7, 1))
        ax = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1], sharey=ax)
        im = ax.imshow(
            img,
            origin="lower",
            aspect="auto",
            extent=(*x_extent, *y_extent),
            cmap=cmap,
            vmin=scale[0],
            vmax=scale[1],
            interpolation="nearest",
        )
        ax.set_xlim(t0, t0 + n_samples / sr)
        ax.set_ylim(*y_extent)
        if mode == "log":
            ticks = [v for v in LOG_TICKS if f_lo <= v <= nyq]
            ax.yaxis.set_major_locator(FixedLocator([math.log10(v) for v in ticks]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: _hz(10.0**v)))
            ax.set_ylabel("Frequency (Hz, logarithmic)")
        else:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: _hz(v)))
            ax.set_ylabel("Frequency (Hz, linear)")
        ax.set_xlabel("Time in recording (s)")
        ax.set_title(title, loc="left", fontsize=9)
        if spec.mean_db is not None:
            m = spec.mean_db[band]
            ax2.plot(m, fy, color="#1f2937", lw=0.6)
            ax2.set_xlim(max(scale[1] - 120.0, min(scale[0], float(np.min(m)) - 3.0)), scale[1])
        if sr > PLAY_SR:
            yh = math.log10(HEARING_HZ) if mode == "log" else HEARING_HZ
            ax2.axhline(yh, color="#2563eb", lw=0.8, ls=":")
            ax2.text(
                0.03,
                yh,
                "20 kHz",
                color="#2563eb",
                fontsize=7,
                ha="left",
                va="bottom",
                transform=ax2.get_yaxis_transform(),
            )
        ax2.tick_params(labelleft=False, labelsize=7)
        ax2.set_xlabel("mean dB", fontsize=8)
        ax2.grid(alpha=0.3, lw=0.5)
        bar = fig.colorbar(im, ax=[ax, ax2], pad=0.01, fraction=0.03)
        bar.set_label("dB re full scale²")
        path = out_stem.with_name(f"{out_stem.name}-{mode}.png")
        tmp = path.with_suffix(f".tmp{threading.get_ident()}.png")
        fig.savefig(tmp, dpi=DPI, pil_kwargs={"compress_level": 3})
        x0, y0, w, h = ax.get_position().bounds
        axes[mode] = [x0, 1.0 - y0 - h, w, h]
        tmp.replace(path)
        times[mode] = time.perf_counter() - tic
    return times, axes


def write_wav(path: Path, x: np.ndarray, sr: int, gain_db: float) -> None:
    g = 10.0 ** (gain_db / 20.0)
    pcm = np.clip(np.rint(x * g * 32767.0), -32768, 32767).astype("<i2")
    tmp = path.with_suffix(f".tmp{threading.get_ident()}")
    with wave.open(str(tmp), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sr)
        out.writeframes(pcm.tobytes())
    tmp.replace(path)


def relabelled_wav(data: bytes, sr: int) -> bytes:
    """A 16-bit mono WAV written by :func:`write_wav` with its header rate set to
    ``sr``: the same samples played at another rate (time expansion), no resampling."""
    if data[:4] != b"RIFF" or data[8:16] != b"WAVEfmt " or data[36:40] != b"data":
        raise ApiError(HTTPStatus.INTERNAL_SERVER_ERROR, "cached clip is not a plain WAV")
    return data[:24] + struct.pack("<II", sr, sr * 2) + data[32:]


CACHE_LOCK = threading.Lock()


def enforce_cache_cap() -> dict[str, int]:
    """Hold the whole cache under :data:`CACHE_CAP_BYTES` and its indexes and
    manifests under :data:`INDEX_CAP_BYTES`, deleting least recently used files
    (clips, images and sample records before indexes and manifests; any other
    file last); annotation databases apart, under :data:`ANNOT_CAP_BYTES` (the most
    recently used one always stays). Returns the usage after eviction."""
    with CACHE_LOCK:
        groups: dict[str, list[tuple[float, int, Path]]] = {
            "art": [],
            "meta": [],
            "other": [],
            "annot": [],
        }
        for p in CACHE_DIR.rglob("*"):
            with suppress(OSError):
                st = p.stat()
                if not p.is_file():
                    continue
                kind = (
                    "art"
                    if p.parent in (CLIP_DIR, SPEC_DIR, SAMPLE_DIR)
                    else "meta"
                    if p.parent in (INDEX_DIR, MANIFEST_DIR)
                    else "annot"
                    if p.parent == ANNOT_DIR
                    else "other"
                )
                groups[kind].append((st.st_mtime, st.st_size, p))
        sizes = {k: sum(s for _m, s, _p in v) for k, v in groups.items()}

        def evict(kind: str, over: Callable[[], bool], keep: int = 0) -> None:
            for _mtime, size, p in sorted(groups[kind])[: len(groups[kind]) - keep]:
                if not over():
                    return
                with suppress(OSError):
                    p.unlink()
                    sizes[kind] -= size

        evict("annot", lambda: sizes["annot"] > ANNOT_CAP_BYTES, keep=1)
        evict("meta", lambda: sizes["meta"] > INDEX_CAP_BYTES)
        page = ("art", "meta", "other")
        for kind in page:
            evict(kind, lambda: sum(sizes[k] for k in page) > CACHE_CAP_BYTES)
        return {
            "bytes": sum(sizes[k] for k in page),
            "cap_bytes": CACHE_CAP_BYTES,
            "index_bytes": sizes["meta"],
            "index_cap_bytes": INDEX_CAP_BYTES,
            "annotation_bytes": sizes["annot"],
            "annotation_cap_bytes": ANNOT_CAP_BYTES,
        }


# ════════════════════════════════════════════════════════════════════════════
# the catalogue
# ════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Place:
    """Where one sample goes: section and row (each ``(sort key, title)``),
    its label inside the row, the facets the row's order cycles through, row
    flags, an optional row note, and whether the sample is listed without audio
    (a log-only Frame: loading it shows its series and metadata)."""

    section: tuple[Any, str]
    row: tuple[Any, str]
    sample: tuple[Any, str]
    facets: tuple[Any, ...] = ()
    flags: tuple[str, ...] = ()
    note: str | None = None
    section_note: str | None = None
    log_only: bool = False


#: A classifier's verdict for a sample deliberately left out of the browser.
SKIP = "skip"

Classifier = Callable[[str, str, Any, bool], "Place | str | None"]


@dataclass(frozen=True)
class Entry:
    id: str
    family: str
    name: str
    datasets: tuple[str, ...]
    header: str
    july: str
    used: str
    classify: Classifier
    meta_line: Callable[[str, Any], str | None] = lambda key, meta: None
    tracks: str = "audio"  # "audio" or "se" (mixture, target, noise)


def _get(d: Any, *path: str) -> Any:
    for p in path:
        if not isinstance(d, dict):
            return None
        d = d.get(p)
    return d


def _natural(s: str) -> tuple:
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"(\d+)", s))


# ── family 1 ──
DREGON_NOSOURCE = (
    "free-flight_nosource_room1",
    "free-flight_nosource_room2",
    "hovering_nosource_room2",
    "rectangle_nosource_room2",
    "spinning_nosource_room2",
    "updown_nosource_room2",
)
DREGON_SOURCE = (
    "free-flight_speech-low_room1",
    "free-flight_whitenoise-low_room1",
    "free-flight_speech-high_room1",
    "free-flight_whitenoise-high_room1",
)
HELD_OUT = "held-out test recording (paper protocol)"
DREGON_HELD_OUT = frozenset(
    {
        "free-flight_speech-high_room1",
        "free-flight_whitenoise-high_room1",
        "silent-flight_whitenoise-low_room1",
    }
)
DREGON_SECTIONS = (
    "In flight, rotor noise only",
    "In flight with a loudspeaker source",
    "Single motors on the bench",
    "No rotor noise (not a noise source)",
)


def classify_dregon(ds: str, key: str, meta: Any, has_audio: bool) -> Place | None:
    flags = (HELD_OUT,) if key in DREGON_HELD_OUT else ()
    if key in DREGON_NOSOURCE:
        s, r = 0, (DREGON_NOSOURCE.index(key), key)
    elif key in DREGON_SOURCE:
        s, r = 1, (DREGON_SOURCE.index(key), key)
    elif m := re.fullmatch(r"motor_Motor([1-4])_(\d+)", key):
        speed = int(m[2])
        return Place(
            (2, DREGON_SECTIONS[2]),
            (speed, f"motor_Motor{{1..4}}_{speed}: one motor at speed setting {speed}"),
            (int(m[1]), f"Motor{m[1]}"),
        )
    elif key == "motor_allMotors_70":
        s, r = 2, (1000, "motor_allMotors_70: all four motors at speed setting 70")
    elif key == "silent-flight_whitenoise-low_room1":
        s, r = 3, (0, key)
    elif m := re.fullmatch(r"clean_(speech|whitenoise|chirps)_(.+)", key):
        order = ("speech", "whitenoise", "chirps").index(m[1]) + 1
        return Place((3, DREGON_SECTIONS[3]), (order, f"clean_{m[1]}_*"), (_natural(key), key))
    else:
        return None
    return Place((s, DREGON_SECTIONS[s]), r, (0, key), flags=flags)


M100_HELD_OUT = "held-out test recording (paper protocol, since 2026-08-24)"


def classify_m100(ds: str, key: str, meta: Any, has_audio: bool) -> Place | None:
    if ds == "michaels-frames" and key in ("FLY124", "FLY125"):
        return Place((0, "michaels-frames"), (key, key), (0, key))
    if ds == "michaels-test-frames" and key in ("FLY103", "FLY108"):
        return Place((1, "michaels-test-frames"), (key, key), (0, key), flags=(M100_HELD_OUT,))
    return None


M100_NOV_ROWS = {
    "FLY013": "FLY013: bare motors, no propellers",
    "FLY018": "FLY018: propellers",
    "FLY022": "FLY022: propellers",
}


def classify_m100_nov(ds: str, key: str, meta: Any, has_audio: bool) -> Place | None:
    if key not in M100_NOV_ROWS:
        return None
    return Place((0, "Flights"), (key, M100_NOV_ROWS[key]), (0, key))


# ── family 2 ──
AVQ_SECTIONS = {
    "ego_noise_only": (0, "Rotor noise only"),
    "mixture": (1, "Speech and rotor noise recorded together"),
    "source_only": (2, "Speech only, motors off"),
}


def classify_avq(ds: str, key: str, meta: Any, has_audio: bool) -> Place | None:
    section = AVQ_SECTIONS.get(_get(meta, "label", "content"))
    if section is None:
        return None
    throttle = _get(meta, "operating", "throttle_or_speed")
    label = f"{key} · {throttle}" if throttle else key
    return Place(section, (_natural(key), label), (0, key), note=_get(meta, "description"))


def classify_survey(ds: str, key: str, meta: Any, has_audio: bool) -> Place | str | None:
    if not has_audio:
        return SKIP
    m = re.fullmatch(r"raw/noises-(train|test)-drones/(n\d+)", key)
    if m is None:
        return None
    s = (0, "train") if m[1] == "train" else (1, "test")
    return Place(s, (_natural(m[2]), key), (0, key))


def classify_spcup(ds: str, key: str, meta: Any, has_audio: bool) -> Place | None:
    team = _get(meta, "system", "team")
    if team is None:
        return None
    make = _get(meta, "system", "make_model")
    op = _get(meta, "operating") or {}
    cond = op.get("condition")
    mode = op.get("flight_mode")
    rotors = op.get("n_active_rotors")
    ext = _get(meta, "label", "external_source")
    parts = [f"{cond} ({mode})" if mode else str(cond)]
    if rotors is None:
        parts.append("active rotors not stated")
    else:
        parts.append(f"{rotors} rotor" + ("" if rotors == 1 else "s"))
    no_ext = ext in (None, "", "none", False)
    parts.append("no external source" if no_ext else f"external source: {ext}")
    flags = ("no rotor noise",) if op.get("contains_rotor_noise") is False else ()
    return Place(
        (team, f"{team} · {make}" if make else team),
        ((str(cond), str(mode), -(rotors or 0), str(ext)), " · ".join(parts)),
        (_natural(key), key),
        flags=flags,
    )


DAS_MICS = ("mic1_soundskrit", "mic2_8array-down", "mic3_8array-up")


def classify_droneaudioset(ds: str, key: str, meta: Any, has_audio: bool) -> Place | None:
    m = re.fullmatch(r"\d{6}_(.+)", key)
    if m is None:
        return None
    path = m[1].split("__")
    if path[0] == "drone-only-recordings" and len(path) == 5:
        mm = re.fullmatch(r"drone([12])-only", path[1])
        dist = re.fullmatch(r"mic-dist-(\d+)cm", path[2])
        thr = re.fullmatch(r"throttle-(low|high)", path[3])
        f = re.fullmatch(r"(mic\d_[\w-]+?)-(File\d|silence)\.wav", path[4])
        if not (mm and dist and thr and f) or f[1] not in DAS_MICS:
            return None
        return Place(
            (0, "Drone only"),
            (
                (int(mm[1]), thr[1] != "low", int(dist[1]), DAS_MICS.index(f[1])),
                f"drone {mm[1]} · throttle {thr[1]} · microphone distance {dist[1]} cm · {f[1]}",
            ),
            (_natural(f[2]), f[2]),
        )
    if path[0] == "drone-with-source-recordings" and len(path) == 8:
        loud, room, drone, spk, dist, thr, last = path[1:]
        f = re.fullmatch(r"(mic\d_[\w-]+?)-(File\d|silence)\.wav", last)
        if not (
            f
            and re.fullmatch(r"speaker-loudness-\d+db", loud)
            and re.fullmatch(r"room\d", room)
            and re.fullmatch(r"drone[12]", drone)
        ):
            return None
        db = loud.removeprefix("speaker-loudness-").removesuffix("db")
        return Place(
            (1, "Drone with loudspeaker speech (recorded together)"),
            ((int(db), room, drone), f"speaker loudness {db} dB · {room} · {drone}"),
            (key, f"{spk} · {dist} · {thr} · {f[1]} · {f[2]}"),
            facets=(spk, dist, thr, f[1]),
        )
    if path[0] == "source-only-recordings" and len(path) == 6:
        loud, room, spk, dist, last = path[1:]
        f = re.fullmatch(r"(mic\d_[\w-]+?)-(File\d|silence)\.wav", last)
        if not (
            f and re.fullmatch(r"speaker-loudness-\d+db", loud) and re.fullmatch(r"room\d", room)
        ):
            return None
        db = loud.removeprefix("speaker-loudness-").removesuffix("db")
        return Place(
            (2, "Loudspeaker speech only, no drone"),
            ((int(db), room), f"speaker loudness {db} dB · {room}"),
            (key, f"{spk} · {dist} · {f[1]} · {f[2]}"),
            facets=(spk, dist, f[1]),
        )
    if path[0] == "ground-truth-audio" and len(path) == 2:
        return Place((3, "Source files"), (_natural(path[1]), path[1]), (0, key))
    return None


def classify_drone_audio(ds: str, key: str, meta: Any, has_audio: bool) -> Place | str | None:
    if key == "README":
        return SKIP
    rows = (
        "Binary_Drone_Audio/yes_drone",
        "Multiclass_Drone_Audio/bebop_1",
        "Multiclass_Drone_Audio/membo_1",
        "Binary_Drone_Audio/unknown",
        "Multiclass_Drone_Audio/unknown",
    )
    for k, prefix in enumerate(rows):
        if key.startswith(prefix + "/"):
            flags = (
                ("not drone: environmental sounds (ESC-50 file names), white noise, silence",)
                if prefix.endswith("unknown")
                else ()
            )
            return Place((0, "Clips"), (k, prefix), (key, key[len(prefix) + 1 :]), flags=flags)
    return None


def classify_detection(ds: str, key: str, meta: Any, has_audio: bool) -> Place | None:
    m = re.fullmatch(r"\d{6}_(drone|no-drone)-(.+)", key)
    if m is None:
        return None
    return Place((0, "Clips"), (m[1] != "drone", m[1]), (key, key))


# ── family 3 ──
def classify_mimii(ds: str, key: str, meta: Any, has_audio: bool) -> Place | None:
    m = re.fullmatch(
        r"(fan|pump|slider|valve)_snr(-6|0|6)_id_(\d\d)_(normal|abnormal)_(\d{8})", key
    )
    if m is None:
        return None
    snr = int(m[2])
    return Place(
        (("fan", "pump", "slider", "valve").index(m[1]), m[1]),
        ((snr, m[4] != "normal"), f"SNR tier {snr:+d} dB · {m[4]}"),
        (key, key),
        facets=(m[3],),
    )


def classify_mimii_dg(ds: str, key: str, meta: Any, has_audio: bool) -> Place | None:
    m = re.fullmatch(
        r"(bearing|fan|gearbox|slider|valve)_section_(\d\d)_(source|target)_(train|test)_"
        r"(normal|anomaly)_(\d{4})(?:_(.*))?",
        key,
    )
    if m is None:
        return None
    return Place(
        (("bearing", "fan", "gearbox", "slider", "valve").index(m[1]), m[1]),
        ((m[3] != "source", m[5] != "normal"), f"{m[3]} domain · {m[5]}"),
        (key, key),
        facets=(m[2],),
    )


def meta_line_mimii_dg(key: str, meta: Any) -> str | None:
    m = re.fullmatch(r".*_(?:normal|anomaly)_\d{4}(?:_(.*))?", key)
    return f"attributes: {m[1]}" if m and m[1] else "attributes: none in the file name"


AERO_ENGINES = ("Turbofan", "Turboprop", "Piston", "Turboshaft")


def classify_aero(ds: str, key: str, meta: Any, has_audio: bool) -> Place | None:
    cls = _get(meta, "label", "class")
    if cls == 0:
        return Place((0, "Recordings"), (99, "No aircraft (ambient recording)"), (key, key))
    eng = _get(meta, "system", "engine_type")
    if cls != 1 or eng is None:
        return None
    k = AERO_ENGINES.index(eng) if eng in AERO_ENGINES else 50
    return Place((0, "Recordings"), (k, str(eng)), (key, f"{meta_line_aero(key, meta)} ({key})"))


def meta_line_aero(key: str, meta: Any) -> str | None:
    if _get(meta, "label", "class") == 0:
        return "no aircraft (ambient recording)"
    make, model = _get(meta, "system", "make"), _get(meta, "system", "model")
    alt = _get(meta, "operating", "altitude_ft")
    return f"{make or 'make not stated'} {model or 'model not stated'} · altitude {alt} ft"


HUST_STATES = {
    "H": "H: healthy",
    "BF": "BF: bearing fault",
    "BOW": "BOW: bowed rotor",
    "BROKEN": "BROKEN: broken rotor bars",
    "MISAL": "MISAL: misalignment",
    "UNBAL": "UNBAL: voltage unbalance",
}


def classify_hust(ds: str, key: str, meta: Any, has_audio: bool) -> Place | None:
    m = re.fullmatch(r"(H|BF|BOW|BROKEN|MISAL|UNBAL)_(5|10|20|30)HZ", key)
    if m is None:
        return None
    return Place(
        (0, "Health states"),
        (list(HUST_STATES).index(m[1]), HUST_STATES[m[1]]),
        (int(m[2]), f"{m[2]} Hz ({key})"),
    )


KAIST_ROWS = ("0Nm_Normal", "0Nm_BPFI_03", "0Nm_BPFI_10", "0Nm_BPFO_03", "0Nm_BPFO_10")


def classify_kaist(ds: str, key: str, meta: Any, has_audio: bool) -> Place | None:
    if key not in KAIST_ROWS:
        return None
    if key == "0Nm_Normal":
        label = "0Nm_Normal: no bearing fault"
    else:
        _, fault, sev = key.split("_")
        label = f"{key}: bearing fault {fault}, severity code {sev}"
    return Place((0, "Files"), (KAIST_ROWS.index(key), label), (0, key))


HORN_RE = re.compile(r"Dataset__Dataset__(_?)([CJ])_(\d+)_([ABS])_(L|S|V|N\d+)(_?)\.wav")


def classify_horn(ds: str, key: str, meta: Any, has_audio: bool) -> Place | None:
    m = HORN_RE.fullmatch(key)
    if m is None:
        return None
    kind = m[5]
    row = (
        (3, "No horn (N<k>)") if kind.startswith("N") else ("LSV".index(kind), f"Horn, type {kind}")
    )
    return Place((0, "Clips"), row, (_natural(key), key), facets=(m[2], m[4]))


def meta_line_horn(key: str, meta: Any) -> str | None:
    m = HORN_RE.fullmatch(key)
    if m is None:
        return None
    shifted = "shifted clipping window" if (m[1] or m[6]) else "unshifted clipping window"
    return f"device {m[2]} · take {m[3]} · position {m[4]} · {m[5]} · {shifted}"


# ── family 4 ──
def classify_egonoise(ds: str, key: str, meta: Any, has_audio: bool) -> Place | None:
    m = re.fullmatch(r"(dregon|matrice100)_R(\d+p\d+)_A(\d+p\d+)_D(\d+p\d+)_M(\d+)_s(\d+)", key)
    if m is None or not isinstance(meta, dict):
        return None
    rps = meta.get("prescribed_rps")
    vehicle = meta.get("label") or meta.get("drone") or m[1]
    rest = f"altitude {meta.get('altitude')} m · {meta.get('duration')} s · {meta.get('n_mics')} microphones"
    return Place(
        ((m[1]), f"{m[1]}: {vehicle}"),
        ((float(rps or 0), rest), f"rotor speed {rps:g} rev/s · {rest}"),
        (int(m[6]), f"seed {int(m[6])}"),
    )


def classify_flyover(ds: str, key: str, meta: Any, has_audio: bool) -> Place | None:
    if not re.fullmatch(r"V[^_]+_A[^_]+_H[^_]+_Y[^_]+_s\d+", key) or not isinstance(meta, dict):
        return None
    label = (
        f"speed {meta.get('speed')} m/s · altitude {meta.get('altitude')} m · heading "
        f"{meta.get('heading_deg')}° · lateral offset {meta.get('lateral_offset')} m"
    )
    return Place(
        (0, "Flyovers"),
        (
            (
                meta.get("speed"),
                meta.get("altitude"),
                meta.get("heading_deg"),
                meta.get("lateral_offset"),
            ),
            label,
        ),
        (meta.get("seed", 0), f"seed {meta.get('seed')} ({key})"),
    )


# ── family 5 ──
SE_CATEGORIES = ("drone", "mimii", "mimii_dg", "aircraft", "motors", "horns")


def classify_se(ds: str, key: str, meta: Any, has_audio: bool) -> Place | None:
    m = re.fullmatch(r"(drone|mimii|mimii_dg|aircraft|motors|horns)_snr([+-]\d\d)_(\d{4})", key)
    if m is None:
        return None
    snr = int(m[2])
    return Place(
        (SE_CATEGORIES.index(m[1]), m[1]),
        (snr, f"input SNR {snr:+d} dB" if snr else "input SNR 0 dB"),
        (key, key),
    )


_AUDIT_NOISE: dict[str, str] | None = None


def meta_line_se(key: str, meta: Any) -> str | None:
    """Noise source of a ``drone`` validation clip, from ``audit.json`` when it exists."""
    global _AUDIT_NOISE
    if _AUDIT_NOISE is None:
        table: dict[str, str] = {}
        with suppress(OSError, ValueError, AttributeError):
            audit = json.loads((HERE / "audit.json").read_text())
            for rec in audit.get("validation", {}).values():
                if isinstance(rec, dict):
                    table.update(rec.get("per_clip", {}))
        _AUDIT_NOISE = table
    source = _AUDIT_NOISE.get(key)
    return f"noise source (waveform audit): {source}" if source else None


SE_HEADER = (
    "Of the 350 `drone` clips, 101 (28.9 %) have noise that matches loudspeaker speech in "
    "`DroneAudioSet` with no drone. Another 88 (25.1 %) repeat a short clip at the lags "
    "of the tiled `drone_audio` negatives. The other 161 (46.0 %) are attributed to the "
    "two eligible flights (DREGON room 1 and FLY124) by elimination, not by matching "
    "individual flight windows. The `drone` category of `SE-valid-harmonic` has the same counts."
)

FAMILIES = (
    "Project rotor rigs (audio with measured rotor speeds)",
    "Public drone recordings",
    "Machines, motors, aircraft, horns",
    "Simulated rotor noise (auralized by the external auraflow code; not pinned in dload.lock)",
    "Published validation mixtures (what the July numbers were scored on)",
)
FAMILY_BROWSE = (
    "Converted public rotor recordings (grouped by microphone placement, condition and "
    "source-defined subcategory)"
)


# ── browse-key datasets ──
PLACEMENT_TITLES = {
    "onboard": "Onboard microphones",
    "suspended": "Suspended microphone",
    "external": "External microphones",
    "onboard_and_external": "Onboard and external microphones",
    "other": "Other microphone placement",
    "unknown": "Microphone placement unknown",
}
#: Subcategory/condition tokens a source uses to say what kind of audio a row holds,
#: and the row flag each one raises, kept apart: "playback" only says a loudspeaker
#: playback is involved (a UAV recorded over a loudspeaker is a genuine acoustic
#: capture, not a mixture; the source's subcategory says which); "synthetic" and
#: "artificial-mix" mean generated or digitally mixed audio; "derivative" means
#: exported after processing. The word "mixed" alone raises nothing (mixed flight
#: regimes, birds and rotors together, ... are original recordings).
AUDIO_KIND_FLAGS = {
    "playback": "playback (source label)",
    "synthetic": "synthetic / artificial mix (source label)",
    "artificial-mix": "synthetic / artificial mix (source label)",
    "derivative": "derivative (source label)",
}
CHUNK_RE = re.compile(r"c(\d+)")


def browse_parts(key: str) -> tuple[str, str, str, str, int | None] | None:
    """``(placement, condition, subcategory, recording, chunk)`` of a browse-key
    sample key ``<placement>/<condition>/<subcategory>/<recording>[/cNNNN]``."""
    parts = key.split("/")
    if len(parts) < 4 or not all(parts[:4]):
        return None
    placement, condition, sub = (unquote(p) for p in parts[:3])
    rest = parts[3:]
    chunk = None
    if len(rest) > 1 and (m := CHUNK_RE.fullmatch(rest[-1])):
        chunk, rest = int(m[1]), rest[:-1]
    return placement, condition, sub, "/".join(rest), chunk


def audio_kind_flags(*labels: str) -> tuple[str, ...]:
    """The :data:`AUDIO_KIND_FLAGS` raised by tokens of ``labels`` (deduplicated, in order)."""
    out: list[str] = []
    for label in labels:
        for token in re.split(r"[\s_/,;+()]+", label.lower()):
            flag = AUDIO_KIND_FLAGS.get(token)
            if flag is None and "artificial-mix" in token:
                flag = AUDIO_KIND_FLAGS["artificial-mix"]
            if flag is not None and flag not in out:
                out.append(flag)
    return tuple(out)


#: Row flag of browse-key Frames that carry no audio (telemetry or logs only).
LOG_ONLY_FLAG = "log only: no audio"


def classify_browse(ds: str, key: str, meta: Any, has_audio: bool) -> Place | str | None:
    parts = browse_parts(key)
    if parts is None:
        return None
    placement, condition, sub, rec, chunk = parts
    order = list(PLACEMENT_TITLES).index(placement) if placement in PLACEMENT_TITLES else 99
    title = f"{PLACEMENT_TITLES.get(placement, f'Microphone placement: {placement}')} · {condition}"
    flags = audio_kind_flags(sub, condition)
    label = rec if chunk is None else f"{rec} · chunk {chunk}"
    row = sub if has_audio else f"{sub} (log only)"
    return Place(
        (order, title),
        (_natural(row), row),
        ((_natural(rec), -1 if chunk is None else chunk), label),
        facets=(rec,),
        flags=flags if has_audio else (*flags, LOG_ONLY_FLAG),
        log_only=not has_audio,
    )


def meta_line_browse(key: str, meta: Any) -> str | None:
    parts = browse_parts(key)
    if parts is None:
        return None
    placement, condition, sub, rec, chunk = parts
    where = f" · chunk {chunk}" if chunk is not None else ""
    return f"placement {placement} · condition {condition} · subcategory {sub} · recording {rec}{where}"


def browse_entry(name: str, m: Any) -> Entry:
    """The page entry of a pinned browse-key dataset, from its manifest alone."""
    meta = dict(m.meta or {})
    parts = [str(meta["description"])] if meta.get("description") else []
    parts.append(
        "Sections: microphone placement · operating condition; rows: the source-defined "
        "subcategory; all three come from the sample keys, so opening the dataset reads only "
        "the shard footers. A sample's own metadata is read when it is loaded. Each sample is "
        "one whole released take, run or recording file, or an excerpt the source released "
        "separately; the stepper alternates between recordings."
    )
    with suppress(KeyError, TypeError, ValueError):
        sr = float(meta["sample_rate"])  # stated only when uniform across the dataset
        if sr > HIGH_RATE_HZ:
            parts.append(
                f"Native sample rate {sr / 1000:g} kHz. The rate alone does not say how much of "
                "the audible band the hardware captured; a loaded sample shows any band limits "
                "documented in its metadata."
            )
    slug = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()
    return Entry(
        f"browse-{slug}",
        FAMILY_BROWSE,
        name,
        (name,),
        " ".join(parts),
        "Not used by the July F1 runs.",
        "no",
        classify_browse,
        meta_line=meta_line_browse,
    )


ENTRIES: tuple[Entry, ...] = (
    Entry(
        "dregon",
        FAMILIES[0],
        "DREGON",
        ("DREGON-frames",),
        "8-microphone cube on a quadrotor. Labels come from the sample key.",
        "July F1 runs: training drew from the five rotor-noise-only flights other than "
        "`free-flight_nosource_room1`; validation drew from `free-flight_nosource_room1`.",
        "training and validation",
        classify_dregon,
    ),
    Entry(
        "m100",
        FAMILIES[0],
        "DJI Matrice 100 (M100), 2026 flights",
        ("michaels-frames", "michaels-test-frames"),
        "DJI Matrice 100 flights. `FLY124` and `FLY125`: 8 microphones; `FLY103` and `FLY108`: "
        "one microphone.",
        "July F1 runs: `FLY125` in training, `FLY124` in validation. The audio of `FLY103` and "
        "`FLY108` was also in the Pass A and Pass B training pool, through the raw tree "
        "`new-drone-noises`.",
        "training and validation",
        classify_m100,
    ),
    Entry(
        "m100-nov",
        FAMILIES[0],
        "DJI M100, November 2026",
        ("new_motor_data-frames",),
        "DJI M100, November 2026, stereo recorder.",
        "Not used by the July F1 runs.",
        "no",
        classify_m100_nov,
    ),
    Entry(
        "avq",
        FAMILIES[1],
        "AVQ (audio-visual quadrotor dataset)",
        ("AVQ",),
        "Audio-visual quadrotor dataset: an 8-microphone array on a drone mounted on a tripod. "
        "Sections follow each sequence's `meta.label.content`; the row label adds "
        "`meta.operating.throttle_or_speed`, and `meta.description` is shown under the row.",
        "July F1 runs: not used (the F2 survey replication used the five rotor-noise-only "
        "sequences).",
        "no",
        classify_avq,
    ),
    Entry(
        "survey-noise",
        FAMILIES[1],
        "Drone noises of the 2023 survey",
        ("zenodo_drone_noises",),
        "The seven drone-noise files of the 2023 survey (Mukhutdinov et al., IEEE Access).",
        "Not in the July F1 policies.",
        "no",
        classify_survey,
    ),
    Entry(
        "spcup19",
        FAMILIES[1],
        "IEEE Signal Processing Cup 2019 (SPCUP19) ego-noise",
        ("SPCUP19-frames",),
        "IEEE Signal Processing Cup 2019 ego-noise recordings of 10 team rigs. One section per "
        "`meta.system.team` (with `meta.system.make_model`); one row per combination of "
        "condition, flight mode, number of active rotors and external source.",
        "July F1 runs: training read the older pin `SPCUP19-egonoise` (same audio split into "
        "278 files): 275 files on the training side, 216 of them from the ChuMS rig. Not in the "
        "validation sets.",
        "training",
        classify_spcup,
    ),
    Entry(
        "droneaudioset",
        FAMILIES[1],
        "DroneAudioSet",
        ("DroneAudioSet",),
        "Two quadrotors on a rig. The key is `NNNNNN_` followed by the original path with `/` "
        "replaced by `__`.",
        "July F1 runs: training used only the first 24 of 552 shards = 100 drone-only files "
        "(drone 2 at low throttle 42, drone 2 at high throttle 42, drone 1 at low throttle 16). "
        "The `drone` validation category used the last 2 shards = 5 files of loudspeaker speech "
        "with no drone.",
        "training and validation",
        classify_droneaudioset,
    ),
    Entry(
        "drone-audio",
        FAMILIES[1],
        "DroneAudioDataset (Al-Emadi et al.)",
        ("drone_audio",),
        "DroneAudioDataset (Al-Emadi et al.): 1 s clips stored as raw WAV files. Rows by key "
        "prefix; the key `README` is ignored.",
        "July F1 runs: the training side was 16,471 clips, of which 13,807 (83.8 %) are the "
        "`unknown` class; the `drone` validation category drew from 6,937 clips that are all "
        "the `unknown` class.",
        "training and validation",
        classify_drone_audio,
    ),
    Entry(
        "drone-detection",
        FAMILIES[1],
        "Drone audio detection samples",
        ("drone-detection-samples",),
        "Mono clips of mixed provenance, from 0.3 s long. Key `NNNNNN_{drone|no-drone}-<id>`. "
        "This is the Hugging Face compilation `geronimobasso/drone-audio-detection-samples` "
        "(DADS); its card states that it includes trimmed and standardised material from "
        "AuDroK, the KAIST drone fault classification study, SPCUP19 and DREGON. Its clips are "
        "therefore not independent recordings or splits of those datasets "
        "(https://huggingface.co/datasets/geronimobasso/drone-audio-detection-samples).",
        "Not used by the July F1 runs.",
        "no",
        classify_detection,
    ),
    Entry(
        "mimii",
        FAMILIES[2],
        "MIMII (Malfunctioning Industrial Machine Investigation and Inspection)",
        ("MIMII",),
        "Industrial machines recorded with 8 microphones, 10 s clips. The SNR (signal-to-noise "
        "ratio) tier is the level of factory noise mixed in by the dataset authors. Rows cycle "
        "through the unit ids.",
        "July F1 runs (Pass B): training used the first 24 of 2003 shards = 648 clips, all from "
        "fan unit 00 at the −6 dB tier. The `mimii` validation category used the last 2 shards "
        "= 30 clips, all from valve unit 06 at the +6 dB tier.",
        "training and validation",
        classify_mimii,
        meta_line=lambda key, meta: f"unit {_get(meta, 'system', 'unit_id') or key.split('_')[3]}",
    ),
    Entry(
        "mimii-dg",
        FAMILIES[2],
        "MIMII DG (domain generalisation)",
        ("MIMII-DG",),
        "Machine sounds, mono, 10 s clips. Rows by domain (source, target) and normal/anomaly; "
        "rows cycle through the sections; the attribute string of the file name is shown with "
        "the loaded sample.",
        "July F1 runs (Pass B): training used the first 24 of 86 shards = 5,040 clips (bearing "
        "3,599, fan 1,441). The `mimii_dg` validation category used 359 clips, all valve section "
        "02.",
        "training and validation",
        classify_mimii_dg,
        meta_line=meta_line_mimii_dg,
    ),
    Entry(
        "aerosonicdb",
        FAMILIES[2],
        "AeroSonicDB",
        ("AeroSonicDB",),
        "Aircraft flyovers recorded from the ground, mono. Rows by `meta.system.engine_type`, "
        "plus the ambient recordings without aircraft (`meta.label.class == 0`).",
        "July F1 runs (Pass B): training side 1,346 clips, 863 (64 %) with no aircraft; the "
        "`aircraft` validation category drew from 81 clips, 63 (78 %) with no aircraft.",
        "training and validation",
        classify_aero,
        meta_line=meta_line_aero,
    ),
    Entry(
        "hustmotor",
        FAMILIES[2],
        "HUSTmotor",
        ("HUSTmotor",),
        "Bench motor. One row per health state; the four shaft speeds (5, 10, 20, 30 Hz) are "
        "the samples.",
        "July F1 runs (Pass B): 21 files in training, 3 in validation (`UNBAL_20HZ`, "
        "`UNBAL_30HZ`, `UNBAL_5HZ`).",
        "training and validation",
        classify_hust,
    ),
    Entry(
        "kaist",
        FAMILIES[2],
        "KAIST rotating machine, acoustic",
        ("KAIST-rotating-acoustic",),
        "Rotating-machine test bed, 60 s files at 3010 rev/min and 0 Nm load. Label: bearing "
        "fault type and severity code as in the file name.",
        "July F1 runs (Pass B): the four fault files in training, `0Nm_Normal` in validation.",
        "training and validation",
        classify_kaist,
    ),
    Entry(
        "hornbase",
        FAMILIES[2],
        "HornBase",
        ("HornBase",),
        "Car horns in traffic, 1 s clips. Key `Dataset__Dataset__[_]{C|J}_{n}_{A|B|S}_"
        "{L|S|V|N<k>}[_].wav`: device (C, J), take, vehicle position (A, B, S), then horn type "
        "L / S / V or N<k> for a clip without a horn; a leading or trailing underscore marks a "
        "shifted clipping window. Rows cycle through device and position; labels are the raw "
        "letters.",
        "July F1 runs (Pass B): training used the first of 3 shards = 380 clips from device C, "
        "228 (60 %) without a horn; the `horns` validation category drew from the other 700 "
        "clips.",
        "training and validation",
        classify_horn,
        meta_line=meta_line_horn,
    ),
    Entry(
        "sim-egonoise",
        FAMILIES[3],
        "Simulated on-board ego-noise",
        ("drone-egonoise",),
        "Simulated on-board rotor noise. Key `{dregon|matrice100}_R{rotor speed}_A…_D…_M…_"
        "s{seed}`; facet values are read from each sample's `meta` JSON. One section per "
        "vehicle, one row per rotor speed; the seeds are the samples.",
        "Not used by the July F1 runs.",
        "no",
        classify_egonoise,
    ),
    Entry(
        "sim-flyovers",
        FAMILIES[3],
        "Simulated quadrotor flyovers",
        ("jasa-flyovers",),
        "Simulated flyovers of one quadrotor. Key `V{speed}_A{…}_H{…}_Y{…}_s000`; row labels "
        "come from the `meta` JSON.",
        "Not used by the July F1 runs.",
        "no",
        classify_flyover,
    ),
    Entry(
        "se-valid-harmonic",
        FAMILIES[4],
        "SE-valid-harmonic",
        ("SE-valid-harmonic",),
        "Validation mixtures of 2 s: 6 categories × 7 SNRs × 50. Each sample shows the "
        "mixture, the clean speech (target) and the noise (mixture − target) with one playback "
        "gain and one colour scale. " + SE_HEADER,
        "These are the validation mixtures the July F1 numbers were scored on.",
        "validation",
        classify_se,
        tracks="se",
        meta_line=meta_line_se,
    ),
    Entry(
        "se-valid-drone",
        FAMILIES[4],
        "SE-valid-drone",
        ("SE-valid-drone",),
        "Validation mixtures of 2 s: 7 SNRs × 50, `drone` category only. Each sample shows "
        "three tracks as in SE-valid-harmonic. " + SE_HEADER,
        "These are the validation mixtures the July F1 numbers were scored on.",
        "validation",
        classify_se,
        tracks="se",
        meta_line=meta_line_se,
    ),
)
ENTRY_BY_ID = {e.id: e for e in ENTRIES}


@dataclass
class Row:
    id: str
    label: str
    flags: tuple[str, ...]
    note: str | None
    samples: np.ndarray  # (n, 2) int32: dataset position, sample index; in browse order
    labels: list[str]


@dataclass
class BuiltEntry:
    entry: Entry
    sections: list[dict[str, Any]]
    rows: dict[str, Row]
    datasets: list[DatasetIndex]
    unmatched: list[str]
    skipped: int
    body: bytes = field(default=b"")


def interleaved_order(items: list[tuple[Any, Any, int]], seed: str) -> list[int]:
    """A deterministic shuffle of ``(facets, sort key, ref)`` items that walks the
    facet groups in turn (round robin over shuffled groups)."""
    groups: dict[Any, list[tuple[Any, int]]] = {}
    for facets, sortkey, ref in items:
        groups.setdefault(facets, []).append((sortkey, ref))
    rng = np.random.default_rng(zlib.crc32(seed.encode()))
    order_groups = [groups[k] for k in sorted(groups, key=repr)]
    rng.shuffle(order_groups)
    seqs = []
    for g in order_groups:
        g.sort(key=lambda p: repr(p[0]))
        perm = rng.permutation(len(g))
        seqs.append([g[j][1] for j in perm])
    out: list[int] = []
    for k in range(max((len(s) for s in seqs), default=0)):
        out.extend(s[k] for s in seqs if k < len(s))
    return out


DROPDOWN_MAX = 12


def build_entry(store: Store, entry: Entry) -> BuiltEntry:
    idxs = [store.index(name) for name in entry.datasets]
    sections: dict[tuple[Any, str], dict[tuple[Any, str], dict[str, Any]]] = {}
    section_notes: dict[tuple[Any, str], str | None] = {}
    unmatched: list[str] = []
    skipped = 0
    for di, idx in enumerate(idxs):
        audio_fields = idx.audio_fields
        for i, key in enumerate(idx.keys):
            meta = idx.meta[i] if idx.meta is not None else None
            has_audio = any(idx.has(i, f) for f in audio_fields)
            p = entry.classify(idx.name, key, meta, has_audio)
            if p == SKIP:
                skipped += 1
                continue
            assert p is None or isinstance(p, Place)
            if p is None or not (has_audio or p.log_only):
                unmatched.append(f"{idx.name}/{key}")
                continue
            rows = sections.setdefault(p.section, {})
            section_notes.setdefault(p.section, p.section_note)
            row = rows.setdefault(p.row, {"items": [], "flags": set(), "note": p.note})
            row["items"].append((p.facets, p.sample, (di, i)))
            row["flags"].update(p.flags)
    out_sections = []
    out_rows: dict[str, Row] = {}
    for si, skey in enumerate(sorted(sections, key=lambda s: _sortable(s))):
        rows_out = []
        for ri, rkey in enumerate(sorted(sections[skey], key=lambda r: _sortable(r))):
            r = sections[skey][rkey]
            items = r["items"]
            rid = f"{si}.{ri}"
            if len(items) <= DROPDOWN_MAX:
                items.sort(key=lambda it: _sortable(it[1]))
                refs = np.asarray([it[2] for it in items], dtype=np.int32).reshape(-1, 2)
                labels = [it[1][1] for it in items]
            else:
                order = interleaved_order(
                    [(it[0], it[1][0], k) for k, it in enumerate(items)], f"{entry.id}/{rkey[1]}"
                )
                refs = np.asarray([items[k][2] for k in order], dtype=np.int32).reshape(-1, 2)
                labels = []
            del r["items"]
            row = Row(rid, rkey[1], tuple(sorted(r["flags"])), r["note"], refs, labels)
            out_rows[rid] = row
            rows_out.append(
                {
                    "id": rid,
                    "label": row.label,
                    "flags": list(row.flags),
                    "note": row.note,
                    "n": len(refs),
                    "samples": labels if len(refs) <= DROPDOWN_MAX else None,
                }
            )
        out_sections.append({"title": skey[1], "note": section_notes[skey], "rows": rows_out})
    if unmatched:
        rid = f"{len(out_sections)}.0"
        positions = [{k: i for i, k in enumerate(idx.keys)} for idx in idxs]
        pairs = []
        for name in unmatched:
            ds, _, key = name.partition("/")
            di = entry.datasets.index(ds)
            pairs.append((di, positions[di][key]))
        refs = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
        labels = unmatched if len(unmatched) <= DROPDOWN_MAX else []
        out_rows[rid] = Row(rid, "Keys outside the expected patterns", (), None, refs, labels)
        out_sections.append(
            {
                "title": "Keys outside the expected patterns",
                "note": "These samples did not match the grouping rules of this entry.",
                "rows": [
                    {
                        "id": rid,
                        "label": "Keys outside the expected patterns",
                        "flags": [],
                        "note": None,
                        "n": len(refs),
                        "samples": out_rows[rid].labels or None,
                    }
                ],
            }
        )
    return BuiltEntry(entry, out_sections, out_rows, idxs, unmatched, skipped)


def _sortable(k: tuple[Any, str]) -> tuple:
    """Sort keys of mixed types: numbers before strings, then by repr."""

    def norm(v: Any) -> Any:
        if isinstance(v, bool):
            return (0, int(v), "")
        if isinstance(v, (int, float)):
            return (0, float(v), "")
        if isinstance(v, tuple):
            return (1, 0.0, tuple(norm(x) for x in v))
        return (2, 0.0, str(v))

    return (norm(k[0]), k[1])


# ════════════════════════════════════════════════════════════════════════════
# recording conditions (the annotation release)
# ════════════════════════════════════════════════════════════════════════════

#: The dload dataset of recording-condition annotations: one sample per annotated
#: (dataset, exact version), field :data:`ANNOT_FIELD` = a gzipped SQLite index read
#: through ``data_processing.recording_annotations`` (``local://conditions-index-api.md``).
ANNOTATIONS = "drone-recording-annotations"
ANNOT_LAYOUT = "recording-annotations-v1"
ANNOT_FIELD = "sqlite.gz"
#: Matches per search page at most, and filter sets whose counts are kept.
SEARCH_MAX_LIMIT = 100
SEARCH_CACHE_SIZE = 64
#: Annotation databases kept open at once (least recently used dropped first).
OPEN_INDEXES = 4
#: Filters beside the ten facets, in page order; their values are those the indexes count.
EXTRA_FILTERS = (
    "dataset",
    "tach_status",
    "supplied_kind",
    "provenance_kind",
    "role_motion",
    "role_wind",
)
ROLE_FILTERS = ("role_motion", "role_wind")
#: Families whose datasets are rotor recordings: one of these without an index in the
#: release is listed as not annotated.
RECORDING_FAMILIES = (FAMILIES[0], FAMILIES[1], FAMILY_BROWSE)
#: Family of the stand-in entry of an annotated dataset the page does not list.
RAW_FAMILY = "annotated, not listed on this page"
FILTER_HELP = {
    "speed_regime": "constant: the source states one fixed throttle or shaft-speed setting "
    "for the run, or there is evidence of a steady motor-on plateau. Actual RPM may drift. "
    "Hover or a fixed stand alone does not qualify. Variable: changing speed; mixed: both.",
    "relative_motion": "Rotor hubs against the microphone, not blade rotation: an onboard "
    "microphone is usually fixed even in flight. Per audio role under “Motion by audio role”.",
    "speed_supplied": "yes: the source supplies rotor speed in physical units (measured, "
    "commanded, nominal, run average or blade-passing frequency); throttle percent or PWM does "
    "not count, and neither does the acoustic estimate made for this release.",
    "blade_count": "Blades on each running rotor shaft, as installed in this release: stacked "
    "propellers on one shaft count together (two stacked 2-blade propellers = 4). Not the "
    "number of rotors and not a total over the aircraft; never inferred from the airframe "
    "type. 0 = a motor running with no propeller; not applicable = no running rotor; unknown "
    "= not established.",
    "wind": "Broadband microphone wind or downwash, not rotor tones, weather or hiss. “not "
    "significant” is an assessed result; a recording with no wind assessment or too little "
    "evidence is “unknown”, never “not significant”.",
    "tach_status": "The acoustic shaft-rate estimate made for this release (large-FFT method of "
    "the AVQ calibration): resolved, partial, unresolved, too short, not applicable, or none "
    "stored.",
    "supplied_kind": "What the source's rotor speed is (measured, command, nominal, run "
    "average, blade-passing frequency or simulated); “not stated” where the source supplies "
    "none. Independent of the acoustic estimate below.",
    "role_motion": "Rotor hubs against the microphone of one audio role (role=value).",
    "role_wind": "Wind on the microphone of one audio role (role=value).",
}


class ConditionsUnavailable(Exception):
    """No annotation release to search: ``state`` (absent / unavailable / error / empty)
    and a message for the page."""

    def __init__(self, state: str, message: str) -> None:
        super().__init__(message)
        self.state = state
        self.message = message


@dataclass(frozen=True)
class AnnotParent:
    """One annotated (dataset, exact version) of the release."""

    dataset: str
    version: str
    key: str
    n_rows: int
    shard: int | None  # position in the release manifest's shards (None: staging directory)
    db_bytes: int | None
    db_sha256: str | None


@dataclass(frozen=True)
class AnnotRelease:
    version: str | None  # None: a staging directory
    source: str
    created: str | None
    facets: dict[str, list[str]]  # facet -> allowed values, in schema order
    parents: tuple[AnnotParent, ...]
    shards: tuple[tuple[str, int], ...]
    #: Staging directory only: the ``recording_annotations.Release`` and a signature of
    #: its files (names, sizes, mtimes) that changes when a database is restaged.
    handle: Any = None
    sig: str = ""


def _ra() -> Any:
    try:
        from data_processing import recording_annotations as ra
    except ImportError as exc:
        raise ConditionsUnavailable(
            "unavailable",
            "The annotation reader `data_processing.recording_annotations` cannot be imported "
            f"in this checkout ({exc}); condition search is off. Everything else on this page "
            "works as before.",
        ) from None
    return ra


def _finite(obj: Any) -> Any:
    """``obj`` with non-finite floats as None (the page's JSON has no NaN)."""
    if isinstance(obj, dict):
        return {str(k): _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def tach_view(t: dict[str, Any]) -> dict[str, Any]:
    """An acoustic shaft-rate estimate on the Frame clock: every window's rates and
    uncertainties placed at their slot (rank, or physical rotor when ``identity`` is
    physical), None where a slot is unresolved; nothing is filled in."""
    t0 = float(t.get("audio_t_start_s") or 0.0)
    wins = t.get("windows") or []

    def slots(w: dict[str, Any]) -> list[int]:
        s = w.get("slots")
        return (
            [int(v) for v in s] if s is not None else list(range(len(w.get("rates_rev_s") or [])))
        )

    def num(v: Any) -> float | None:
        return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else None

    def at(v: Any) -> float | None:
        x = num(v)
        return None if x is None else x + t0

    # Physical slots named by the source (``summary.rotor_ids``, e.g. ['Motor4'] for a
    # singleton) are exactly those tracks; otherwise as many as expected or stored.
    ids = (t.get("summary") or {}).get("rotor_ids")
    if t.get("identity") == "physical" and isinstance(ids, list) and ids:
        base = len(ids)
    else:
        base = int(t.get("n_expected") or 0)
    n = max([base] + [max(slots(w)) + 1 for w in wins if slots(w)])
    out = []
    for w in wins:
        rates: list[float | None] = [None] * n
        unc: list[float | None] = [None] * n
        rr, uu = w.get("rates_rev_s") or [], w.get("uncertainty_rev_s") or []
        for j, s in enumerate(slots(w)):
            rates[s] = num(rr[j]) if j < len(rr) else None
            unc[s] = num(uu[j]) if j < len(uu) else None
        centre = num(w.get("center_abs_s"))
        out.append(
            {
                "start_s": at(w.get("start_s")),
                "end_s": at(w.get("end_s")),
                "center_s": centre if centre is not None else at(w.get("center_s")),
                "accepted": bool(w.get("accepted", any(v is not None for v in rates))),
                "rates_rev_s": rates,
                "uncertainty_rev_s": unc,
                "order_support": w.get("order_support"),
                "reason": w.get("reason"),
            }
        )
    return _finite(
        {
            "status": t.get("status"),
            "reason": t.get("reason"),
            "identity": t.get("identity"),
            "n_expected": t.get("n_expected"),
            "tach_role": t.get("role"),
            "audio_t_start_s": t0,
            "summary": t.get("summary"),
            "n_windows": t.get("n_windows"),
            "n_accepted": t.get("n_accepted"),
            "rate_min_rev_s": t.get("rate_min_rev_s"),
            "rate_max_rev_s": t.get("rate_max_rev_s"),
            "n_slots": n,
            "windows": out,
        }
    )


#: Record entries the page shows by name; any other stored entry is passed as ``extra``.
RECORD_KEYS = (
    "n_rotors",
    "n_active",
    "provenance_kind",
    "supplied_kind",
    "tach_candidate",
    "roles",
    "role_motion",
    "role_wind",
    "nominal_rps",
    "shaft_orders",
    "tach_role",
    "wind_role",
    "quality",
    "parent",
    "wind_detail",
    "measure",
    "info",
)


def record_view(rec: dict[str, Any], facets: dict[str, list[str]]) -> dict[str, Any]:
    """An index record for the page: the ten characteristics (schema order) with their
    evidence, every other stored entry, and the shaft-rate estimate on the Frame clock."""
    t = rec.get("tach")
    shown = {*facets, *RECORD_KEYS, "evidence", "tach", "dataset", "version", "key"}
    return _finite(
        {
            "facets": {f: rec[f] for f in facets},
            "evidence": rec.get("evidence") or {},
            **{k: rec.get(k) for k in RECORD_KEYS},
            "extra": {k: v for k, v in rec.items() if k not in shown},
            "tach": tach_view(t) if t else None,
        }
    )


def _merge_counts(into: dict[str, dict[str, int]], counts: dict[str, Any]) -> None:
    """Add one index's ``facet_counts`` to ``into``; a nested map (per audio role) is
    flattened to ``role=value`` keys."""
    for name, vals in counts.items():
        dst = into.setdefault(name, {})
        for v, n in vals.items():
            if isinstance(n, dict):
                for vv, nn in n.items():
                    dst[f"{v}={vv}"] = dst.get(f"{v}={vv}", 0) + int(nn)
            else:
                dst[str(v)] = dst.get(str(v), 0) + int(n)


class Conditions:
    """Search of the annotation release: the pinned ``drone-recording-annotations``
    (or its candidate in the preview store, or a staging directory of SQLite files), each
    annotated dataset version's index unpacked into the page cache on first use. Search
    and counts read only these indexes; no audio."""

    def __init__(self, browser: Browser, staging: Path | None) -> None:
        self.browser = browser
        self.store = browser.store
        self.staging = staging
        self._lock = threading.Lock()
        self._open: dict[tuple[Any, ...], Any] = {}  # one shared Index per DB (thread-safe)
        self._open_locks: dict[tuple[Any, ...], threading.Lock] = {}
        self._results: dict[str, dict[str, Any]] = {}  # insertion order = LRU order
        self._staged: AnnotRelease | None = None

    # ── the release ──
    def release(self) -> AnnotRelease:
        ra = _ra()
        if self.staging is not None:
            files = sorted(self.staging.glob("*.sqlite"))
            sig = hashlib.sha256(
                json.dumps(
                    [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files]
                ).encode()
            ).hexdigest()
            with self._lock:
                staged = self._staged
            if staged is not None and staged.sig == sig:
                return staged
            rel = ra.open_release(self.staging)
            from data_processing.recording_annotations import schema

            parents = tuple(
                AnnotParent(p.dataset, p.version, p.key, int(p.n_rows), None, None, None)
                for p in rel.parents()
            )
            facets = {k: [str(v) for v in vals] for k, vals in schema.FACETS.items()}
            staged = AnnotRelease(
                None, f"staging directory {self.staging}", None, facets, parents, (), rel, sig
            )
            with self._lock:
                self._staged = staged
            return staged
        version = self.store.preview_version(ANNOTATIONS) or self.store.pin(ANNOTATIONS)
        if version is None:
            raise ConditionsUnavailable(
                "absent",
                f"No annotation release yet: `{ANNOTATIONS}` is neither pinned in dload.lock nor "
                "a candidate in the preview store, so no recording is annotated for any version. "
                "Condition search starts once it is pinned; everything else on this page works "
                "as before.",
            )
        try:
            version, m = self.store.manifest(ANNOTATIONS, version)
        except Exception as exc:  # reported on the page; the rest of the page stands
            raise ConditionsUnavailable(
                "error",
                f"The manifest of `{ANNOTATIONS}@{version[:12]}` is unreadable: "
                f"{type(exc).__name__}: {exc}",
            ) from None
        meta = dict(m.meta or {})
        if meta.get("layout") != ANNOT_LAYOUT:
            raise ConditionsUnavailable(
                "error",
                f"`{ANNOTATIONS}@{version[:12]}` has layout {meta.get('layout')!r}, not "
                f"{ANNOT_LAYOUT!r}; this page cannot read it.",
            )
        parents = tuple(
            AnnotParent(
                p["dataset"],
                p["version"],
                p["key"],
                int(p["n_rows"]),
                int(p["shard"]),
                int(p["db_bytes"]),
                p.get("db_sha256"),
            )
            for p in meta["parents"]
        )
        return AnnotRelease(
            version,
            self.store.version_source(ANNOTATIONS),
            str(m.created) if m.created else None,
            {k: [str(v) for v in vals] for k, vals in meta["facets"].items()},
            parents,
            tuple((s.digest, int(s.size)) for s in m.shards),
        )

    def _ready(self) -> AnnotRelease:
        try:
            rel = self.release()
        except ConditionsUnavailable as exc:
            raise ApiError(HTTPStatus.CONFLICT, exc.message) from None
        return rel

    def _release_dict(self, rel: AnnotRelease) -> dict[str, Any]:
        return {
            "name": ANNOTATIONS,
            "version": rel.version or "staging",
            "version_source": rel.source,
            "created": rel.created,
        }

    # ── one parent's index ──
    def index(self, rel: AnnotRelease, p: AnnotParent) -> Any:
        """The open index of ``p`` (a ``recording_annotations.Index``); at most
        :data:`OPEN_INDEXES` stay open, least recently used dropped first."""
        k = (rel.version, rel.sig, p.dataset, p.version)
        with self._lock:
            hit = self._open.pop(k, None)
            if hit is not None:
                self._open[k] = hit
            lock = self._open_locks.setdefault(k, threading.Lock())
        if hit is not None:
            return hit
        with lock:
            with self._lock:
                hit = self._open.get(k)
            if hit is not None:
                return hit
            ra = _ra()
            if rel.version is None:
                idx = rel.handle.index(p.dataset, p.version)
            else:
                idx = ra.open_index(self._unpack(rel, p))
            if idx.dataset != p.dataset or idx.version != p.version:
                raise OSError(
                    f"{ANNOTATIONS}: the index of {p.key} is for {idx.dataset}@{idx.version[:12]}"
                )
            with self._lock:
                self._open[k] = idx
                # A dropped index closes when its last query lets go of it.
                while len(self._open) > OPEN_INDEXES:
                    self._open.pop(next(iter(self._open)))
            return idx

    def _unpack(self, rel: AnnotRelease, p: AnnotParent) -> Path:
        """``p``'s SQLite file in the page cache: its one field read by range from the
        release shard, gunzipped and checked against the manifest's size and hash."""
        assert p.shard is not None and rel.version is not None
        path = (
            ANNOT_DIR / f"{p.dataset}@{p.version[:12]}-{(p.db_sha256 or rel.version)[:12]}.sqlite"
        )
        with suppress(OSError):
            if p.db_bytes is None or path.stat().st_size == p.db_bytes:
                os.utime(path)
                return path
        digest, size = rel.shards[p.shard]
        ft = self.store.footer(digest, size)
        try:
            j = ft["keys"].index(p.key)
        except ValueError:
            raise OSError(f"{ANNOTATIONS}: shard {digest[:12]} does not hold {p.key}") from None
        off, length = (int(v) for v in ft["samples"][j][ANNOT_FIELD])
        data = self.store.read(digest, size, off, off + length)
        ANNOT_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.tmp{threading.get_ident()}")
        h = hashlib.sha256()
        n = 0
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as src, open(tmp, "wb") as dst:
            while chunk := src.read(STREAM_CHUNK):
                h.update(chunk)
                n += len(chunk)
                dst.write(chunk)
        del data
        if (p.db_bytes is not None and n != p.db_bytes) or (
            p.db_sha256 and h.hexdigest() != p.db_sha256
        ):
            tmp.unlink()
            raise OSError(
                f"{ANNOTATIONS}: {p.key} unpacks to {n} bytes, sha256 {h.hexdigest()[:12]}; the "
                f"manifest states {p.db_bytes} bytes, sha256 {(p.db_sha256 or '')[:12]}"
            )
        tmp.replace(path)
        enforce_cache_cap()
        return path

    # ── where the page stands ──
    def _page(self) -> dict[str, tuple[str, str]]:
        """``dataset -> (family, version shown on the page)`` of every listed dataset."""
        out: dict[str, tuple[str, str]] = {}
        for e in (*ENTRIES, *self.browser.browse_entries()[0]):
            for name in e.datasets:
                if name not in out:
                    with suppress(Exception):  # an unreadable name is reported by the catalogue
                        out[name] = (e.family, self.store.version(name))
        return out

    def status(self) -> bytes:
        try:
            rel = self.release()
        except ConditionsUnavailable as exc:
            return dumps(
                {
                    "state": exc.state,
                    "message": exc.message,
                    "release": None,
                    "filters": [],
                    "parents": [],
                    "not_covered": [],
                }
            )
        page = self._page()
        parents = []
        for p in rel.parents:
            shown = page.get(p.dataset)
            state = (
                "not_on_page"
                if shown is None
                else "current"
                if shown[1] == p.version
                else "other_version"
            )
            parents.append(
                {
                    "dataset": p.dataset,
                    "annotated_version": p.version,
                    "rows": p.n_rows,
                    "db_bytes": p.db_bytes,
                    "page_version": shown[1] if shown else None,
                    "state": state,
                }
            )
        covered = {p.dataset for p in rel.parents}
        not_covered = sorted(
            n for n, (fam, _v) in page.items() if fam in RECORDING_FAMILIES and n not in covered
        )
        filters = [
            {"name": f, "values": vals, "help": FILTER_HELP.get(f)}
            for f, vals in rel.facets.items()
        ] + [
            {
                "name": f,
                "values": sorted(covered) if f == "dataset" else [],
                "help": FILTER_HELP.get(f),
            }
            for f in EXTRA_FILTERS
        ]
        empty = not rel.parents
        return dumps(
            {
                "state": "empty" if empty else "ready",
                "message": f"The annotation release `{ANNOTATIONS}` annotates no dataset yet."
                if empty
                else None,
                "release": self._release_dict(rel),
                "filters": filters,
                "parents": parents,
                "not_covered": not_covered,
            }
        )

    # ── search ──
    def _filters(
        self, qs: dict[str, list[str]], rel: AnnotRelease
    ) -> tuple[dict[str, Any], set[str]]:
        """Index filters (``{name: [values]}``, roles as ``{role: [values]}``) and the
        datasets asked for, from ``name=v1,v2`` query parameters."""
        filters: dict[str, Any] = {}
        datasets: set[str] = set()
        for name, raw in qs.items():
            if name in ("limit", "offset", "all"):
                continue
            vals = [v for part in raw for v in part.split(",") if v]
            if not vals:
                continue
            if name == "dataset":
                datasets = set(vals)
            elif name in ROLE_FILTERS:
                roles: dict[str, list[str]] = {}
                for v in vals:
                    role, eq, value = v.rpartition("=")
                    if not eq or not role:
                        raise ApiError(
                            HTTPStatus.BAD_REQUEST, f"{name} values are role=value, got {v!r}"
                        )
                    roles.setdefault(role, []).append(value)
                filters[name] = roles
            elif name in rel.facets or name in EXTRA_FILTERS:
                filters[name] = sorted(set(vals))
            else:
                raise ApiError(HTTPStatus.BAD_REQUEST, f"unknown filter {name!r}")
        return filters, datasets

    def search(self, qs: dict[str, list[str]]) -> bytes:
        t0 = time.perf_counter()
        rel = self._ready()
        q = {k: v[-1] for k, v in qs.items()}
        limit = _int(q, "limit", 25)
        offset = _int(q, "offset", 0)
        if not 1 <= limit <= SEARCH_MAX_LIMIT or offset < 0:
            raise ApiError(
                HTTPStatus.BAD_REQUEST, f"limit must be in 1..{SEARCH_MAX_LIMIT}, offset >= 0"
            )
        filters, datasets = self._filters(qs, rel)
        # Indexes are opened only for the datasets asked for: one or more by name, or
        # every annotated dataset on an explicit ``all=1``.
        every = q.get("all") == "1"
        if not datasets and not every:
            raise ApiError(
                HTTPStatus.BAD_REQUEST, "name the datasets to search (dataset=...) or ask for all=1"
            )
        chosen = [p for p in rel.parents if every or p.dataset in datasets]
        if every:
            datasets = set()
        ck = json.dumps([rel.version, rel.sig, filters, sorted(datasets)], sort_keys=True)
        with self._lock:
            hit = self._results.pop(ck, None)
            if hit is not None:
                self._results[ck] = hit
        cached = hit is not None
        if hit is None:
            totals: dict[str, int] = {}
            counts: dict[str, dict[str, int]] = {}
            # Shown by /api/status while it runs (the first use of an index downloads it).
            prog = {"stage": "annotation indexes searched", "done": 0, "total": len(chosen)}
            with self.store._lock:
                self.store.progress[ANNOTATIONS] = prog
            try:
                for p in chosen:
                    idx = self.index(rel, p)
                    try:
                        totals[p.key] = idx.count(filters)
                        fc = idx.facet_counts(filters)
                    except ValueError as exc:  # a value outside the vocabulary
                        raise ApiError(HTTPStatus.BAD_REQUEST, str(exc)) from None
                    _merge_counts(counts, fc)
                    with self.store._lock:
                        prog["done"] += 1
            finally:
                with self.store._lock:
                    self.store.progress.pop(ANNOTATIONS, None)
            by_ds: dict[str, int] = {}
            for p in chosen:
                by_ds[p.dataset] = by_ds.get(p.dataset, 0) + totals[p.key]
            counts["dataset"] = by_ds
            hit = {"totals": totals, "counts": counts}
            with self._lock:
                self._results[ck] = hit
                while len(self._results) > SEARCH_CACHE_SIZE:
                    self._results.pop(next(iter(self._results)))
        rows: list[dict[str, Any]] = []
        skip = offset
        for p in chosen:
            n = hit["totals"][p.key]
            if skip >= n:
                skip -= n
                continue
            idx = self.index(rel, p)
            got = idx.select(filters, limit=limit - len(rows), offset=skip)
            skip = 0
            rows.extend(self._row(rel, p, r) for r in got)
            if len(rows) >= limit:
                break
        return dumps(
            _finite(
                {
                    "total": sum(hit["totals"][p.key] for p in chosen),
                    "offset": offset,
                    "limit": limit,
                    "counts": hit["counts"],
                    "parents": [
                        {"dataset": p.dataset, "version": p.version, "total": hit["totals"][p.key]}
                        for p in chosen
                    ],
                    "rows": rows,
                    "cached": cached,
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                }
            )
        )

    @staticmethod
    def _row(rel: AnnotRelease, p: AnnotParent, r: dict[str, Any]) -> dict[str, Any]:
        return {
            "dataset": p.dataset,
            "version": p.version,
            "key": r["key"],
            "facets": {f: r[f] for f in rel.facets},
            "n_rotors": r.get("n_rotors"),
            "n_active": r.get("n_active"),
            "supplied_kind": r.get("supplied_kind"),
            "provenance_kind": r.get("provenance_kind"),
            "has_audio": r.get("has_audio"),
            "duration_s": r.get("duration_s"),
            "tach": {"status": r.get("tach_status"), "n_windows": r.get("tach_n_windows")},
        }

    # ── one record ──
    def _parent(self, rel: AnnotRelease, dataset: str, version: str) -> AnnotParent | None:
        return next((p for p in rel.parents if p.dataset == dataset and p.version == version), None)

    def record(self, q: dict[str, str]) -> bytes:
        rel = self._ready()
        dataset, version, key = q.get("dataset", ""), q.get("version", ""), q.get("key", "")
        p = self._parent(rel, dataset, version)
        if p is None:
            raise ApiError(
                HTTPStatus.NOT_FOUND, f"{dataset}@{version[:12]} is not annotated in this release"
            )
        index = self.index(rel, p)
        rec = index.record(key)
        if rec is None:
            raise ApiError(HTTPStatus.NOT_FOUND, f"{dataset}@{version[:12]} has no record {key!r}")
        return dumps(
            {
                "dataset": dataset,
                "version": version,
                "key": key,
                "release": self._release_dict(rel),
                "record": record_view(rec, rel.facets),
                "listen": self._listen(dataset, version, key, rec, index),
            }
        )

    def raw_entry(self, name: str, version: str | None, key: str) -> Entry | None:
        """Stand in for a waveform in an exact annotated version not listed on the page."""
        try:
            rel = self.release()
        except ConditionsUnavailable:
            return None
        if version is None or (parent := self._parent(rel, name, version)) is None:
            return None
        try:
            _, info = self.index(rel, parent).locate(key)
        except KeyError:
            raise ApiError(
                HTTPStatus.NOT_FOUND, f"{name}@{version[:12]} has no record {key!r}"
            ) from None
        if info["has_audio"] is False:
            raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, "This sample is not waveform audio.")
        return Entry(
            id=f"raw-{name}",
            family=RAW_FAMILY,
            name=name,
            datasets=(name,),
            header="",
            july="",
            used="",
            classify=lambda *_a: None,
        )

    def _listen(
        self, dataset: str, version: str, key: str, rec: dict[str, Any], index: Any
    ) -> dict[str, Any]:
        """Play the exact waveform by range where supported; otherwise use linked media."""
        if (rec.get("info") or {}).get("has_audio") is False:
            return {
                "mode": "none",
                "message": "This sample is not waveform audio. No audio is fetched.",
            }
        if self.browser.entry_for(dataset) is not None:
            return {"mode": "direct", "dataset": dataset, "version": version, "key": key}
        linked = self._linked(dataset, key, rec)
        if (dataset, key) in _ra().MEDIA_AUDIO and "mp4" in (rec.get("roles") or {}):
            out: dict[str, Any] = {
                "mode": "native",
                "dataset": dataset,
                "version": version,
                "key": key,
                "message": f"Plays the AAC audio track of `{dataset}` `{key}` itself: only the "
                "MP4 metadata and excerpt’s audio frames are read by range.",
            }
            if linked is not None:
                out["alt"] = linked
            return out
        if rec["info"]["has_audio"] is True:
            loc, _ = index.locate(key)
            fields = {name for name, _offset, _length in loc.fields} if loc else set()
            if "wav" in fields or ("_frame" in fields and any(map(is_audio_field, fields))):
                return {"mode": "direct", "dataset": dataset, "version": version, "key": key}
        if linked is not None:
            return linked
        return {
            "mode": "none",
            "message": f"`{dataset}` is not read by range on this page and its annotation links "
            "no canonical media the page can play; no audio is fetched for it.",
        }

    def _linked(self, dataset: str, key: str, rec: dict[str, Any]) -> dict[str, Any] | None:
        """The canonical media the record's ``parent`` names, if the page lists it, with
        what it is: the same audio (``binding`` exact or unstated), or a time-aligned
        different signal of the same take (``crop``: alias time t is parent time
        t + ``offset_s``). ``binding`` none: no correspondence, nothing linked."""
        parent = rec.get("parent")
        if not (
            isinstance(parent, dict)
            and isinstance(parent.get("dataset"), str)
            and isinstance(parent.get("key"), str)
            and parent.get("binding", "exact") in ("exact", "crop")
            and self.browser.entry_for(parent["dataset"]) is not None
        ):
            return None
        role = parent.get("entry") or parent.get("role")
        where = (
            f"`{parent['dataset']}` `{parent['key']}`"
            + (f", audio role `{role}`" if role else "")
            + (
                f", channel index {parent['channel_index']}"
                if parent.get("channel_index") is not None
                else ""
            )
        )
        if parent.get("binding") == "crop":
            off = parent.get("offset_s")
            unc = parent.get("offset_uncertainty_s")
            field_name = parent.get("field")
            if isinstance(off, (int, float)):
                if field_name == "mp4":
                    # Correlation used decoded sample arrays, not container timestamps.
                    clock = (
                        " Estimated array time = elapsed time since the first presented AAC "
                        f"sample {'+' if off >= 0 else '−'} {abs(off):g} s. For a timestamp "
                        "in the MP4 player, first subtract the start of its audio role."
                    )
                else:
                    clock = (
                        f" Estimated parent time = elapsed time in `{dataset}` "
                        f"{'+' if off >= 0 else '−'} {abs(off):g} s."
                    )
                if isinstance(unc, (int, float)):
                    clock += f" Reported tolerance: ± {unc:g} s."
                else:
                    clock += " No calibrated uncertainty is reported."
                if lag_note := parent.get("lag_note"):
                    clock += f" Lag evidence (elapsed AAC minus elapsed array time): {lag_note}."
            else:
                clock = " The annotation states no time offset."
            if field_name:
                signal_name = "AAC track" if field_name == "mp4" else f"`{field_name}` track"
                message = (
                    f"Corresponding onboard array take {where}, NOT the {signal_name} of "
                    f"`{dataset}` `{key}`. Channel weights and microphone identity are unverified."
                    f"{clock}"
                )
                kind = "corresponding"
            else:
                message = (
                    f"`{dataset}` `{key}` is a crop of the take {where}; this plays that take "
                    f"(its own audio, not the crop's file), for listening only.{clock}"
                )
                kind = "canonical"
        else:
            message = (
                f"`{dataset}` is not read by range on this page (its samples cannot be "
                "seeked without fetching the whole file), so this plays the canonical media "
                f"its annotation links: {where}, on that role's own recording clock. "
                f"Listening only: the annotation shown is that of `{dataset}` `{key}`."
            )
            kind = "canonical"
        return {
            "mode": kind,
            "dataset": parent["dataset"],
            "version": self.store.version(parent["dataset"]),
            "key": parent["key"],
            "role": role,
            "ch": parent.get("channel_index"),
            "message": message,
        }

    def for_sample(self, dataset: str, version: str, key: str) -> dict[str, Any]:
        """The annotation of one loaded sample, or why it has none (always a message:
        a sample without one is said to be so, never left blank)."""
        try:
            rel = self.release()
            name = f"`{ANNOTATIONS}@{(rel.version or 'staging')[:12]}`"
            here = [p for p in rel.parents if p.dataset == dataset]
            if not here:
                return {
                    "state": "not_covered",
                    "message": f"Not annotated: {name} has no annotation of `{dataset}`.",
                }
            p = next((p for p in here if p.version == version), None)
            if p is None:
                other = ", ".join(f"`{p.version[:12]}`" for p in here)
                return {
                    "state": "other_version",
                    "annotated_versions": [p.version for p in here],
                    "message": f"Not annotated for this version: {name} annotates `{dataset}` at "
                    f"version {other}; this sample is from version `{version[:12]}`. The condition "
                    "search plays the annotated version.",
                }
            rec = self.index(rel, p).record(key)
            if rec is None:
                return {
                    "state": "missing_key",
                    "message": f"Not annotated: {name} covers `{dataset}@{version[:12]}` but "
                    "holds no record of this key.",
                }
            return {
                "state": "annotated",
                "message": f"Annotated in {name} for `{dataset}@{version[:12]}`.",
                "record": record_view(rec, rel.facets),
            }
        except ConditionsUnavailable as exc:
            return {"state": exc.state, "message": exc.message}
        except Exception as exc:  # the excerpt stands; the annotation failure is shown
            traceback.print_exc()
            return {
                "state": "error",
                "message": f"The annotation could not be read: {type(exc).__name__}: {exc}",
            }


# ════════════════════════════════════════════════════════════════════════════
# the browser
# ════════════════════════════════════════════════════════════════════════════


def manifest_facts(name: str, version: str, m: Any, source: str) -> dict[str, Any]:
    meta = dict(m.meta or {})

    def pick(k: str) -> str | None:
        v = meta.get(k)
        return None if v in (None, "", "None") else str(v)

    return {
        "name": name,
        "version": version,
        "version_source": source,
        "samples": int(sum(s.num_samples for s in m.shards)),
        "shards": len(m.shards),
        "size_bytes": int(sum(s.size for s in m.shards)),
        "created": str(m.created) if m.created else None,
        "sample_rate": pick("sample_rate"),
        "channels": pick("channels"),
        "license": pick("license"),
        "citation": pick("citation"),
        "source_url": pick("source_url"),
        "doi": pick("doi"),
        "description": pick("description"),
        "layout": pick("layout"),
    }


class Browser:
    def __init__(self, store: Store, annotations_staging: Path | None = None) -> None:
        self.store = store
        self._built: dict[str, BuiltEntry] = {}
        self._lock = threading.Lock()
        self._entry_locks: dict[str, threading.Lock] = {}
        self._id_locks: dict[str, threading.Lock] = {}
        self._spectrum_lock = threading.Lock()
        self._spectrum_cache: tuple[tuple, dict, np.ndarray] | None = None
        self.conditions = Conditions(self, annotations_staging)

    # ── catalogue ──
    def browse_entries(self) -> tuple[list[Entry], list[dict[str, str]]]:
        """Entries of the browse-key datasets (registered, or present in the preview
        store) that are pinned or previewed and whose manifest at that version
        carries the browse key; the others with the reason."""
        pins = self.store.repo._read_lock()
        names = set(BROWSE_SPECS)
        if self.store.preview is not None:
            with suppress(OSError):
                previewed = {p.name for p in (self.store.preview / "datasets").iterdir()}
                names |= previewed - {ANNOTATIONS}
        entries: list[Entry] = []
        withheld: list[dict[str, str]] = []
        for name in sorted(names):
            if name not in pins and self.store.preview_version(name) is None:
                withheld.append({"name": name, "reason": "registered, not pinned in dload.lock"})
                continue
            try:
                version, m = self.store.manifest(name)
            except Exception as exc:  # reported; the rest of the catalogue stands
                withheld.append({"name": name, "reason": f"manifest unreadable: {exc}"})
                continue
            meta = dict(m.meta or {})
            if meta.get("browse_key") != ACOUSTIC_BROWSE_KEY or meta.get("layout") != "tdframe-v1":
                withheld.append(
                    {
                        "name": name,
                        "reason": f"version {version[:12]} has no browse key "
                        f"{ACOUSTIC_BROWSE_KEY!r} or is not tdframe-v1",
                    }
                )
                continue
            entry = browse_entry(name, m)
            if self.store.preview_version(name) == version and self.store.pin(name) != version:
                entry = replace(
                    entry, name=f"{name} · CANDIDATE {version[:12]} (preview store, not published)"
                )
            entries.append(entry)
        return entries, withheld

    def catalog(self) -> bytes:
        browse, withheld = self.browse_entries()
        entries = [*ENTRIES, *browse]
        names = sorted({n for e in entries for n in e.datasets})
        with ThreadPoolExecutor(8) as ex:
            facts = dict(zip(names, ex.map(self._facts, names)))
        fams = []
        for fam in (*FAMILIES[:2], FAMILY_BROWSE, *FAMILIES[2:]):
            members = [e for e in entries if e.family == fam]
            if not members and fam != FAMILY_BROWSE:
                continue
            fams.append(
                {
                    "title": fam,
                    "entries": [
                        {
                            "id": e.id,
                            "name": e.name,
                            "header": e.header,
                            "july": e.july,
                            "used": e.used,
                            "three_tracks": e.tracks == "se",
                            "datasets": [facts[n] for n in e.datasets],
                        }
                        for e in members
                    ],
                    "withheld": withheld if fam == FAMILY_BROWSE else [],
                }
            )
        return dumps({"families": fams, "unpublished": [w["name"] for w in withheld]})

    def _facts(self, name: str) -> dict[str, Any]:
        try:
            version, m = self.store.manifest(name)
            return manifest_facts(name, version, m, self.store.version_source(name))
        except Exception as exc:  # reported per dataset; the rest of the catalogue stands
            return {"name": name, "error": f"{type(exc).__name__}: {exc}"}

    # ── entries ──
    def _entry(self, entry_id: str) -> Entry:
        entry = ENTRY_BY_ID.get(entry_id)
        if entry is None and entry_id.startswith("browse-"):
            entry = next((e for e in self.browse_entries()[0] if e.id == entry_id), None)
        if entry is None:
            raise ApiError(HTTPStatus.NOT_FOUND, f"no entry {entry_id!r} (or not published)")
        return entry

    def built(self, entry_id: str) -> BuiltEntry:
        entry = self._entry(entry_id)
        with self._lock:
            lock = self._entry_locks.setdefault(entry_id, threading.Lock())
        with lock:
            hit = self._built.get(entry_id)
            versions = [self.store.version(n) for n in entry.datasets]
            if hit is not None and [idx.version for idx in hit.datasets] != versions:
                hit = None  # a pin moved: rebuild from the new version
            if hit is None:
                t0 = time.perf_counter()
                hit = build_entry(self.store, entry)
                hit.body = dumps(
                    {
                        "id": entry_id,
                        "sections": hit.sections,
                        "datasets": [
                            {
                                "name": idx.name,
                                "version": idx.version,
                                "samples_indexed": len(idx.keys),
                                "index_build_s": round(idx.build_s, 2),
                                "first_sample": first_sample_info(self.store, idx),
                            }
                            for idx in hit.datasets
                        ],
                        "unmatched": {"count": len(hit.unmatched), "examples": hit.unmatched[:20]},
                        "skipped": hit.skipped,
                        "elapsed_s": round(time.perf_counter() - t0, 3),
                        "fetch_at_build": self.store.current().as_dict(),
                    }
                )
                self._built[entry_id] = hit
            return hit

    def status(self) -> bytes:
        with self.store._lock:
            prog = {k: dict(v) for k, v in self.store.progress.items()}
            totals = self.store.totals.as_dict()
        totals.pop("ranges")
        return dumps({"indexing": prog, "fetch": totals, "cache": enforce_cache_cap()})

    # ── samples ──
    def entry_for(self, name: str) -> Entry | None:
        """The catalogue entry listing dataset ``name`` (None: not on this page)."""
        for e in (*ENTRIES, *self.browse_entries()[0]):
            if name in e.datasets:
                return e
        return None

    def _exact_sample(
        self, name: str, version: str | None, key: str
    ) -> tuple[Entry, DatasetIndex, int]:
        if version is not None and not re.fullmatch(r"[0-9a-f]{64}", version):
            raise ApiError(HTTPStatus.BAD_REQUEST, "version must be a 64-hex dload version")
        entry = self.entry_for(name) or self.conditions.raw_entry(name, version, key)
        if entry is None:
            raise ApiError(
                HTTPStatus.NOT_FOUND,
                f"dataset {name!r} is neither on this page nor annotated for this version",
            )
        idx = self.store.index(name, version)
        try:
            i = idx.keys.index(key)
        except ValueError:
            raise ApiError(
                HTTPStatus.NOT_FOUND, f"{name}@{idx.version[:12]} has no sample {key!r}"
            ) from None
        if entry.family == RAW_FAMILY and not (
            idx.has(i, "wav")
            or (name, key) in _ra().MEDIA_AUDIO
            and idx.has(i, "mp4")
            or idx.has(i, "_frame")
            and any(idx.has(i, f) for f in idx.audio_fields)
        ):
            raise ApiError(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                f"{name}/{key} has no supported audio field; no audio is fetched",
            )
        return entry, idx, i

    def spectrum(self, q: dict[str, str]) -> bytes:
        dataset, version, key = (q.get(k, "") for k in ("dataset", "version", "key"))
        if not (dataset and version and key):
            raise ApiError(
                HTTPStatus.BAD_REQUEST, "spectrum requires exact dataset, version and key"
            )
        role = q.get("role") or None
        ch, track = _int(q, "ch", 0), _int(q, "track", 0)
        if ch < 0 or track < 0:
            raise ApiError(HTTPStatus.BAD_REQUEST, "channel and track must be non-negative")
        rate, mode = q.get("rate", "native"), q.get("mode", "frame")
        if rate not in ("native", "16k") or mode not in ("frame", "overall"):
            raise ApiError(HTTPStatus.BAD_REQUEST, "rate must be native|16k and mode frame|overall")
        axis = q.get("axis", "linear")
        if axis not in ("linear", "log"):
            raise ApiError(HTTPStatus.BAD_REQUEST, "axis must be linear or log")
        center_t, window = None, None
        if mode == "frame":
            center, window_s = _float(q, "center"), _float(q, "window_s")
            if center is None or window_s is None or window_s <= 0:
                raise ApiError(
                    HTTPStatus.BAD_REQUEST, "frame mode requires center and positive window_s"
                )
            center_t, window = Fraction(str(center)), Fraction(str(window_s))
        fmin = _float(q, "fmin") or 0.0
        fmax = _float(q, "fmax")
        points = _int(q, "points", 1000)
        if points <= 0 or fmin < 0 or (fmax is not None and fmax <= fmin):
            raise ApiError(HTTPStatus.BAD_REQUEST, "require points > 0 and 0 <= fmin < fmax")
        points = min(points, 4096)
        if not SPECTRUM_REQUESTS.acquire(blocking=False):
            raise ApiError(
                HTTPStatus.SERVICE_UNAVAILABLE, "The FFT inspector is busy; try again shortly"
            )
        try:
            with self._spectrum_lock:
                cache_key = (dataset, version, key, role, ch, track, rate, mode, center_t, window)
                hit = self._spectrum_cache
                cached = hit is not None and hit[0] == cache_key
                if hit is None or not cached:
                    self._spectrum_cache = None
                    del hit  # large transforms never coexist
                    hit = (cache_key, *self._transform(cache_key))
                    self._spectrum_cache = hit
                _, meta, amp = hit
                nyq = meta["sr"] / 2
                fmax = nyq if fmax is None else min(fmax, nyq)
                if axis == "log" and fmin == 0:
                    fmin = meta["df_hz"] if meta["df_hz"] < nyq else nyq / 2
                if fmin >= fmax:
                    raise ApiError(
                        HTTPStatus.BAD_REQUEST, "frequency band lies outside this FFT's axis"
                    )
                freqs, amplitudes, peaks = spectrum_band(
                    amp, meta["df_hz"], fmin, fmax, points, log=axis == "log"
                )
                if not freqs:
                    raise ApiError(
                        HTTPStatus.BAD_REQUEST, "frequency band contains no FFT bin centres"
                    )
                return dumps(
                    {
                        **meta,
                        "cached": cached,
                        "fmin": fmin,
                        "fmax": fmax,
                        "axis": axis,
                        "freq_hz": freqs,
                        "amplitude": amplitudes,
                        "peaks": peaks,
                        "fetch": self.store.current().as_dict(),
                    }
                )
        finally:
            SPECTRUM_REQUESTS.release()

    def _transform(self, identity: tuple) -> tuple[dict[str, Any], np.ndarray]:
        dataset, version, key, role, ch, track, rate, mode, center, window = identity
        entry, idx, i = self._exact_sample(dataset, version, key)
        frame = frame_info(self.store, idx, i)
        _, fields = sample_audio_fields(entry.tracks, idx, i, frame, role)
        if not fields:
            raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, "This recording has no waveform audio")
        se = entry.tracks == "se" and len(fields) == 2
        if track >= (3 if se else 1):
            raise ApiError(HTTPStatus.BAD_REQUEST, f"no rendered track {track} for this recording")
        chosen = fields if se and track == 2 else [fields[track]]
        if role is not None and role not in {fields[0][1], *(f for _, f in chosen)}:
            raise ApiError(
                HTTPStatus.BAD_REQUEST, f"role {role!r} is not the selected waveform role"
            )
        sources = [spectrum_source(self.store, idx, i, frame, f) for _, f in chosen]
        src = sources[0]
        for s in sources:
            if ch >= s.channels:
                raise ApiError(
                    HTTPStatus.BAD_REQUEST, f"channel {ch} out of range: source has {s.channels}"
                )
            if (s.sr, s.total, s.t0) != (src.sr, src.total, src.t0):
                raise ApiError(
                    HTTPStatus.UNPROCESSABLE_ENTITY,
                    "SE mixture and target do not share a sample grid",
                )
        if src.sr <= 0 or src.total <= 0:
            raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, "source has no usable sample grid")
        sr = src.sr if rate == "native" else Fraction(MODEL_SR)
        ratio = sr / src.sr
        if max(ratio.numerator, ratio.denominator) > 65_536:
            raise ApiError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f"Exact {src.sr} Hz to {sr} Hz polyphase conversion exceeds the filter budget; "
                "select native rate",
            )
        # Keep every analysis-grid sample whose centre is before the source
        # end, including a final fractional interval (as in resample_poly).
        a, b = sample_span(math.ceil(src.total * ratio), sr, src.t0, center, window)
        n = b - a
        if n <= 0:
            raise ApiError(HTTPStatus.BAD_REQUEST, "requested window contains no analysis samples")
        budget = spectrum_memory_budget()
        needed = 24 * n
        if needed <= budget:
            needed = workspace_bytes(n)
        if needed > budget:
            raise spectrum_too_large(n, sr, needed, budget)
        try:
            x = np.empty(n, dtype=np.float32)
            lo, hi = resample_bounds(a, b, src.total, ratio)
            pos = 0
            with closing(spectrum_track_chunks(sources, lo, hi, ch)) as chunks:
                for block in resampled_blocks(chunks, a, b, src.total, ratio):
                    x[pos : pos + len(block)] = block
                    pos += len(block)
            if pos != n:
                raise OSError(f"expected {n} FFT samples, decoded {pos}")
            with SAMPLE_SLOTS, SAMPLE_SLOTS:
                # Excerpt renderers cannot start while pocketfft owns its
                # large work arrays. The input is already reflected in RSS.
                budget = spectrum_memory_budget(resident_input=x.nbytes)
                if needed > budget:
                    raise spectrum_too_large(n, sr, needed, budget)
                amplitudes = hann_fft(x)
            del x
        except MemoryError as exc:
            raise spectrum_too_large(n, sr, needed, budget) from exc
        finally:
            release_memory()
        if not math.isfinite(float(amplitudes.max())):
            raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, "PCM exceeds the FFT numeric range")
        name = "Noise (mixture − target)" if len(chosen) == 2 else chosen[0][0]
        return {
            "dataset": dataset,
            "version": version,
            "key": key,
            "role": fields[0][1],
            "ch": ch,
            "track": track,
            "track_name": name,
            "mode": mode,
            "rate": rate,
            "start_s": float(src.t0 + a / sr),
            "end_s": float(src.t0 + b / sr),
            "sr": float(sr),
            "source_sr": float(src.sr),
            "source_start_s": float(src.t0),
            "source_end_s": float(src.t0 + src.total / src.sr),
            "source_samples": src.total,
            "samples": n,
            "n_fft": n,
            "df_hz": float(sr / n),
            "full_scale": 1.0,
        }, amplitudes

    def sample(self, q: dict[str, str]) -> bytes:
        """One excerpt of a sample named either by its place on the page
        (``entry``, ``row``, ``pick``) or exactly (``dataset``, ``version``, ``key``)."""
        t0 = time.perf_counter()
        rate = q.get("rate", "native") or "native"
        if rate not in ("native", "16k"):
            raise ApiError(HTTPStatus.BAD_REQUEST, "rate must be native or 16k")
        start = _float(q, "start")
        dur = _float(q, "dur")
        if dur is not None and not 0 < dur <= MAX_DUR_S:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"dur must be in (0, {MAX_DUR_S:g}] s")
        if start is not None and start < 0:
            raise ApiError(HTTPStatus.BAD_REQUEST, "start must be >= 0")
        frame_ms = _float(q, "frame_ms")
        if frame_ms is not None and not 0 < frame_ms <= 1000.0 * MAX_DUR_S:
            raise ApiError(HTTPStatus.BAD_REQUEST, "frame_ms must be positive")
        role = q.get("role") or None
        ch = _int(q, "ch", 0)
        if "key" in q:
            entry, idx, i = self._exact_sample(
                q.get("dataset", ""), q.get("version") or None, q["key"]
            )
            place: dict[str, Any] = {
                "entry": entry.id,
                "row": None,
                "row_label": None,
                "pick": None,
                "n": None,
            }
        else:
            b = self.built(q.get("entry", ""))
            entry = b.entry
            row = b.rows.get(q.get("row", ""))
            if row is None:
                raise ApiError(
                    HTTPStatus.NOT_FOUND, f"entry {entry.id} has no row {q.get('row')!r}"
                )
            pick = _int(q, "pick", 0)
            if not 0 <= pick < len(row.samples):
                raise ApiError(HTTPStatus.BAD_REQUEST, f"pick must be in 0..{len(row.samples) - 1}")
            di, i = (int(v) for v in row.samples[pick])
            idx = b.datasets[di]
            place = {
                "entry": entry.id,
                "row": row.id,
                "row_label": row.label,
                "pick": pick,
                "n": len(row.samples),
            }
        key = idx.keys[i]
        req = json.dumps(
            [
                RENDER_VERSION,
                entry.id,
                idx.name,
                idx.version,
                key,
                role,
                start,
                dur,
                ch,
                rate,
                frame_ms,
            ]
        )
        sid = hashlib.sha256(req.encode()).hexdigest()[:24]
        with self._lock:
            lock = self._id_locks.setdefault(sid, threading.Lock())
        with lock:
            body = self._cached(sid)
            if body is None:
                with SAMPLE_SLOTS:
                    body = self._render(
                        entry, idx, i, role, start, dur, ch, rate, frame_ms, sid, req
                    )
                body["elapsed_s"] = round(time.perf_counter() - t0, 3)
                body["fetch"] = body["fetch_at_render"] = self.store.current().as_dict()
                SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
                tmp = SAMPLE_DIR / f"{sid}.tmp{threading.get_ident()}"
                tmp.write_bytes(dumps(body))
                tmp.replace(SAMPLE_DIR / f"{sid}.json")
                release_memory()
        # Where it sits on the page and its annotation: never cached with the excerpt
        # (the same excerpt is reached by row or by key; the annotation pin can move).
        body |= place
        body["conditions"] = self.conditions.for_sample(idx.name, idx.version, key)
        body["cache"] = enforce_cache_cap()
        return dumps(body)

    def _cached(self, sid: str) -> dict[str, Any] | None:
        path = SAMPLE_DIR / f"{sid}.json"
        if not path.is_file():
            return None
        body = json.loads(path.read_text())
        files = [path]
        for t in body["tracks"]:
            files += [CLIP_DIR / f"{t['id']}.wav"] + [
                SPEC_DIR / f"{t['id']}-{m}.png" for m in ("log", "linear")
            ]
            if t.get("audible_url"):
                files.append(CLIP_DIR / f"{t['id']}-a{PLAY_SR // 1000}.wav")
        if not all(p.is_file() for p in files):
            return None
        now = time.time()
        for p in files:
            with suppress(OSError):
                os.utime(p, (now, now))
        body["cached"] = True
        body["elapsed_s"] = 0.0
        body["fetch"] = self.store.current().as_dict()
        return body

    def _render(
        self,
        entry: Entry,
        idx: DatasetIndex,
        i: int,
        role: str | None,
        start: float | None,
        dur: float | None,
        ch: int,
        rate: str,
        frame_ms: float | None,
        sid: str,
        req: str,
    ) -> dict[str, Any]:
        store = self.store
        key = idx.keys[i]
        frame = frame_info(store, idx, i)
        meta = idx.meta[i] if idx.meta is not None else None
        raw_meta = frame.get("meta") if frame is not None else meta
        if frame is not None:
            meta = slim(raw_meta) if meta is None else meta
        notes: list[str] = []
        description = _get(meta, "description") if isinstance(meta, dict) else None
        base = {
            "id": sid,
            "entry": entry.id,
            "key": key,
            "dataset": idx.name,
            "version": idx.version,
            "meta": meta,
            "meta_line": entry.meta_line(key, meta),
            "description": description if isinstance(description, str) else None,
            "series": series_summary(frame),
            "band_evidence": band_evidence(meta),
        }

        # ── which audio: the entry's fixed tracks, the raw file, or one audio role
        roles, fields = sample_audio_fields(entry.tracks, idx, i, frame, role)
        if not fields:
            return {
                **base,
                "log_only": True,
                "roles": [],
                "tracks": [],
                "notes": [
                    "This Frame holds no audio: only the series listed below and its "
                    "metadata are stored with it. No series data was read."
                ],
            }
        role_path = fields[0][1]
        if role_path == "mp4":  # the track's presentation start (leading empty edits)
            loc = idx.locate(i, "mp4")
            t0_role = mp4_audio(store, *loc, f"{key} (mp4)").delay_s
        elif role_path == "wav":
            t0_role = 0.0
        else:
            t_ix = (frame_entry(frame, role_path) or {}).get("indexes", {}).get("time", {})
            t0_role = int(t_ix.get("t_start_ticks", 0)) / TICKS_PER_S

        if len(roles) > 1 and entry.tracks != "se":
            starts = ", ".join(f"`{r.path}` {r.t0:g} s" for r in roles)
            stated = [
                f"`meta.{k}`: {raw_meta[k]}"
                for k in ("clock_blocks", "channel_alignment_confidence", "take_alignment")
                if isinstance(raw_meta, dict) and k in raw_meta
            ]
            notes.append(
                f"This Frame stores {len(roles)} audio roles, each on its own grid of the Frame "
                f"clock (first sample at: {starts}). The page does not align them: equal times "
                "are only as synchronous as the source's clock or cue, which the metadata states"
                + (f" ({'; '.join(stated)})." if stated else ".")
            )
        # ── the excerpt, in seconds of the role's recording clock
        local = None if start is None else start - t0_role
        if local is not None and local < 0:
            notes.append(
                f"Start {start:g} s is before this role's first sample at {t0_role:g} s of the "
                "recording; the excerpt starts at the role's first sample."
            )
            local = 0.0
        frame_s = None if frame_ms is None else frame_ms / 1000.0

        def context(n_native: int, sr_native: Fraction) -> int:
            """Native samples read on each side: half an STFT frame at the analysis
            rate, plus the reach of the resampling filters (``resample_poly``)."""
            sr_n = float(sr_native)
            sr_a = MODEL_SR if rate == "16k" else sr_n
            fr = stft_frame(max(1, int(n_native * sr_a / sr_n)), sr_a, frame_s)
            c = math.ceil((fr / 2 + 1) * sr_n / sr_a)
            if sr_a != sr_n or sr_a > PLAY_SR:
                c += math.ceil(10 * sr_n / min(sr_a, PLAY_SR)) + 1
            return c

        span = Span(local, dur, ch, context)
        excerpts = []
        for _name, fname in fields:
            if fname == "wav":
                ex = read_wav_channel(store, idx, i, span)
            elif fname == "mp4":
                ex = read_mp4_channel(store, idx, i, span)
            else:
                sr = grid_sr(frame, fname)
                if sr is None:
                    raise ApiError(
                        HTTPStatus.UNPROCESSABLE_ENTITY,
                        f"{key}: no sample-rate grid for field {fname} in its _frame",
                    )
                ex = read_npy_channel(store, idx, i, fname, sr, span)
            excerpts.append(ex)
        ex0 = excerpts[0]
        native_sr = ex0.sr
        wide = [(name, ex.x) for (name, _f), ex in zip(fields, excerpts)]
        if entry.tracks == "se":
            if excerpts[0].total != excerpts[1].total or excerpts[0].sr != excerpts[1].sr:
                raise ApiError(
                    HTTPStatus.UNPROCESSABLE_ENTITY, f"{key}: mixture and target differ in length"
                )
            wide.append(("Noise (mixture − target)", excerpts[0].x - excerpts[1].x))
        for ex in excerpts:
            notes.extend(n for n in ex.notes if n not in notes)
        nan = sum(ex.nan for ex in excerpts)
        if nan:
            notes.append(
                f"{nan} non-finite samples (NaN or infinity) were set to 0 before display."
            )
        # A per-channel list belongs to the role its key names; an unnamed one to `audio`.
        leaf = role_path.rsplit("/", 1)[-1]
        others = {r.path.rsplit("/", 1)[-1] for r in roles} - {"audio"}

        def for_role(words: tuple[str, ...]) -> tuple[str, int] | None:
            for vpath, values in channel_index_lists(raw_meta, ex0.channels, words):
                if key_owner(vpath, others) == leaf:
                    return vpath, int(values[ch])
            return None

        # Counted from the recording start; this role starts at t0_role of it.
        offset = round(t0_role * float(native_sr))
        end, first = for_role(VALID_LENGTH_WORDS), for_role(START_WORDS)
        lo_v = max(0, min(ex0.total, first[1] - offset)) if first else 0
        hi_v = max(lo_v, min(ex0.total, end[1] - offset)) if end else ex0.total
        valid_samples = hi_v - lo_v if (end or first) else None
        if lo_v > 0:
            notes.append(
                f"`{first[0]}`: channel {ch} starts recording at sample {first[1]:,} of the "  # type: ignore[index]
                f"recording, so its first {lo_v:,} samples in this Frame are padding "
                "(non-finite, shown as 0), not signal."
            )
        if hi_v < ex0.total:
            notes.append(
                f"`{end[0]}`: channel {ch} of the recording ends at sample {end[1]:,}, so its "  # type: ignore[index]
                f"last {ex0.total - hi_v:,} samples in this Frame are padding (non-finite, "
                "shown as 0), not signal."
            )
        labelled = channel_labels(frame, role_path, raw_meta, ex0.channels, others)
        ch_label = labelled[0][ch] if labelled else None
        for npath, texts in channel_name_lists(raw_meta, ex0.channels, CHANNEL_NOTE_WORDS):
            if key_owner(npath, others) == leaf:
                if texts[ch]:
                    notes.append(f"`{npath}` for channel index {ch}: {texts[ch]}")
                break
        if float(native_sr) > HIGH_RATE_HZ and not base["band_evidence"]:
            notes.append(
                f"Native rate {float(native_sr) / 1000:g} kHz. This sample's metadata documents no "
                "filter or band limit; the rate alone does not say which part of the audible band "
                "the hardware captured."
            )

        # ── analysis rate (native or 16 kHz): spectrogram and the analysis-rate WAV
        sr_out = Fraction(MODEL_SR) if rate == "16k" else native_sr
        if sr_out.denominator != 1:
            raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, f"non-integer sample rate {sr_out}")
        if rate == "16k" and sr_out != native_sr:
            notes.append(
                f"Resampled from {float(native_sr):g} Hz to 16 kHz with scipy.signal.resample_poly "
                "(the training pipeline uses the soxr resampler; this view approximates it)."
            )
        sr_f = float(sr_out)
        res = [(name, *resample_excerpt(x, ex0.lo, ex0.n, native_sr, sr_out)) for name, x in wide]
        n_out = res[0][3]
        fr = stft_frame(n_out, sr_f, frame_s)
        if fr > max(SPEC_MIN_FRAME, n_out):
            notes.append(
                f"STFT frame shortened from {fr:,} to {max(SPEC_MIN_FRAME, n_out):,} samples: "
                "a frame is at most the excerpt."
            )
            fr = max(SPEC_MIN_FRAME, n_out)
        specs = [spectrogram_db(y, lo, n, sr_f, fr) for _name, y, lo, n in res]
        blank = int((~specs[0].complete).sum())
        tops = [v for v in (spec_top(s, sr_f) for s in specs) if v is not None]
        vmax = math.ceil(max(tops) + SPEC_TOP_MARGIN_DB) if tops else 0
        scale = (vmax - SPEC_RANGE_DB, float(vmax))
        cores = [y[lo : lo + n] for _name, y, lo, n in res]
        peaks = [float(np.max(np.abs(y))) if len(y) else 0.0 for y in cores]
        peak_all = max(peaks)
        gain_db = PEAK_TARGET_DBFS - 20.0 * math.log10(peak_all) if peak_all > 0 else 0.0
        if peak_all == 0:
            notes.append("The excerpt is digital silence; no gain was applied.")

        # ── above PLAY_SR: an audible preview anti-aliased to PLAY_SR, and time expansion
        audible: list[np.ndarray] | None = None
        a_peaks: list[float] = []
        a_gain = 0.0
        te_sr = None
        if sr_out > PLAY_SR:
            audible = []
            for _name, y, lo, n in res:
                z, zlo, zn = resample_excerpt(y, lo, n, sr_out, Fraction(PLAY_SR))
                audible.append(z[zlo : zlo + zn])
            a_peaks = [float(np.max(np.abs(z))) if len(z) else 0.0 for z in audible]
            if max(a_peaks) > 0:
                a_gain = PEAK_TARGET_DBFS - 20.0 * math.log10(max(a_peaks))
            te_sr = round(sr_f / TE_FACTOR)

        CLIP_DIR.mkdir(parents=True, exist_ok=True)
        SPEC_DIR.mkdir(parents=True, exist_ok=True)
        t_start = t0_role + ex0.a / float(native_sr)
        render_s = {}
        out_tracks = []
        for k, ((name, *_r), y, peak, spec) in enumerate(zip(res, cores, peaks, specs)):
            tid = hashlib.sha256(f"{req}/{k}".encode()).hexdigest()[:24]
            write_wav(CLIP_DIR / f"{tid}.wav", y, int(sr_out), gain_db)
            title = (
                f"{name} · {key}\nchannel index {ch}"
                + (f" ({ch_label})" if ch_label else "")
                + f" · {sr_f / 1000:g} kHz · Hann {fr:,} "
                f"({1000 * fr / sr_f:.3g} ms)"
            )
            with RENDER_LOCK:
                render_s[name], spec_axes = spectrogram_pngs(
                    spec, sr_f, len(y), t_start, title, scale, SPEC_DIR / tid
                )
            rms = float(np.sqrt(np.mean(y**2))) if len(y) else 0.0
            track = {
                "id": tid,
                "name": name,
                "audio_url": f"/api/audio/{tid}.wav",
                "spec_log_url": f"/api/spec/{tid}-log.png",
                "spec_linear_url": f"/api/spec/{tid}-linear.png",
                "spec_axes_fraction": spec_axes,
                "peak_dbfs": level_dbfs(peak),
                "rms_dbfs": level_dbfs(rms),
                "gain_db": gain_db,
                "samples": int(len(y)),
                "audible_url": None,
                "te_url": None,
            }
            if audible is not None:
                stem = f"{tid}-a{PLAY_SR // 1000}"
                write_wav(CLIP_DIR / f"{stem}.wav", audible[k], PLAY_SR, a_gain)
                track |= {
                    "audible_url": f"/api/audio/{stem}.wav",
                    "audible_peak_dbfs": level_dbfs(a_peaks[k]),
                    "audible_gain_db": a_gain,
                    "te_url": f"/api/audio/{tid}-te{TE_FACTOR}.wav",
                }
            out_tracks.append(track)
        if roles and entry.tracks != "se":
            role_list = [r.as_dict() for r in roles]
        else:
            role_list = [
                {
                    "path": role_path,
                    "sr": float(native_sr),
                    "samples": ex0.total,
                    "t0_s": t0_role,
                    "duration_s": ex0.total / float(native_sr),
                    "dims": None,
                }
            ]
        return {
            **base,
            "log_only": False,
            "role": role_path,
            "roles": role_list,
            "native_sr": float(native_sr),
            "sr": sr_f,
            "channels": ex0.channels,
            "channel": ch,
            "layout": ex0.layout,
            "samples_total": ex0.total,
            "valid_samples": valid_samples,
            "channel_labels": labelled[0] if labelled else None,
            "channel_label_source": labelled[1] if labelled else None,
            "duration_s": ex0.total / float(native_sr),
            "t0_s": t0_role,
            "excerpt": {
                "start_s": t_start,
                "dur_s": len(cores[0]) / sr_f,
                "samples": ex0.n,
                "whole": ex0.n == ex0.total,
                "rate": rate,
            },
            "stft": {
                "frame": fr,
                "hop": specs[0].hop,
                "frame_s": fr / sr_f,
                "df_hz": sr_f / fr,
                "auto": frame_s is None,
                "frames": len(specs[0].complete),
                "blank_frames": blank,
                "f_lo_hz": spec_f_lo(specs[0], sr_f),
            },
            "playback": {
                "analysis_sr": sr_f,
                "audible_sr": PLAY_SR if audible is not None else None,
                "te_factor": TE_FACTOR if te_sr is not None else None,
                "te_sr": te_sr,
            },
            "nan_samples": nan,
            "notes": notes,
            "colour_range_db": list(scale),
            "render_s": render_s,
            "tracks": out_tracks,
        }


def _int(q: dict[str, str], k: str, default: int) -> int:
    v = q.get(k)
    if v in (None, ""):
        return default
    try:
        return int(v)
    except ValueError:
        raise ApiError(HTTPStatus.BAD_REQUEST, f"{k} must be an integer, got {v!r}") from None


def _float(q: dict[str, str], k: str) -> float | None:
    v = q.get(k)
    if v in (None, ""):
        return None
    try:
        x = float(v)
    except ValueError:
        raise ApiError(HTTPStatus.BAD_REQUEST, f"{k} must be a number, got {v!r}") from None
    if not math.isfinite(x):
        raise ApiError(HTTPStatus.BAD_REQUEST, f"{k} must be finite")
    return x


def spectrum_memory_budget(resident_input: int = 0) -> int:
    """A per-transform limit under the documented 1500 MiB process scope."""
    available = FFT_WORKSPACE
    with suppress(OSError, ValueError, IndexError):
        rss = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        # Leave room for new requests and indexes, including when a large
        # index is already loaded.
        available = min(available, (1244 << 20) - rss + resident_input)
    return max(0, available)


def spectrum_too_large(n: int, sr: Fraction, needed: int, budget: int) -> ApiError:
    return ApiError(
        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        f"Exact FFT of {n:,} samples at {float(sr):g} Hz needs about {needed / 2**20:.0f} MiB "
        f"of workspace ({budget / 2**20:.0f} MiB available); choose a shorter window"
        + (" or switch to 16 kHz." if sr != MODEL_SR else "."),
    )


# ════════════════════════════════════════════════════════════════════════════
# HTTP
# ════════════════════════════════════════════════════════════════════════════


class BrowserServer(ThreadingHTTPServer):
    daemon_threads = True
    browser: Browser


class Handler(BaseHTTPRequestHandler):
    server: BrowserServer
    server_version = "harmonic-noise-datasets/1"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"{self.log_date_time_string()} {fmt % args}\n")

    def do_GET(self) -> None:
        log = self.server.browser.store.audit()
        try:
            self._serve()
        finally:
            if log.remote_requests or log.manifest_requests or log.local_bytes or log.preview_bytes:
                sys.stderr.write(
                    f"{self.log_date_time_string()} fetch {urlsplit(self.path).path}: "
                    f"{log.remote_requests} ranged GETs ({log.refused_requests} refused), "
                    f"{log.requested_bytes:,} B requested, {log.received_bytes:,} B received, "
                    f"{log.local_bytes:,} B from the local dload cache, "
                    f"{log.preview_bytes:,} B from the preview store, "
                    f"{log.manifest_requests} manifest GETs\n"
                )

    def _serve(self) -> None:
        try:
            self._check_host()
            parts = urlsplit(self.path)
            path = parts.path
            browser = self.server.browser
            if path == "/":
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", PAGE)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif path == "/api/catalog":
                self._send(HTTPStatus.OK, browser.catalog())
            elif path == "/api/status":
                self._send(HTTPStatus.OK, browser.status())
            elif path.startswith("/api/entry/"):
                self._send(HTTPStatus.OK, browser.built(unquote(path[len("/api/entry/") :])).body)
            elif path == "/api/sample":
                q = {k: v[-1] for k, v in parse_qs(parts.query, keep_blank_values=True).items()}
                self._send(HTTPStatus.OK, browser.sample(q))
            elif path == "/api/spectrum":
                q = {k: v[-1] for k, v in parse_qs(parts.query, keep_blank_values=True).items()}
                self._send(HTTPStatus.OK, browser.spectrum(q))
            elif path == "/api/conditions/status":
                self._send(HTTPStatus.OK, browser.conditions.status())
            elif path == "/api/conditions/search":
                self._send(HTTPStatus.OK, browser.conditions.search(parse_qs(parts.query)))
            elif path == "/api/conditions/record":
                q = {k: v[-1] for k, v in parse_qs(parts.query, keep_blank_values=True).items()}
                self._send(HTTPStatus.OK, browser.conditions.record(q))
            elif m := ARTEFACT_RE.fullmatch(path):
                kind, aid, suffix = m.groups()
                if kind == "audio" and suffix.endswith(".wav"):
                    file, ctype = CLIP_DIR / f"{aid}{suffix}", "audio/wav"
                    if suffix == f"-te{TE_FACTOR}.wav":
                        file = CLIP_DIR / f"{aid}.wav"
                elif kind == "spec" and suffix.endswith(".png"):
                    file, ctype = SPEC_DIR / f"{aid}{suffix}", "image/png"
                else:
                    raise ApiError(HTTPStatus.NOT_FOUND, f"{path} does not exist")
                try:
                    data = file.read_bytes()
                except FileNotFoundError:
                    raise ApiError(
                        HTTPStatus.NOT_FOUND, f"{path} is no longer cached; reload the sample"
                    ) from None
                if suffix == f"-te{TE_FACTOR}.wav":
                    sr = struct.unpack("<I", data[24:28])[0]
                    data = relabelled_wav(data, round(sr / TE_FACTOR))
                self._send(HTTPStatus.OK, data, ctype, cache="private, max-age=86400")
            elif path.startswith("/api/"):
                raise ApiError(HTTPStatus.NOT_FOUND, f"no route {path}")
            else:
                file = FRONTEND_FILES.get(path) or self._static_file(path)
                try:
                    data = file.read_bytes()
                except FileNotFoundError:
                    raise ApiError(HTTPStatus.NOT_FOUND, f"{path} does not exist") from None
                self._send(HTTPStatus.OK, data, STATIC_TYPES[file.suffix.lower()])
        except (BrokenPipeError, ConnectionResetError):
            return
        except RangeRefused as exc:
            self._send_error(HTTPStatus.BAD_GATEWAY, str(exc))
        except ApiError as exc:
            self._send_error(exc.status, exc.message)
        except Exception as exc:  # an unexpected failure: reported, never hidden
            traceback.print_exc()
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")

    def _refuse(self) -> None:
        self._send_error(HTTPStatus.METHOD_NOT_ALLOWED, "this server answers GET only")

    do_POST = do_PUT = do_DELETE = do_PATCH = _refuse

    def _check_host(self) -> None:
        port = self.server.server_address[1]
        host = (self.headers.get("Host") or "").lower()
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            raise ApiError(
                HTTPStatus.FORBIDDEN, f"Host {host!r} refused: this server is 127.0.0.1:{port} only"
            )

    def _static_file(self, path: str) -> Path:
        """A generated web asset under ``docs/explainers``: no dotfiles, no
        traversal, only the :data:`STATIC_TYPES` suffixes (no sources)."""
        rel = unquote(path).lstrip("/")
        parts = Path(rel).parts
        if not rel or "\x00" in rel or "\\" in rel or any(p.startswith(".") for p in parts):
            raise ApiError(HTTPStatus.NOT_FOUND, f"{path} is not served")
        target = (EXPLAINERS_ROOT / rel).resolve()
        if (
            not target.is_relative_to(EXPLAINERS_ROOT)
            or target.suffix.lower() not in STATIC_TYPES
            or not target.is_file()
        ):
            raise ApiError(HTTPStatus.NOT_FOUND, f"{path} is not served")
        return target

    def _send(
        self,
        status: HTTPStatus,
        body: bytes,
        ctype: str = "application/json",
        cache: str = "no-store",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, status: HTTPStatus, message: str) -> None:
        with suppress(BrokenPipeError, ConnectionResetError):
            self._send(status, dumps({"error": message}))


# ════════════════════════════════════════════════════════════════════════════
# self-test
# ════════════════════════════════════════════════════════════════════════════


def _full_npy(store: Store, idx: DatasetIndex, i: int, name: str) -> np.ndarray:
    data = store.read(*_span(idx.locate(i, name)))
    return np.load(io.BytesIO(data), allow_pickle=False)


def selftest() -> int:
    """Ranged excerpts against full decodes of the same fields; prints max |diff|."""
    store = Store()
    failures = 0

    def smallest(idx: DatasetIndex, name: str, predicate: Callable[[int], bool]) -> int:
        f = idx.fields.index(name)
        best = None
        for i in range(len(idx.keys)):
            ln = idx.ranges[i, f, 1]
            if ln > 0 and predicate(i) and (best is None or ln < idx.ranges[best, f, 1]):
                best = i
        assert best is not None
        return best

    cases = []
    # C-order multichannel (HornBase: 2 channels) and Fortran-order multichannel (DREGON: 8).
    for name in ("HornBase", "DREGON-frames"):
        idx = store.index(name)
        i = smallest(idx, "audio", lambda _i: True)
        cases.append((idx, i, "npy"))
    for name in ("drone_audio", "drone-egonoise"):
        idx = store.index(name)
        # The smallest WAV field of at least 32 kB (1 s of 16-bit mono at 16 kHz).
        f = idx.fields.index("wav")
        i = smallest(idx, "wav", lambda j, f=f, idx=idx: idx.ranges[j, f, 1] >= 32000)
        cases.append((idx, i, "wav"))
    for idx, i, kind in cases:
        key = idx.keys[i]
        if kind == "npy":
            full = _full_npy(store, idx, i, "audio")
            full2 = full if full.ndim == 2 else full[None]
            sr = grid_sr(frame_info(store, idx, i), "audio")
            assert sr is not None
            hdr = parse_npy_header(store.read(*_span(idx.locate(i, "audio")))[:4096])[1]
            order = "Fortran" if hdr["fortran_order"] else "C"
        else:
            data = store.read(*_span(idx.locate(i, "wav")))
            arr, sr_i = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
            full2 = arr.T
            sr = Fraction(sr_i)
            order = "wav"
        channels, total = full2.shape
        rec = total / float(sr)
        spans = [
            Span(None, None, 0),
            Span(0.0, min(0.5, rec), channels - 1),
            Span(max(0.0, rec - 0.3), 0.25, channels // 2),
            Span(rec / 3, min(1.0, rec / 2), min(1, channels - 1), lambda _n, _sr: 1000),
        ]
        worst = 0.0
        readers: list[tuple[str, Callable[[Span], Excerpt]]]
        if kind == "npy":
            readers = [("ranged", partial(read_npy_channel, store, idx, i, "audio", sr))]
        else:
            readers = [
                ("ranged", partial(read_wav_channel, store, idx, i)),
                ("seekable view", partial(read_file_view_channel, store, idx, i)),
            ]
        for label, reader in readers:
            for sp in spans:
                ex = reader(sp)
                a, b, _note = excerpt_bounds(total, sr, sp, 1)
                a0, b0 = sp.context(a, b, total, sr)
                ref = np.asarray(full2[sp.ch, a0:b0], dtype=np.float64)
                if ex.a != a or ex.n != b - a or ex.lo != a - a0 or len(ex.x) != b0 - a0:
                    failures += 1
                    print(
                        f"  FAIL {idx.name}/{key} ({label}): span {sp} gave a={ex.a} n={ex.n} "
                        f"lo={ex.lo} len={len(ex.x)}"
                    )
                    continue
                worst = max(worst, float(np.max(np.abs(ex.x - ref))) if b0 > a0 else 0.0)
        ok = worst == 0.0
        failures += not ok
        print(
            f"{'ok  ' if ok else 'FAIL'} {idx.name}/{key}: {order} layout, {channels} channels x "
            f"{total} samples at {float(sr):g} Hz; {len(spans)} excerpts x "
            f"{', '.join(lb for lb, _r in readers)}, max |ranged - full| = {worst:g}"
        )
        del full2
    print("selftest", "passed" if failures == 0 else f"FAILED ({failures})")
    return 0 if failures == 0 else 1


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Local backend of the harmonic-noise dataset browser.")
    ap.add_argument("--port", type=int, default=8767, help="port on 127.0.0.1 (default 8767)")
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=CACHE_DIR,
        help=f"page cache (default {CACHE_DIR.relative_to(REPO_ROOT)})",
    )
    ap.add_argument(
        "--preview-store",
        type=Path,
        default=None,
        help="read-only dload directory store (LocalRemote layout) of candidate versions: "
        "datasets with refs/latest there are shown at that version, read by range",
    )
    ap.add_argument(
        "--preview-concurrency",
        type=int,
        default=PREVIEW_CONCURRENCY,
        help=f"concurrent file operations on the preview store (default {PREVIEW_CONCURRENCY})",
    )
    ap.add_argument(
        "--annotations-staging",
        type=Path,
        default=None,
        help=f"directory of staged annotation indexes (<dataset>@<version>.sqlite) searched "
        f"instead of the pinned {ANNOTATIONS} (staging profile only)",
    )
    ap.add_argument("--selftest", action="store_true", help="check ranged reads and exit")
    args = ap.parse_args(argv)
    use_cache_dir(args.cache_dir)
    if args.selftest:
        sys.exit(selftest())
    if not 0 <= args.port <= 65535:
        ap.error(f"--port must be in 0..65535, got {args.port}")
    server = BrowserServer((HOST, args.port), Handler)
    port = server.server_address[1]
    try:
        if LIBC is not None:
            # Two malloc arenas for all request threads, and every block of 1 MiB or
            # more mmapped (a fixed threshold), so freed arrays return to the OS at once.
            LIBC.mallopt(-8, 2)  # M_ARENA_MAX
            LIBC.mallopt(-3, 1 << 20)  # M_MMAP_THRESHOLD
        if args.preview_store is not None and not args.preview_store.is_dir():
            ap.error(f"--preview-store {args.preview_store} is not a directory")
        if args.preview_concurrency < 1:
            ap.error("--preview-concurrency must be at least 1")
        if args.annotations_staging is not None and not args.annotations_staging.is_dir():
            ap.error(f"--annotations-staging {args.annotations_staging} is not a directory")
        server.browser = Browser(
            Store(args.preview_store, args.preview_concurrency), args.annotations_staging
        )

        def warm_up() -> None:
            server.browser.catalog()  # manifests
            # One full spectrogram figure, so the first request does not pay for
            # loading fonts and the image/colour-bar machinery.
            x = np.random.default_rng(0).standard_normal(MODEL_SR) * 0.1
            with tempfile.TemporaryDirectory() as tmp, RENDER_LOCK:
                spec = spectrogram_db(x, 0, len(x), float(MODEL_SR), MODEL_SR // 8)
                spectrogram_pngs(
                    spec, float(MODEL_SR), len(x), 0.0, "warm-up", (-100.0, -30.0), Path(tmp) / "w"
                )

        threading.Thread(target=warm_up, name="warm-up", daemon=True).start()
        print(f"ready: http://{HOST}:{port}/  (cache {CACHE_DIR})", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
