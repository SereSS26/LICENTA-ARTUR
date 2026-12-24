"""CoreWeave Forge (wandb SDK) tracking with a strict run contract (AGENTS.md §3.5).

Every run records provenance (``git_sha``, ``git_dirty``, ``ckpt_sha256``, ``manifest_sha256``,
``eval_sha``), scalar metrics only, per-image / per-component ``wandb.Table`` rows, and is
tagged ``negative`` (+ ``oom``) on failure. ``finalize()`` enforces ``n_evaluated == n_manifest``.

Usage::

    from roadobs.tracking import ForgeRun, collect_provenance

    prov = collect_provenance(ckpt_paths={"uem": p_uem, "segmentor": p_seg}, manifest_path=p_man)
    with ForgeRun(stage="g1", task_id="G1-01", agent="claude", split="RA-classic",
                  prereg_id="G1", provenance=prov, config={"precision": "fp32"}) as run:
        ...
        run.finalize(n_evaluated=n, n_manifest=len(manifest), metrics=summary,
                     per_image=rows_img, per_component=rows_comp)

CLI (workspace root)::

    PYTHONPATH=src python -m roadobs.tracking smoke [--mode offline] [--negative-probe]
    PYTHONPATH=src python -m roadobs.tracking provenance --ckpt uem=ckpts/d_d/uem.ckpt

Secrets: credentials come from ``~/.netrc`` or ``WANDB_API_KEY``; this module only reports
*whether* they exist and never prints, logs or stores them.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import netrc
import os
import platform
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import ModuleType, TracebackType
from typing import Any, Final, Literal, Self
from urllib.parse import urlparse

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
WORKSPACE_ROOT: Final[Path] = Path(os.environ.get("ROADOBS_WORKSPACE", Path(__file__).resolve().parents[2]))
DEFAULT_ENTITY: Final[str] = "arturseres26-upt"
DEFAULT_PROJECT: Final[str] = "roadobs-uem"
NONE_HASH: Final[str] = "none"

Stage = Literal["smoke", "debug", "g0", "g1", "g2", "exp", "final"]
STAGES: Final[frozenset[str]] = frozenset({"smoke", "debug", "g0", "g1", "g2", "exp", "final"})
DIRTY_ALLOWED_STAGES: Final[frozenset[str]] = frozenset({"smoke", "debug"})
EVAL_STAGES: Final[frozenset[str]] = frozenset({"g1", "g2", "exp", "final"})

# Summary keys every evaluation-bearing run must report (names match eval/smiyc_wrapper.py
# + roadobs.profiling). Council schema: coord/COUNCIL/round-2-claude-opus-xhigh.md §Î3.
REQUIRED_EVAL_SUMMARY_KEYS: Final[tuple[str, ...]] = (
    "AP", "FPR95", "f1_mean", "sIoU_gt", "PPV", "fp_per_frame",
    "recall_bin_50_256", "recall_bin_256_1024", "recall_bin_1024_4096", "recall_bin_4096_inf",
    "lat_p50_ms", "lat_p95_ms", "vram_peak_alloc_gib", "vram_peak_reserved_gib",
)


class ContractError(AssertionError):
    """Violation of the tracking contract. Subclasses AssertionError but survives ``python -O``."""


# --------------------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------------------
def sha256_file(path: str | os.PathLike[str], chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_state(repo: Path = WORKSPACE_ROOT) -> tuple[str, bool]:
    """``(HEAD sha, dirty)``. Not a git repo / git missing => ``("nogit", True)``.

    Dirty includes untracked files: anything that could have influenced the run must be
    committed (keep ``queue/``, ``results/``, ``wandb/``, ``.venv/`` in ``.gitignore``).
    """
    try:
        sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True, timeout=30).stdout.strip()
        status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True,
                                text=True, check=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return "nogit", True
    return sha, bool(status.strip())


def _load_verify_hashes() -> ModuleType:
    """Import scripts/verify_hashes.py (stdlib-only, single source of the tree-digest algorithm)."""
    path = WORKSPACE_ROOT / "scripts" / "verify_hashes.py"
    spec = importlib.util.spec_from_file_location("roadobs_verify_hashes", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True, slots=True)
class Provenance:
    git_sha: str
    git_dirty: bool
    ckpt_sha256: str                      # combined digest over all checkpoints, or "none"
    manifest_sha256: str                  # sha256 of the split manifest file, or "none"
    eval_sha: str                         # tree digest of eval/ (scripts/verify_hashes.py)
    hashes_verified: bool                 # eval/ + manifests/ match manifests/immutable_hashes.json
    ckpt_sha256_by_name: dict[str, str] = field(default_factory=dict)
    hash_problems: tuple[str, ...] = ()
    manifest_n_items: int | None = None   # items in the manifest file (audit #61 corr. 3: subset detection)

    def as_config(self) -> dict[str, Any]:
        cfg = asdict(self)
        cfg["hash_problems"] = list(self.hash_problems)
        return cfg


def combine_ckpt_hashes(by_name: Mapping[str, str]) -> str:
    if not by_name:
        return NONE_HASH
    h = hashlib.sha256()
    for name in sorted(by_name):
        h.update(f"{name}:{by_name[name]}\n".encode())
    return h.hexdigest()


def collect_provenance(
    ckpt_paths: Mapping[str, str | os.PathLike[str]] | None = None,
    manifest_path: str | os.PathLike[str] | None = None,
    repo: Path = WORKSPACE_ROOT,
) -> Provenance:
    sha, dirty = git_state(repo)
    by_name = {name: sha256_file(p) for name, p in sorted((ckpt_paths or {}).items())}
    vh = _load_verify_hashes()
    eval_sha: str = vh.digest_root("eval", repo)
    ok, problems = vh.verify(repo)
    return Provenance(
        git_sha=sha,
        git_dirty=dirty,
        ckpt_sha256=combine_ckpt_hashes(by_name),
        manifest_sha256=sha256_file(manifest_path) if manifest_path is not None else NONE_HASH,
        eval_sha=eval_sha,
        hashes_verified=bool(ok),
        ckpt_sha256_by_name=by_name,
        hash_problems=tuple(problems),
        manifest_n_items=_manifest_n_items(manifest_path),
    )


def _manifest_n_items(manifest_path: str | os.PathLike[str] | None) -> int | None:
    if manifest_path is None:
        return None
    try:
        mj = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    items = mj.get("items") if isinstance(mj, dict) else mj
    return len(items) if isinstance(items, list) else None


def auth_source() -> Literal["env", "netrc", "none"]:
    """Where wandb credentials would come from. Never returns or prints the secret itself."""
    if os.environ.get("WANDB_API_KEY"):
        return "env"
    hosts = []
    if env_url := os.environ.get("WANDB_BASE_URL"):
        if h := urlparse(env_url).hostname:
            hosts.append(h)
    hosts.extend(["api.forge.coreweave.com", "api.wandb.ai"])
    try:
        nrc = netrc.netrc()
        for host in hosts:
            if nrc.authenticators(host) is not None:
                return "netrc"
    except (FileNotFoundError, netrc.NetrcParseError, OSError):
        pass
    return "none"


# --------------------------------------------------------------------------------------
# Value / table validation
# --------------------------------------------------------------------------------------
def _item(value: Any) -> Any:
    """numpy / torch single-element values -> python scalar; anything else unchanged."""
    if isinstance(value, (bool, int, float, str, bytes)) or not callable(getattr(value, "item", None)):
        return value
    try:
        return value.item()
    except (ValueError, RuntimeError):  # more than one element
        return value


def _to_scalar(key: str, value: Any, allow_nan: bool) -> float | int | bool:
    value = _item(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value) and allow_nan:
            return value
        if not math.isfinite(value):
            raise ContractError(f"metric {key!r} is not finite: {value!r}")
        return value
    raise ContractError(f"metric {key!r} must be a scalar number, got {type(value).__name__}")


def rows_to_table_data(rows: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[list[Any]]]:
    """Strict: every row must have exactly the same keys (column order = first row)."""
    if not rows:
        return [], []
    columns = list(rows[0].keys())
    colset = set(columns)
    data: list[list[Any]] = []
    for i, row in enumerate(rows):
        if set(row.keys()) != colset:
            raise ContractError(f"table row {i} has columns {sorted(row.keys())}, expected {sorted(colset)}")
        data.append([_item(row[c]) for c in columns])
    return columns, data


# --------------------------------------------------------------------------------------
# Run wrapper
# --------------------------------------------------------------------------------------
class ForgeRun:
    """Context manager around ``wandb.init`` enforcing the roadobs contract."""

    def __init__(
        self,
        *,
        stage: Stage,
        task_id: str,
        agent: str,
        split: str,
        prereg_id: str,
        provenance: Provenance,
        seed: int = 0,
        config: Mapping[str, Any] | None = None,
        tags: Iterable[str] = (),
        entity: str | None = None,
        project: str | None = None,
        mode: Literal["online", "offline", "disabled"] | None = None,
        run_dir: str | os.PathLike[str] | None = None,
        stats_pid: int | None = None,
        stats_sampling_interval: float | None = 5.0,
    ) -> None:
        if stage not in STAGES:
            raise ContractError(f"unknown stage {stage!r}; expected one of {sorted(STAGES)}")
        if not prereg_id:
            raise ContractError("prereg_id is mandatory")
        if provenance.git_dirty and stage not in DIRTY_ALLOWED_STAGES:
            raise ContractError(f"stage {stage!r} requires a clean git tree (git_sha={provenance.git_sha}); "
                                f"dirty runs are allowed only for {sorted(DIRTY_ALLOWED_STAGES)}")
        if stage in EVAL_STAGES:
            if not provenance.hashes_verified:
                raise ContractError(f"stage {stage!r} requires verified eval/ + manifests/ hashes: "
                                    f"{list(provenance.hash_problems)}")
            if NONE_HASH in (provenance.ckpt_sha256, provenance.manifest_sha256):
                raise ContractError(f"stage {stage!r} requires ckpt_sha256 and manifest_sha256")

        self.stage: str = stage
        self.task_id = task_id
        self.agent = agent
        self.split = split
        self.prereg_id = prereg_id
        self.seed = seed
        self.provenance = provenance
        self.entity = entity or os.environ.get("ROADOBS_WANDB_ENTITY", DEFAULT_ENTITY)
        self.project = project or os.environ.get("ROADOBS_WANDB_PROJECT", DEFAULT_PROJECT)
        self.mode = mode or os.environ.get("WANDB_MODE", "online")  # type: ignore[assignment]
        self.run_dir = Path(run_dir) if run_dir is not None else WORKSPACE_ROOT / "results"
        self._user_config = dict(config or {})
        self._tags = [f"agent:{agent}", f"split:{split}", f"stage:{stage}", f"prereg:{prereg_id}", *tags]
        self.stats_pid = stats_pid
        self.stats_sampling_interval = stats_sampling_interval
        self._run: Any = None
        self._finalized = False
        self._negative = False

    # -- lifecycle ---------------------------------------------------------------------
    def __enter__(self) -> Self:
        import wandb  # local import: keep `import roadobs.tracking` cheap

        if self.mode == "online" and auth_source() == "none":
            raise ContractError("online mode but no wandb credentials (~/.netrc or WANDB_API_KEY); "
                                "run `wandb login` or use --mode offline")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        config: dict[str, Any] = {
            **self.provenance.as_config(),
            "stage": self.stage, "task_id": self.task_id, "agent": self.agent, "split": self.split,
            "prereg_id": self.prereg_id, "seed": self.seed,
            "queue_job_id": os.environ.get("ROADOBS_JOB_ID", "manual"),
            "python": platform.python_version(), "wandb_version": wandb.__version__,
        }
        clash = config.keys() & self._user_config.keys()
        if clash:
            raise ContractError(f"user config may not override contract keys: {sorted(clash)}")
        config.update(self._user_config)
        settings_kwargs: dict[str, Any] = {}
        if self.mode != "disabled":
            if self.stats_sampling_interval is not None:
                settings_kwargs["x_stats_sampling_interval"] = float(self.stats_sampling_interval)
            if self.stats_pid is not None:
                settings_kwargs["x_stats_pid"] = int(self.stats_pid)
        settings = wandb.Settings(**settings_kwargs) if settings_kwargs else None
        self._run = wandb.init(
            entity=self.entity, project=self.project, job_type=self.stage, group=self.prereg_id,
            name=f"{self.agent}-{self.task_id}-{self.provenance.git_sha[:7]}-s{self.seed}",
            tags=self._tags, config=config, mode=self.mode, dir=str(self.run_dir),
            settings=settings,
        )
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> Literal[False]:
        if self._run is None:
            return False
        if exc is not None:
            is_oom = _is_oom(exc)
            self.mark_negative(f"{type(exc).__name__}: {str(exc)[:500]}", oom=is_oom)
            if is_oom:
                self._log_vram_snapshot()
            self._run.finish(exit_code=1)
            self._run = None
            return False
        if not self._finalized:
            self.mark_negative("run exited without finalize()")
            self._run.finish(exit_code=1)
            self._run = None
            raise ContractError("ForgeRun exited without finalize(): run tagged negative")
        self._run.finish(exit_code=1 if self._negative else 0)
        self._run = None
        return False

    # -- logging -----------------------------------------------------------------------
    @property
    def run(self) -> Any:
        if self._run is None:
            raise ContractError("ForgeRun is not active (use it as a context manager)")
        return self._run

    @property
    def run_id(self) -> str | None:
        return None if self._run is None else self._run.id

    @property
    def url(self) -> str | None:
        return None if self._run is None else self._run.url

    def log(self, metrics: Mapping[str, Any], step: int | None = None) -> None:
        """Scalar time-series logging (finite numbers only)."""
        clean = {k: _to_scalar(k, v, allow_nan=False) for k, v in metrics.items()}
        self.run.log(clean, step=step)

    def log_table(self, key: str, rows: Sequence[Mapping[str, Any]]) -> None:
        import wandb

        columns, data = rows_to_table_data(rows)
        if not columns:
            raise ContractError(f"table {key!r} is empty")
        self.run.log({key: wandb.Table(columns=columns, data=data)})

    def log_artifact_file(self, path: str | os.PathLike[str], name: str, artifact_type: str) -> None:
        """Small artifacts only (configs, curves, JSON). Score maps: FP16 and only at stage=final."""
        import wandb

        art = wandb.Artifact(name=name, type=artifact_type, metadata={"sha256": sha256_file(path)})
        art.add_file(str(path))
        self.run.log_artifact(art)

    def mark_negative(self, reason: str, *, oom: bool = False) -> None:
        self._negative = True
        new_tags = {"negative", *(("oom",) if oom else ())}
        self.run.tags = tuple(dict.fromkeys([*(self.run.tags or ()), *sorted(new_tags)]))
        self.run.summary.update({"negative": True, "negative_reason": reason[:1000], "oom": oom})

    def _log_vram_snapshot(self) -> None:
        torch = sys.modules.get("torch")  # never import torch (or init CUDA) from here
        try:
            if torch is not None and torch.cuda.is_initialized():
                gib = float(1 << 30)
                self.run.summary.update({
                    "vram_peak_alloc_gib": torch.cuda.max_memory_allocated() / gib,
                    "vram_peak_reserved_gib": torch.cuda.max_memory_reserved() / gib,
                })
        except Exception:  # noqa: BLE001 - best effort while already failing
            pass

    # -- final contract ----------------------------------------------------------------
    @staticmethod
    def check_counts(n_evaluated: int, n_manifest: int) -> None:
        if n_manifest <= 0:
            raise ContractError(f"empty manifest (n_manifest={n_manifest})")
        if n_evaluated != n_manifest:
            raise ContractError(f"n_evaluated ({n_evaluated}) != n_manifest ({n_manifest}): skipped images")

    def _log_rich_eval_charts(
        self,
        clean: Mapping[str, Any],
        per_image: Sequence[Mapping[str, Any]] | None,
        per_component: Sequence[Mapping[str, Any]] | None,
    ) -> None:
        """Emit rich W&B charts (scalars, bar charts, frame curves, scatters, histograms) safely (DEC-009)."""
        if self.mode == "disabled":
            return
        import wandb

        def _is_finite(val: Any) -> bool:
            return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))

        # 1. Log all finite scalar metrics so W&B populates comparison chart cards
        finite_scalars = {f"metrics/{k}": float(v) for k, v in clean.items() if _is_finite(v)}
        top_scalars = {k: float(v) for k, v in clean.items() if _is_finite(v)}
        if top_scalars:
            self.run.log({**top_scalars, **finite_scalars})

        # 2. Custom bar charts for obstacle size bins & IoU thresholds
        bin_order = [
            ("lt50", "<50 px"),
            ("50_256", "50-256 px"),
            ("256_1024", "256-1024 px"),
            ("1024_4096", "1024-4096 px"),
            ("4096_inf", "4096+ px"),
        ]
        recall_rows = [
            [label, float(clean[f"recall_bin_{key}"])]
            for key, label in bin_order
            if f"recall_bin_{key}" in clean and _is_finite(clean[f"recall_bin_{key}"])
        ]
        if recall_rows:
            tbl = wandb.Table(columns=["size_bin", "recall"], data=recall_rows)
            self.run.log({"charts/recall_by_size_bin": wandb.plot.bar(tbl, "size_bin", "recall", title="Recall by Obstacle Size Bin")})

        count_rows = [
            [label, int(clean[f"n_comp_bin_{key}"])]
            for key, label in bin_order
            if f"n_comp_bin_{key}" in clean and _is_finite(clean[f"n_comp_bin_{key}"])
        ]
        if count_rows:
            tbl = wandb.Table(columns=["size_bin", "n_components"], data=count_rows)
            self.run.log({"charts/components_by_size_bin": wandb.plot.bar(tbl, "size_bin", "n_components", title="GT Obstacles by Size Bin")})

        f1_rows = [
            [label, float(clean[k])]
            for k, label in (("f1_25", "F1@25"), ("f1_50", "F1@50"), ("f1_75", "F1@75"), ("f1_mean", "F1_mean"))
            if k in clean and _is_finite(clean[k])
        ]
        if f1_rows:
            tbl = wandb.Table(columns=["threshold", "f1"], data=f1_rows)
            self.run.log({"charts/f1_by_iou_threshold": wandb.plot.bar(tbl, "threshold", "f1", title="Component F1 by IoU Threshold")})

        det_rows = [
            [label, float(clean[k])]
            for k, label in (("tp_50", "TP@50"), ("fp_50", "FP@50"), ("fn_50", "FN@50"))
            if k in clean and _is_finite(clean[k])
        ]
        if det_rows:
            tbl = wandb.Table(columns=["category", "count"], data=det_rows)
            self.run.log({"charts/detections_iou50": wandb.plot.bar(tbl, "category", "count", title="Detections at IoU=0.50")})

        # 3. Per-image progression curves + distributions
        if per_image:
            try:
                self.run.define_metric("eval_frame/idx")
                self.run.define_metric("eval_frame/*", step_metric="eval_frame/idx")
            except Exception:
                pass
            n_imgs = len(per_image)
            step_stride = max(1, (n_imgs + 499) // 500)
            ap_vals: list[float] = []
            lat_vals: list[float] = []
            fp_vals: list[float] = []
            ap_sum, ap_cnt = 0.0, 0
            lat_sum, lat_cnt = 0.0, 0
            for idx, row in enumerate(per_image):
                ap_v = row.get("ap_image")
                lat_v = row.get("lat_ms")
                fp_v = row.get("fp_50")
                if _is_finite(ap_v):
                    ap_f = float(ap_v)
                    ap_vals.append(ap_f)
                    ap_sum += ap_f
                    ap_cnt += 1
                if _is_finite(lat_v):
                    lat_f = float(lat_v)
                    lat_vals.append(lat_f)
                    lat_sum += lat_f
                    lat_cnt += 1
                if _is_finite(fp_v):
                    fp_vals.append(float(fp_v))
                if idx % step_stride != 0 and idx != n_imgs - 1:
                    continue
                frame_log: dict[str, Any] = {"eval_frame/idx": idx}
                for key in ("ap_image", "lat_ms", "fp_50", "tp_50", "n_gt_comp", "n_pred_comp", "prevalence", "n_windows"):
                    val = row.get(key)
                    if _is_finite(val):
                        frame_log[f"eval_frame/{key}"] = float(val)
                if ap_cnt > 0:
                    frame_log["eval_frame/ap_cummean"] = ap_sum / ap_cnt
                if lat_cnt > 0:
                    frame_log["eval_frame/lat_cummean_ms"] = lat_sum / lat_cnt
                self.run.log(frame_log)

            hist_payload: dict[str, Any] = {}
            if len(ap_vals) >= 2:
                hist_payload["dist/ap_image"] = wandb.Histogram(ap_vals)
            if len(lat_vals) >= 2:
                hist_payload["dist/lat_ms"] = wandb.Histogram(lat_vals)
            if len(fp_vals) >= 2:
                hist_payload["dist/fp_50_per_image"] = wandb.Histogram(fp_vals)
            if hist_payload:
                self.run.log(hist_payload)

        # 4. Per-component scatter plots + distributions
        if per_component:
            siou_rows = [
                [float(r["area_px"]), float(r["sIoU"])]
                for r in per_component
                if _is_finite(r.get("area_px")) and _is_finite(r.get("sIoU"))
            ]
            if len(siou_rows) >= 2:
                tbl = wandb.Table(columns=["area_px", "sIoU"], data=siou_rows[:2000])
                self.run.log({"charts/component_siou_vs_area": wandb.plot.scatter(tbl, "area_px", "sIoU", title="Component sIoU vs Obstacle Area (px)")})

            hit_rows = [
                [float(r["area_px"]), float(r["hit_frac"])]
                for r in per_component
                if _is_finite(r.get("area_px")) and _is_finite(r.get("hit_frac"))
            ]
            if len(hit_rows) >= 2:
                tbl = wandb.Table(columns=["area_px", "hit_frac"], data=hit_rows[:2000])
                self.run.log({"charts/component_hitfrac_vs_area": wandb.plot.scatter(tbl, "area_px", "hit_frac", title="Component Hit Fraction vs Obstacle Area (px)")})

            comp_hist: dict[str, Any] = {}
            siou_vals = [float(r["sIoU"]) for r in per_component if _is_finite(r.get("sIoU"))]
            area_vals = [float(r["area_px"]) for r in per_component if _is_finite(r.get("area_px"))]
            hit_vals = [float(r["hit_frac"]) for r in per_component if _is_finite(r.get("hit_frac"))]
            if len(siou_vals) >= 2:
                comp_hist["dist/component_siou"] = wandb.Histogram(siou_vals)
            if len(area_vals) >= 2:
                comp_hist["dist/component_area_px"] = wandb.Histogram(area_vals)
            if len(hit_vals) >= 2:
                comp_hist["dist/component_hit_frac"] = wandb.Histogram(hit_vals)
            if comp_hist:
                self.run.log(comp_hist)

    def finalize(
        self,
        *,
        n_evaluated: int,
        n_manifest: int,
        metrics: Mapping[str, Any],
        per_image: Sequence[Mapping[str, Any]] | None = None,
        per_component: Sequence[Mapping[str, Any]] | None = None,
        allow_nan_keys: Iterable[str] = (),
        log_rich_charts: bool = True,
    ) -> None:
        """Validate and write the run summary. Any violation tags the run ``negative`` and raises."""
        if self._finalized:
            raise ContractError("finalize() called twice")
        nan_ok = set(allow_nan_keys)
        # audit #61 corr. 3: a first-N / shard subset of a manifest is never reported as a complete evaluation. The
        # manifest's own item count (provenance) decides, so a caller that forgets to declare the subset is still
        # labelled: eval_complete=0, n_manifest_full, tags subset + incomplete-eval; refused outright at stage=final.
        # audit #62 corr. 2: an UNKNOWN manifest size (no / unreadable provenance manifest) is never "complete":
        # eval_complete=0, n_manifest_full=-1 (sentinel), tags scope-unknown + incomplete-eval; refused at stage=final.
        full = self.provenance.manifest_n_items
        unknown = full is None
        subset = unknown or n_manifest != full
        scope = {"eval_complete": int(not subset), "n_manifest_full": int(full) if full is not None else -1}
        try:
            self.check_counts(n_evaluated, n_manifest)
            if full is not None and n_manifest > full:
                raise ContractError(f"n_manifest ({n_manifest}) > manifest items ({full})")
            if unknown and self.stage == "final":
                raise ContractError("stage final with an unknown manifest size (provenance manifest_n_items=None)")
            if subset and self.stage == "final":
                raise ContractError(f"stage final on a subset ({n_manifest}/{full} manifest items)")
            if per_image is not None and len(per_image) != n_manifest:
                raise ContractError(f"per_image table has {len(per_image)} rows, n_manifest={n_manifest}")
            clean = {k: _to_scalar(k, v, allow_nan=k in nan_ok) for k, v in metrics.items()}
            if self.stage in EVAL_STAGES:
                missing = [k for k in REQUIRED_EVAL_SUMMARY_KEYS if k not in clean]
                if missing:
                    raise ContractError(f"stage {self.stage!r} summary misses required keys: {missing}")
        except ContractError as e:
            self.run.summary.update({"n_evaluated": n_evaluated, "n_manifest": n_manifest})
            self.mark_negative(f"contract: {e}")
            raise
        if per_image is not None:
            self.log_table("per_image", per_image)
        if per_component:
            self.log_table("per_component", per_component)
        if log_rich_charts:
            try:
                self._log_rich_eval_charts(clean, per_image, per_component)
            except Exception as exc:  # noqa: BLE001 - charts are additive; never fail a valid run
                print(f"[roadobs.tracking] Warning: rich chart logging skipped: {exc}", file=sys.stderr, flush=True)
        if subset:
            new_tags = ("scope-unknown", "incomplete-eval") if unknown else ("subset", "incomplete-eval")
            self._tags += list(new_tags)
            try:
                self.run.tags = tuple(dict.fromkeys((*(self.run.tags or ()), *new_tags)))
                self.run.config.update({"eval_scope": "unknown_manifest_size" if unknown
                                        else f"subset_{n_manifest}_of_{full}"}, allow_val_change=True)
            except Exception as exc:  # noqa: BLE001 - the summary keys below still carry the subset label
                print(f"[roadobs.tracking] Warning: subset tag/config not set: {exc}", file=sys.stderr, flush=True)
        self.run.summary.update({**clean, **scope, "n_evaluated": n_evaluated, "n_manifest": n_manifest})
        self._finalized = True


def verify_worker_manifest_sha(recorded: str | None, manifest_path: str | os.PathLike[str], prov: Any = None) -> str:
    """Audit #62 corr. 2 (``--upload-only`` / driver upload): the manifest SHA-256 recorded by the GPU worker must equal
    the SHA-256 of the manifest file being uploaded against AND the provenance ``manifest_sha256``. A worker JSON
    without a recorded SHA cannot be verified and is refused (never uploaded as an evaluation)."""
    if not recorded or not isinstance(recorded, str) or len(recorded) != 64:
        raise ContractError(f"worker JSON records no manifest SHA-256 ({recorded!r}): upload refused (unverifiable)")
    h = hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
    if recorded != h:
        raise ContractError(f"worker manifest SHA-256 {recorded[:12]} != current {Path(manifest_path).name} {h[:12]}")
    psha = getattr(prov, "manifest_sha256", None) if prov is not None else None
    if prov is not None and psha != h:
        raise ContractError(f"provenance manifest_sha256 {str(psha)[:12]} != {Path(manifest_path).name} {h[:12]}")
    return h


def _is_oom(exc: BaseException) -> bool:
    name = type(exc).__name__
    return name == "OutOfMemoryError" or "CUDA out of memory" in str(exc) or isinstance(exc, MemoryError)


# --------------------------------------------------------------------------------------
# Smoke test (G0-06): one scalar + one artifact + both tables must be visible in Forge
# --------------------------------------------------------------------------------------
def run_smoke_test(
    *,
    mode: Literal["online", "offline", "disabled"] | None = None,
    entity: str | None = None,
    project: str | None = None,
    negative_probe: bool = False,
    run_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    prov = collect_provenance()
    manifest = [f"smoke_{i:03d}" for i in range(4)]

    # The contract must reject skipped images *before* anything reaches Forge.
    try:
        ForgeRun.check_counts(len(manifest) - 1, len(manifest))
    except ContractError:
        pass
    else:  # pragma: no cover - would mean the guard is broken
        raise RuntimeError("smoke: n_evaluated != n_manifest was NOT rejected")

    per_image = [{"image_id": iid, "seq_id": f"seq{i // 2}", "n_windows": 12, "lat_ms": 10.0 + i,
                  "ap_image": 0.5} for i, iid in enumerate(manifest)]
    per_component = [{"image_id": iid, "seq_id": f"seq{i // 2}", "comp_id": 1, "area_px": 64 * (i + 1),
                      "area_bin": "50_256" if i < 3 else "256_1024", "tau": float("nan"), "hit": i % 2 == 0,
                      "sIoU": 0.5} for i, iid in enumerate(manifest)]
    out: dict[str, Any] = {"auth": auth_source(), "git_sha": prov.git_sha, "git_dirty": prov.git_dirty,
                           "eval_sha": prov.eval_sha, "hashes_verified": prov.hashes_verified}

    with ForgeRun(stage="smoke", task_id="G0-06", agent="claude", split="synthetic", prereg_id="G0",
                  provenance=prov, mode=mode, entity=entity, project=project, run_dir=run_dir,
                  config={"purpose": "forge-smoke"}) as run:
        run.log({"smoke/scalar": 1.0})
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "smoke_provenance.json"
            p.write_text(json.dumps(prov.as_config(), indent=2), encoding="utf-8")
            run.log_artifact_file(p, name="smoke-provenance", artifact_type="smoke")
        run.finalize(n_evaluated=len(manifest), n_manifest=len(manifest), metrics={"smoke_metric": 0.5},
                     per_image=per_image, per_component=per_component)
        out.update(run_id=run.run_id, url=run.url, mode=run.mode, entity=run.entity, project=run.project)

    if negative_probe:
        with ForgeRun(stage="smoke", task_id="G0-06-neg", agent="claude", split="synthetic", prereg_id="G0",
                      provenance=prov, mode=mode, entity=entity, project=project, run_dir=run_dir) as neg:
            neg.mark_negative("negative-tag probe (expected)")
            neg.finalize(n_evaluated=1, n_manifest=1, metrics={"smoke_metric": 0.0})
            out["negative_probe_run_id"] = neg.run_id
    return out


def subset_contract_self_test() -> dict[str, bool]:
    """Audit #61 corr. 3: finalize() labels / refuses a subset of the provenance manifest (mode=disabled, tmp dirs)."""
    import dataclasses

    from roadobs.governance import check_manifest_identity  # noqa: F401 - import check only

    ok: dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as td:
        man = Path(td) / "m.json"
        man.write_text(json.dumps({"split": "X-explore", "items": [{"image_id": f"i{k}"} for k in range(5)]}))
        prov = dataclasses.replace(collect_provenance(manifest_path=man), git_dirty=False, hashes_verified=True,
                                   ckpt_sha256="0" * 64)
        ok["n_items_recorded"] = prov.manifest_n_items == 5
        met = {k: 0.5 for k in REQUIRED_EVAL_SUMMARY_KEYS}

        def fin(stage: str, n: int) -> tuple[dict[str, Any], set[str]]:
            with ForgeRun(stage=stage, task_id="subset-selftest", agent="claude", split="X-explore",  # type: ignore[arg-type]
                          prereg_id="PREREG_V2", provenance=prov, mode="disabled", run_dir=Path(td) / stage) as r:
                r.finalize(n_evaluated=n, n_manifest=n, metrics=met)
                return {k: r.run.summary[k] for k in ("eval_complete", "n_manifest_full")}, set(r._tags)

        summ, tags = fin("exp", 5)
        ok["full_complete"] = summ == {"eval_complete": 1, "n_manifest_full": 5} and "subset" not in tags
        summ, tags = fin("exp", 3)
        ok["subset_labelled"] = (summ == {"eval_complete": 0, "n_manifest_full": 5}
                                 and {"subset", "incomplete-eval"} <= tags)
        for name, stage, n in (("subset_final_refused", "final", 3), ("over_count_refused", "exp", 6)):
            try:
                fin(stage, n)
                ok[name] = False
            except ContractError:
                ok[name] = True
        # audit #62 corr. 2: unknown manifest size -> never eval_complete=1; refused at stage=final
        prov_unknown = dataclasses.replace(prov, manifest_n_items=None)

        def fin_u(stage: str) -> tuple[dict[str, Any], set[str]]:
            with ForgeRun(stage=stage, task_id="scope-selftest", agent="claude", split="X-explore",  # type: ignore[arg-type]
                          prereg_id="PREREG_V2", provenance=prov_unknown, mode="disabled",
                          run_dir=Path(td) / f"u-{stage}") as r:
                r.finalize(n_evaluated=5, n_manifest=5, metrics=met)
                return {k: r.run.summary[k] for k in ("eval_complete", "n_manifest_full")}, set(r._tags)

        summ, tags = fin_u("exp")
        ok["unknown_size_not_complete"] = (summ == {"eval_complete": 0, "n_manifest_full": -1}
                                           and {"scope-unknown", "incomplete-eval"} <= tags)
        try:
            fin_u("final")
            ok["unknown_size_final_refused"] = False
        except ContractError:
            ok["unknown_size_final_refused"] = True
        good_sha = hashlib.sha256(man.read_bytes()).hexdigest()
        ok["upload_sha_ok"] = verify_worker_manifest_sha(good_sha, man, prov) == good_sha
        for name, rec in (("upload_sha_missing_refused", None), ("upload_sha_mismatch_refused", "0" * 64)):
            try:
                verify_worker_manifest_sha(rec, man, prov)
                ok[name] = False
            except ContractError:
                ok[name] = True
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="roadobs.tracking", description="CoreWeave Forge tracking helpers")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("subset-self-test", help="audit #61: subset scope contract (mode=disabled)")
    s = sub.add_parser("smoke", help="G0-06 Forge smoke test (scalar + artifact + tables)")
    s.add_argument("--mode", choices=("online", "offline", "disabled"), default=None)
    s.add_argument("--entity", default=None)
    s.add_argument("--project", default=None)
    s.add_argument("--run-dir", default=None)
    s.add_argument("--negative-probe", action="store_true", help="also create a run tagged 'negative'")
    p = sub.add_parser("provenance", help="print provenance JSON (no secrets)")
    p.add_argument("--ckpt", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--manifest", default=None)
    args = ap.parse_args(argv)

    if args.cmd == "subset-self-test":
        res = subset_contract_self_test()
        print(json.dumps({"subset_contract_self_test": "PASS" if all(res.values()) else "FAIL", **res}))
        return 0 if all(res.values()) else 1
    if args.cmd == "smoke":
        res = run_smoke_test(mode=args.mode, entity=args.entity, project=args.project,
                             negative_probe=args.negative_probe, run_dir=args.run_dir)
        print(json.dumps(res, indent=2))
        return 0
    ckpts = dict(item.split("=", 1) for item in args.ckpt)
    prov = collect_provenance(ckpt_paths=ckpts, manifest_path=args.manifest)
    print(json.dumps({**prov.as_config(), "auth": auth_source()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
