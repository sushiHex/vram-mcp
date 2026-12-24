"""Pure orchestration over a GPU-status function and an Ollama client.

Nothing here touches the network or a real GPU directly: callers inject a
``gpu_status_fn`` and an ``ollama`` client whose readings are
:class:`.observations.Observation`, so the whole module is exercisable with
plain fakes in tests. No ``mcp`` import.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Optional

from ._util import bytes_to_mb, utc_now
from .claims import LEDGER_ERRORS
from .models import canonical_model, is_runner, offload
from .observations import Observation
from .validation import is_count, positive_gb

_MB_PER_GB = 1024

TIGHT_MB = 1024

# Native Linux keeps cudaMalloc memory on the GPU, but managed memory can
# oversubscribe it, and no Linux interface reports its paging; see #27.
_NO_PAGING_READER = "no collector reads driver paging on this platform"


GpuReader = Callable[[], Observation[list[dict]]]


def _loaded_models(rows) -> list[dict]:
    """Normalize model rows; absent memory readings remain unknown."""
    loaded = []
    for m in rows:
        loaded.append(
            {
                "name": m.get("name"),
                "size_vram_mb": bytes_to_mb(m.get("size_vram")),
                "total_size_mb": bytes_to_mb(m.get("size")),
                "offloaded_to_cpu": offload(m)["partial_fit"],
                "expires_at": m.get("expires_at"),
                # The context the runner was loaded with; warm compares it
                # with a requested num_ctx. Only a positive int counts: True
                # == 1 and 4096.0 == 4096 would otherwise match a request.
                "context_length": _positive_int(m.get("context_length")),
            }
        )
    return loaded


@dataclass(frozen=True)
class Snapshot:
    """One capture for a status view or an individual eviction decision.

    Mutations must capture again for each candidate: another session can
    register a claim while an earlier model is being unloaded. ``pid_map`` is
    keyed by canonical name, which is how ``observe_loaded`` reports a model.
    """
    all_claims: list[dict]   # every active claim record
    pid_map: dict            # Ollama tag -> its runners' PIDs; aliases share them
    busy_map: dict           # runner PID -> True | False | None
    busy_error: Optional[str] = None    # why the driver gave no busy_map

    def claims_for(self, model: str) -> list[dict]:
        """Claims on the model, under any tag its runners serve: Ollama evicts a
        runner whichever of its tags an unload names."""
        pids = set(self.pid_map.get(model, ()))
        names = {canonical_model(model),
                 *(tag for tag, others in self.pid_map.items() if not pids.isdisjoint(others))}
        # Canonical on both sides: a hand-edited reservation may name a model too.
        return [c for c in self.all_claims
                if c.get("model") and canonical_model(c["model"]) in names]

    def pid_for(self, model: str) -> Optional[int]:
        """The runner the model's memory is accounted to: the first listed."""
        return next(iter(self.pid_map.get(model, ())), None)

    def busy_for(self, model: str) -> Optional[bool]:
        """Busy if any runner that may serve the model is; idle only if all are."""
        readings = {self.busy_map.get(pid) for pid in self.pid_map.get(model, ())}
        return True if True in readings else False if readings == {False} else None


def attach_coordination(loaded: list[dict], snap: Snapshot) -> list[dict]:
    """Each model row with its ``claims`` and ``busy`` from one Snapshot."""
    return [{**m, "claims": snap.claims_for(m["name"]), "busy": snap.busy_for(m["name"])}
            for m in loaded]


def unmonitored_runtimes(others: list[dict]) -> list[dict]:
    """Model runners holding the GPU that serve no model the configured Ollama
    reports: another Ollama's, a bare llama-server, or one whose correlation
    failed. Their VRAM is in use but no ``loaded`` entry explains it."""
    return [{"pid": p["pid"], "name": p["name"]} for p in others if is_runner(p.get("name"))]


def runner_offloads(loaded: list[dict], snap: Snapshot) -> dict[int, int]:
    """Each loaded model's runner PID → the MB it DELIBERATELY placed on the CPU.

    This is what lets :func:`pressure` tell explained non-local memory from
    genuine paging. ``total_size_mb - size_vram_mb`` is Ollama's own account of
    the split, and ``snap.pid_map`` names the OS process the driver will report
    that memory against.

    A model whose runner PID could not be correlated entitles nobody: attributing
    its offload to an unknown PID would excuse some other process's spill. Nor
    does one whose sizes are missing or contradictory: ``offloaded_to_cpu`` is
    ``None`` then, as how much Ollama placed is unknown.
    ``max`` rather than a sum where two tags resolve to one PID — they are
    aliases of ONE physical model (``ollama cp``, hf.co variants), so their
    offloads are the same memory counted twice, and summing would excuse double.
    """
    out: dict[int, int] = {}
    for m in loaded:
        pid = snap.pid_for(m["name"])
        if pid is None:
            continue
        placed = m["total_size_mb"] - m["size_vram_mb"] if m["offloaded_to_cpu"] else 0
        out[pid] = max(out.get(pid, 0), placed)
    return out


def pressure(gpus: list[dict], loaded: list[dict], process_table: list[dict],
             *, runner_offloads: Optional[dict] = None,
             non_local_total_mb: Optional[int] = None,
             paging: Optional[dict] = None) -> dict:
    """Assess one selected GPU using the available capacity and residency data.

    ``paging`` summarizes the driver's recent paging activity, where a
    collector reads it (:meth:`.wddm.Paging.summary`); only sustained paging
    reads as ``thrashing``. Non-local memory is reported but never graded: a
    full desktop GPU holds hundreds of MB of it without paging, and memory
    evicted to the backing store is not in it. Missing capacity cannot produce
    a healthy verdict.

    ``non_local_total_mb`` is the device's measured non-local memory, where a
    collector reads one (WDDM does), and is reported as ``non_local_mb``. The
    rows only attribute it, since they can miss memory (an unseen process) or
    count it twice (shared allocations): whatever no runner's offload explains
    is unexplained. Without a total, all three figures are ``None``.
    """
    free_mb = gpus[0].get("free_mb") if gpus else None
    explained_mb = unexplained_mb = None
    if non_local_total_mb is not None:
        offloads = runner_offloads or {}
        explained_mb = min(non_local_total_mb, sum(
            min(max(p.get("non_local_mb") or 0, 0), offloads.get(p["pid"], 0))
            for p in process_table))
        unexplained_mb = non_local_total_mb - explained_mb
    offloaded = [
        m["name"] for m in loaded
        if m.get("offloaded_to_cpu") and m.get("name")
    ]

    if paging is not None and paging.get("sustained"):
        state = "thrashing"
        detail = (
            "The driver is paging VRAM: its memory manager kept the GPU busy in "
            f"{paging['active_seconds']} of the last {paging['seconds']} seconds "
            f"(peak {paging['peak_percent']}% of an engine). Free VRAM or reduce load."
        )
    elif offloaded:
        state = "degraded"
        detail = (
            f"Model(s) partly on CPU: {', '.join(offloaded)}. Slower than "
            "full GPU residency, but a deliberate Ollama placement, not paging."
        )
    elif free_mb is not None and free_mb < TIGHT_MB:
        state = "tight"
        detail = (
            f"Only {free_mb} MB free; the next load will likely spill or fail."
        )
    elif free_mb is None:
        state = "unknown"
        detail = "GPU capacity is unavailable; pressure cannot be assessed."
    else:
        state = "ok"
        detail = "No VRAM pressure detected."

    return {
        "state": state,
        "free_mb": free_mb,
        "non_local_mb": non_local_total_mb,
        "explained_offload_mb": explained_mb,
        "unexplained_spill_mb": unexplained_mb,
        "paging": paging,
        "offloaded_models": offloaded,
        "detail": detail,
    }


def combined_status(
    gpu_status_fn: GpuReader, ollama, *,
    snapshot_fn=None, procinfo_fn=None, paging_fn=None,
) -> dict:
    """Collect a scoped status view with explicit observation health.

    GPU and process observations must describe the same device. Ollama model
    residency remains server-wide; only correlated selected-device runners
    contribute to the GPU pressure verdict. Each expensive source is read once.
    Unknown sources retain metadata and return null data, never fabricated zeros.
    ``paging_fn`` reads the selected GPU's driver paging (an
    ``Observation`` whose data has ``summary()``); without one, paging is
    uncovered, and ``ok`` cannot be earned.
    """
    gpu_reading = gpu_status_fn()
    # A status describes one device. Never borrow headroom from another GPU.
    gpus = gpu_reading.data[:1] if gpu_reading.known else []
    model_reading = ollama.observe_loaded()
    loaded = _loaded_models(model_reading.data) if model_reading.known else []
    observations = {"gpu": gpu_reading.metadata(), "ollama": model_reading.metadata()}
    snap = None
    # The ledger is read on every call: reservations exist without any loaded
    # model, and an unreadable ledger must never look like an empty one. Its
    # correlation with runners — a process listing and an NVML session — is
    # paid only when there are models to correlate.
    if snapshot_fn is not None:
        coordination_source = "claims+nvml" if loaded else "claims"
        try:
            snap = snapshot_fn(correlate=bool(loaded))
            observations["coordination"] = Observation(
                True, coordination_source,
                gaps={"busy": snap.busy_error} if snap.busy_error else None).metadata()
        except LEDGER_ERRORS as exc:
            observations["coordination"] = Observation.unavailable(
                coordination_source, str(exc)).metadata()
    offloads: dict = {}
    if snap is not None:
        loaded = attach_coordination(loaded, snap)
        offloads = runner_offloads(loaded, snap)
    result = {
        "gpus": gpus,
        "loaded": loaded if model_reading.known else None,
        "free_mb": gpus[0].get("free_mb") if gpus else None,
        "observations": observations,
        "scope": gpu_reading.scope,
    }
    process_reading = (procinfo_fn() if procinfo_fn is not None
                       else Observation.unavailable("processes", "Not collected"))
    if process_reading.scope and gpu_reading.scope and process_reading.scope != gpu_reading.scope:
        process_reading = Observation.unavailable(process_reading.source, "GPU scope mismatch",
                                                  scope=process_reading.scope)
    # pressure() reads the FULL table: a runner is normally the biggest holder
    # and can itself be paged. `other_processes` leaves runners out, since they
    # are already reported as model entries.
    table = process_reading.data if process_reading.known else []
    pressure_models, unplaced = loaded, []
    if procinfo_fn is not None:
        observations["processes"] = process_reading.metadata()
        others = ([p for p in table if p["pid"] not in offloads]
                  if process_reading.known else None)
        result["other_processes"] = others
        result["unmonitored_runtimes"] = None if others is None else unmonitored_runtimes(others)
        # Only a runner on the selected GPU says anything about its pressure. One
        # is elsewhere only if the whole table was read and does not list it. Of
        # several that may serve a model, all must agree.
        on_gpu = {p["pid"] for p in table}
        complete = process_reading.known and all(
            (process_reading.coverage or {}).get(f"{kind}_processes")
            for kind in ("compute", "graphics"))
        pressure_models = []
        for m in loaded:
            pids = set(snap.pid_map.get(m["name"], ())) if snap is not None else set()
            if pids and pids <= on_gpu:
                pressure_models.append(m)
            elif not pids or pids & on_gpu or not complete:
                unplaced.append(m)

    paging_reading = (paging_fn() if paging_fn is not None
                      else Observation.unavailable("paging", _NO_PAGING_READER))
    if paging_fn is not None:
        observations["paging"] = paging_reading.metadata()
    paging = paging_reading.data.summary() if paging_reading.known else None

    non_local_total = (process_reading.totals or {}).get("non_local_mb")
    verdict = result["pressure"] = pressure(
        gpus, pressure_models, table, runner_offloads=offloads,
        non_local_total_mb=non_local_total, paging=paging)
    verdict["coverage"] = {
        # A known reading that lists no GPU measured no capacity.
        "capacity": bool(gpus), "models": model_reading.known,
        "processes": process_reading.known,
        "non_local_memory": non_local_total is not None,
        "paging": paging is not None,
    }
    # `ok` is the one verdict that asserts a NEGATIVE — that nothing is wrong —
    # so it is earned only when what it depends on was read; the nearer reason is
    # named first. The other states rest on evidence they did observe, so missing
    # coverage never downgrades them. (Without capacity it is already `unknown`.)
    if verdict["state"] == "ok":
        # Partly on the CPU, or not saying: either may be this GPU running short.
        unsettled = [m["name"] for m in pressure_models + unplaced
                     if m["offloaded_to_cpu"] is not False]
        if not model_reading.known:
            verdict.update(state="unknown", detail="Ollama residency is unavailable.")
        elif unsettled:
            verdict.update(state="unknown", detail=(
                "Cannot tell whether part of these models was moved off this GPU: "
                f"{', '.join(map(str, unsettled))}."))
        elif paging is None:
            verdict.update(state="unknown", detail="Driver paging is unavailable, so it cannot be "
                                                   f"ruled out ({paging_reading.error}).")
    return result


def is_protected(model_name: str, snap: Snapshot) -> tuple[bool, dict]:
    """Is ``model_name`` unsafe to evict right now?

    Protected if EITHER an active claim exists OR its best-effort ``busy``
    signal is ``True`` — not claim-status alone, so an uncooperative caller
    that never calls ``claim()`` still can't make a real in-flight
    generation trivially interruptible. A driver that did not answer about its
    runner protects it too. Returns ``(protected, detail)``, ``detail`` =
    ``{"claims": [...], "busy": bool | None, "detail": str | None}``.
    """
    active_claims = snap.claims_for(model_name)
    busy = snap.busy_for(model_name)
    why = None
    if active_claims or busy is True:
        why = "Model is claimed or recently busy"
    elif snap.busy_error is not None and snap.pid_for(model_name) is not None:
        why = f"Cannot tell whether the model is busy: {snap.busy_error}"
    return why is not None, {"claims": active_claims, "busy": busy, "detail": why}


def reserved_mb(all_claims: list[dict]) -> int:
    """Total VRAM (MB) spoken for by active reservations, rounded up: the
    smallest one still takes headroom.

    ``all_claims`` is the ledger's already-expiry-filtered list, so every
    reservation here is live. Malformed records are skipped rather than
    raising — one unusable record must not break a status call.

    Sizes ``claims.reserve`` would refuse are skipped too, with the same
    validator: the ledger is a plain JSON file anyone can hand-edit, and a
    negative ``gb`` would SUBTRACT from the total — letting one record cancel
    another session's reservation — while NaN would poison the sum.
    """
    total = 0.0
    for record in all_claims:
        if not isinstance(record, dict) or record.get("kind") != "reservation":
            continue
        try:
            total += positive_gb(record["gb"])
        except (KeyError, ValueError):
            continue
    return math.ceil(total * _MB_PER_GB)


def can_warm(*, free_mb, reserved_mb: int, model_size_mb,
             resident: bool = False, strict: bool = False,
             margin_mb: int = 0) -> tuple[bool, dict]:
    """May a model be warmed without eating VRAM another session reserved?

    Cooperative, not enforced: vram-mcp cannot intercept an Ollama auto-load
    triggered by a direct ``/api/generate`` call from another process, so this
    gates only vram-mcp's own ``warm()``. Every refusal is overridable with
    ``force=True``.

    Refuses when reservations leave no headroom at all, or when the model's
    approximate size exceeds the headroom. Fails closed on what it cannot
    read: unknown free VRAM refuses a new load (nothing was verified), and an
    unknown size refuses while a reservation needs the headroom checked.
    ``force=True`` at the tool is the explicit override.

    ``strict`` checks the device fit even with nothing reserved: the size must
    fit within free VRAM minus reservations minus ``margin_mb``, and an unknown
    size refuses. ``headroom_mb`` then reports that net room. Ollama's own idle
    models are not counted as reclaimable; free them first (``ensure_free``).

    Returns ``(allowed, detail)`` where detail carries ``reason``,
    ``headroom_mb``, ``reserved_mb`` and ``model_size_mb``. ``reason`` never
    over-claims: ``"fits"`` means the size WAS checked against the headroom.
    """
    base = {"reserved_mb": reserved_mb, "model_size_mb": model_size_mb,
            "free_mb": free_mb, "additional_mb": 0 if resident else model_size_mb}
    if resident:
        return True, {**base, "headroom_mb": None if free_mb is None else free_mb - reserved_mb,
                      "reason": "already_resident"}
    if free_mb is None:
        return False, {**base, "headroom_mb": None, "reason": "free_unknown"}

    headroom = free_mb - reserved_mb - (margin_mb if strict else 0)
    detail = {**base, "headroom_mb": headroom}
    if not strict:
        # Nothing reserved -> nobody to protect, so this predicate stays out of
        # the way even when VRAM looks tight; making room is ensure_free's job.
        if reserved_mb <= 0:
            return True, {**detail, "reason": "no_reservations"}
        if headroom <= 0:
            return False, {**detail, "reason": "no_headroom"}
    if model_size_mb is None:
        return False, {**detail, "reason": "size_unknown"}
    if model_size_mb > headroom:
        return False, {**detail, "reason": "insufficient_headroom"}
    return True, {**detail, "reason": "fits"}


# Ollama's default and widest KV cache type; q8_0 and q4_0 take half and a
# quarter. The server's OLLAMA_KV_CACHE_TYPE is not visible to a client, so the
# widest is assumed: an estimate may run high, never low, on cache type.
KV_BYTES_PER_ELEMENT = 2
_MAX_BYTES = (1 << 63) - 1      # what Ollama itself can express


def _positive_int(value) -> Optional[int]:
    return value if is_count(value) and value > 0 else None


def kv_cache_mb(model_info, num_ctx: int,
                parallel: int = 1) -> tuple[Optional[int], Optional[str]]:
    """Estimate a model's KV cache from GGUF architecture metadata.

    ``num_ctx`` x ``parallel`` tokens x per-layer KV heads x (key + value head
    dims) x an f16 element, rounded up to whole MB. Per-layer head counts (a
    list, where hybrid models leave layers without a cache) are summed;
    otherwise the count is multiplied by ``block_count``. Head dims fall back to
    ``embedding_length / head_count``. Ollama multiplies the context by
    ``OLLAMA_NUM_PARALLEL``, which a client cannot see, so the caller declares
    it as ``parallel``.

    Returns ``(mb, None)``, or ``(None, why)`` when the metadata does not
    determine it: missing metadata is reported, never filled with a guess.
    """
    if not isinstance(model_info, dict):
        return None, "architecture metadata unavailable"
    arch = model_info.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        return None, "general.architecture missing"

    def field(name):
        return model_info.get(f"{arch}.{name}")

    blocks = _positive_int(field("block_count"))
    if blocks is None:
        return None, f"{arch}.block_count missing"
    heads_kv = field("attention.head_count_kv")
    if isinstance(heads_kv, list):
        # One count per layer, or the uncovered layers would go uncounted.
        if len(heads_kv) != blocks or not all(map(is_count, heads_kv)):
            return None, (f"{arch}.attention.head_count_kv is not one count per layer "
                          f"({blocks} layers)")
        layer_heads = sum(heads_kv)
    else:
        heads = _positive_int(heads_kv)
        if heads is None:
            return None, f"{arch}.attention.head_count_kv missing"
        layer_heads = blocks * heads
    key_dim = _positive_int(field("attention.key_length"))
    value_dim = _positive_int(field("attention.value_length"))
    if key_dim is None or value_dim is None:
        embedding = _positive_int(field("embedding_length"))
        head_count = _positive_int(field("attention.head_count"))
        if embedding is None or head_count is None or embedding % head_count:
            return None, f"{arch} attention head dimensions missing or not whole"
        key_dim = key_dim or embedding // head_count
        value_dim = value_dim or embedding // head_count
    total = num_ctx * parallel * layer_heads * (key_dim + value_dim) * KV_BYTES_PER_ELEMENT
    if total > _MAX_BYTES:
        return None, f"{arch} metadata describes an impossibly large cache"
    return bytes_to_mb(total, round_up=True), None


@dataclass(frozen=True)
class LoadEstimate:
    """What a new load needs. ``gap`` says why ``size_mb`` is unknown."""
    size_mb: Optional[int]   # weights, plus the KV cache where one was requested
    kv_mb: Optional[int]
    gap: Optional[str]
    observations: dict


def estimate_load(ollama, name: str, num_ctx: Optional[int], parallel: int) -> LoadEstimate:
    """Size loading ``name``: its on-disk size, plus the KV cache a requested
    ``num_ctx`` adds. Without an explicit context there is no KV estimate; with
    one that cannot be estimated, the whole size is unknown."""
    sizes = ollama.observe_tags()
    observations = {"sizes": sizes.metadata()}
    size = sizes.data.get(name) if sizes.known else None
    gap = None if size is not None else sizes.error or "model not listed by /api/tags"
    if num_ctx is None:
        return LoadEstimate(size, None, gap, observations)
    show = ollama.observe_show(name)
    observations["architecture"] = show.metadata()
    kv_mb, kv_gap = (kv_cache_mb(show.data, num_ctx, parallel) if show.known
                     else (None, show.error))
    if kv_mb is None:
        return LoadEstimate(
            None, None, f"KV cache for num_ctx={num_ctx} not estimated: {kv_gap}", observations)
    return LoadEstimate(None if size is None else size + kv_mb, kv_mb, gap, observations)


def ensure_free(
    target_gb: float,
    gpu_status_fn: GpuReader,
    ollama,
    settle: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
    *,
    evict_fn: Callable[[str], dict],
) -> dict:
    """Evict largest models until the selected GPU reaches the requested headroom.

    ``evict_fn(name)`` makes and reports each eviction: it rechecks protection,
    transacts the decision and verifies the result through the shared operation
    protocol, outside the ledger lock. Stop on unknown capacity or an uncertain
    mutation; a blind retry could interrupt another session's work. A target
    beyond the GPU's own capacity is refused before anything is evicted.
    """
    target_mb = math.ceil(positive_gb(target_gb) * _MB_PER_GB)
    observations = {}

    def selected_gpu() -> dict:
        reading = gpu_status_fn()
        observations["gpu"] = reading.metadata()
        return reading.data[0] if reading.known and reading.data else {}

    def report(ok: bool, outcome: str, free_mb: Optional[int], **fields) -> dict:
        return {"ok": ok, "outcome": outcome, "already_free": False, "free_mb": free_mb,
                "unloaded": [], "declined": [], "target_mb": target_mb,
                "observations": observations, **fields}

    gpu = selected_gpu()
    free, total = gpu.get("free_mb"), gpu.get("total_mb")
    if free is None:
        return report(False, "unknown", None,
                      detail="No GPU capacity reading; no models evicted")
    if total is not None and target_mb > total:
        return report(False, "refused", free, reason="exceeds_capacity", detail=(
            f"The target, {target_mb} MB, exceeds the GPU's {total} MB; no models evicted"))
    if free >= target_mb:
        return report(True, "succeeded", free, already_free=True)

    reading = ollama.observe_loaded()
    observations["ollama"] = reading.metadata()
    if not reading.known:
        return report(False, "unknown", free,
                      detail="Ollama residency unavailable; no models evicted")

    # Largest-first so we free the most VRAM with the fewest evictions.
    names = [m["name"] for m in sorted(
        _loaded_models(reading.data), key=lambda m: m["size_vram_mb"] or 0, reverse=True)]

    unloaded: list[str] = []
    declined: list[dict] = []
    attempts: list[dict] = []
    for name in names:
        attempt = evict_fn(name)
        attempts.append(attempt)
        if attempt["outcome"] == "refused":
            declined.append({"name": name, **attempt})
        elif attempt["ok"]:
            unloaded.append(name)
            if settle:
                sleep(settle)
        free = selected_gpu().get("free_mb")
        if free is None or attempt["outcome"] == "unknown" or free >= target_mb:
            break

    ok = free is not None and free >= target_mb
    outcome = ("succeeded" if ok else "unknown" if free is None or any(
        a["outcome"] == "unknown" for a in attempts) else "refused" if declined else "failed")
    return report(ok, outcome, free, unloaded=unloaded, declined=declined, attempts=attempts)


_PINNED_YEARS = 10


def _expires_is_forever(expires_at) -> bool:
    """True if ``expires_at`` denotes an effectively-never expiry (pinned).

    Ollama stores ``keep_alive=-1`` as the longest duration Go can hold, so the
    model expires about 292 years from now. Go's zero time, year 1, is a model
    with no expiry set.
    """
    # Only the year is read: fromisoformat rejects Go's fractions of a second
    # before Python 3.11.
    year = str(expires_at)[:4]
    return year.isdecimal() and (
        int(year) == 1 or int(year) >= utc_now().year + _PINNED_YEARS)


def advise(gpu_status_fn: GpuReader, ollama) -> dict:
    """Heuristic suggestions for keeping VRAM healthy.

    Returns ``{"suggestions": [str, ...]}``. Empty list means nothing to flag.
    """
    status = combined_status(gpu_status_fn, ollama)
    loaded = status["loaded"] or []
    free_mb = status["free_mb"]

    suggestions: list[str] = []

    # Multiple models resident while free VRAM is low (or unknown).
    low_free = free_mb is None or free_mb < 2 * _MB_PER_GB
    if len(loaded) > 1 and low_free:
        suggestions.append(
            "Multiple models are loaded and free VRAM is low; set "
            "OLLAMA_MAX_LOADED_MODELS=1 to keep only one model resident."
        )

    # Any model pinned effectively forever.
    pinned = [m["name"] for m in loaded if _expires_is_forever(m["expires_at"])]
    if pinned:
        names = ", ".join(str(n) for n in pinned)
        suggestions.append(
            f"Model(s) pinned in VRAM indefinitely ({names}); set a finite "
            "OLLAMA_KEEP_ALIVE (e.g. 5m) so idle models release VRAM."
        )

    return {"suggestions": suggestions, "observations": status["observations"],
            "known": status["observations"]["gpu"]["status"] == "available"
            and status["observations"]["ollama"]["status"] == "available"}
