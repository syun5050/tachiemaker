"""Task 5: project lock, atomic job state, resume and part-change scope.

State files live next to the outputs they describe:

    dataset/<dataset_id>/state.json   prepare: convert + prepare stages
    runs/<run_id>/state.json          plan: plan stage
    runs/<run_id>/review.json         reviewed combinations (separate file)

Every state write goes to a temporary file in the same directory and is
committed with os.replace. A project-level OS file lock serializes writers, so
a second process is rejected instead of overwriting the first. A state whose
job is still "running" when the lock is acquired is a previous crash: the next
run marks it "interrupted" and resumes the stages whose inputs and outputs
still verify.

Part changes use fingerprints, not timestamps:

* a changed option (for example right_arm/up) rechecks only the combinations
  that select it;
* a changed canvas, join fingerprint, fixed layer (common hair), or draw order
  rechecks every combination.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .schema import PartSet

STATE_SCHEMA = 1
PIPELINE_VERSION = "tachie-mvp/state-v1"
LOCK_NAME = ".tachiemaker.lock"


class JobInterrupted(RuntimeError):
    """Requested stop after a stage; the state remains resumable."""


class ProjectBusyError(RuntimeError):
    def __init__(self, lock_path: str | Path):
        self.lock_path = Path(lock_path)
        super().__init__(
            f"別のプロセスがこのプロジェクトを実行中です: {self.lock_path}"
        )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    text = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return sha256_bytes(text.encode("utf-8"))


def fingerprint(*parts: Any) -> str:
    return sha256_json({"parts": list(parts)})


def hash_tree(
    root: str | Path, exclude_suffixes: Iterable[str] = ()
) -> dict[str, str]:
    """SHA-256 of every regular file below root, keyed by POSIX relative path."""
    root = Path(root)
    excluded = {suffix.casefold() for suffix in exclude_suffixes}
    if not root.is_dir():
        return {}
    hashes: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.casefold() in excluded:
            continue
        hashes[path.relative_to(root).as_posix()] = sha256_file(path)
    return hashes


def hash_sidecars(root: str | Path) -> dict[str, str]:
    """SHA-256 of .txt / .tags sidecars, the caption inputs of prepare."""
    root = Path(root)
    if not root.is_dir():
        return {}
    hashes: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.casefold() in (".txt", ".tags"):
            hashes[path.relative_to(root).as_posix()] = sha256_file(path)
    return hashes


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return path


# -- project lock ----------------------------------------------------------
_HELD: set[str] = set()
_HELD_GUARD = threading.Lock()


def _lock_key(path: Path) -> str:
    return os.path.normcase(str(path.resolve()))


def _lock_fd(fd: int, lock_path: Path) -> None:
    if os.name == "nt":
        import msvcrt

        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise ProjectBusyError(lock_path) from exc
    else:
        import fcntl

        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ProjectBusyError(lock_path) from exc


def _unlock_fd(fd: int) -> None:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


class ProjectLock(AbstractContextManager["ProjectLock"]):
    """Non-blocking, project-wide OS lock; second holder gets ProjectBusyError."""

    def __init__(self, project_dir: str | Path):
        self.project_dir = Path(project_dir)
        self.path = self.project_dir / LOCK_NAME
        self._key = _lock_key(self.path)
        self._fd: int | None = None

    def __enter__(self) -> "ProjectLock":
        with _HELD_GUARD:
            if self._key in _HELD:
                raise ProjectBusyError(self.path)
            _HELD.add(self._key)
        fd: int | None = None
        try:
            self.project_dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
            os.lseek(fd, 0, os.SEEK_SET)
            _lock_fd(fd, self.path)
            self._fd = fd
            holder = json.dumps(
                {
                    "pid": os.getpid(),
                    "started_at": utc_now(),
                    "cwd": str(Path.cwd()),
                },
                ensure_ascii=False,
            ).encode("utf-8")
            size = os.fstat(fd).st_size
            payload = holder if len(holder) >= size else holder + b" " * (size - len(holder))
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, payload)
            os.fsync(fd)
            return self
        except BaseException:
            if fd is not None:
                if self._fd is not None:
                    _unlock_fd(fd)
                os.close(fd)
            with _HELD_GUARD:
                _HELD.discard(self._key)
            raise

    def __exit__(self, exc_type, exc, tb):
        if self._fd is not None:
            _unlock_fd(self._fd)
            os.close(self._fd)
            self._fd = None
        with _HELD_GUARD:
            _HELD.discard(self._key)
        return False


# -- job state -------------------------------------------------------------
class OutputRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    sha256: str
    size: int

    @classmethod
    def from_path(cls, path: str | Path, base_dir: str | Path) -> "OutputRef":
        resolved = Path(path).resolve()
        relative = resolved.relative_to(Path(base_dir).resolve()).as_posix()
        return cls(
            path=relative,
            sha256=sha256_file(resolved),
            size=resolved.stat().st_size,
        )

    def resolve(self, base_dir: str | Path) -> Path:
        return (Path(base_dir) / self.path).resolve()


StageStatus = Literal[
    "pending", "running", "completed", "failed", "interrupted", "stale"
]
JobStatus = Literal["running", "completed", "failed", "interrupted"]


class StageRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: StageStatus = "pending"
    input_hash: str | None = None
    settings_hash: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    outputs: list[OutputRef] = Field(default_factory=list)
    absent: list[str] = Field(default_factory=list)
    error: str | None = None


class JobRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = STATE_SCHEMA
    job_id: str
    kind: str
    command: str
    pid: int
    status: JobStatus = "running"
    created_at: str
    updated_at: str
    started_at: str | None = None
    finished_at: str | None = None
    input_hash: str | None = None
    settings_hash: str | None = None
    stages: dict[str, StageRecord] = Field(default_factory=dict)


class Job:
    """One state file. The caller must hold the project lock."""

    def __init__(self, path: Path, record: JobRecord, command: str):
        self.path = Path(path)
        self.base_dir = self.path.parent
        self.record = record
        self.command = command

    @classmethod
    def open(
        cls, path: str | Path, job_id: str, kind: str, command: str
    ) -> "Job":
        path = Path(path)
        record: JobRecord | None = None
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8-sig"))
                record = JobRecord.model_validate(payload)
            except (OSError, ValueError, ValidationError):
                try:
                    path.replace(
                        path.with_name(path.name + f".corrupt-{int(time.time())}")
                    )
                except OSError:
                    pass
                record = None
        if (
            record is None
            or record.schema_version != STATE_SCHEMA
            or record.job_id != job_id
            or record.kind != kind
        ):
            record = JobRecord(
                job_id=job_id,
                kind=kind,
                command=command,
                pid=os.getpid(),
                status="interrupted",
                created_at=utc_now(),
                updated_at=utc_now(),
            )
        else:
            record.command = command
            record.pid = os.getpid()
            if record.status == "running":
                record.status = "interrupted"
                for stage in record.stages.values():
                    if stage.status == "running":
                        stage.status = "interrupted"
            record.updated_at = utc_now()
        job = cls(path, record, command)
        job.save()
        return job

    def save(self) -> None:
        self.record.updated_at = utc_now()
        atomic_write_json(self.path, self.record.model_dump(mode="json"))

    def start(self) -> None:
        self.record.status = "running"
        self.record.pid = os.getpid()
        self.record.command = self.command
        self.record.started_at = utc_now()
        self.record.finished_at = None
        self.save()

    def has_stage(self, name: str) -> bool:
        return name in self.record.stages

    def stage_status(self, name: str) -> str | None:
        stage = self.record.stages.get(name)
        return None if stage is None else stage.status

    def stage_input(self, name: str) -> str | None:
        stage = self.record.stages.get(name)
        return None if stage is None else stage.input_hash

    def invalid_outputs(self, name: str) -> list[str]:
        stage = self.record.stages.get(name)
        if stage is None:
            return []
        problems: list[str] = []
        for ref in stage.outputs:
            path = ref.resolve(self.base_dir)
            if not path.is_file():
                problems.append(f"{ref.path}（欠落）")
            elif path.stat().st_size != ref.size or sha256_file(path) != ref.sha256:
                problems.append(f"{ref.path}（破損）")
        for relative in stage.absent:
            if (self.base_dir / relative).exists():
                problems.append(f"{relative}（残存）")
        return problems

    def stage_valid(self, name: str, input_hash: str) -> bool:
        return (
            self.stage_status(name) == "completed"
            and self.stage_input(name) == input_hash
            and not self.invalid_outputs(name)
        )

    def begin_stage(
        self, name: str, input_hash: str, settings_hash: str | None = None
    ) -> None:
        self.record.stages[name] = StageRecord(
            status="running",
            input_hash=input_hash,
            settings_hash=settings_hash,
            started_at=utc_now(),
        )
        self.record.status = "running"
        self.save()

    def complete_stage(
        self,
        name: str,
        outputs: Iterable[OutputRef],
        absent: Iterable[str] = (),
    ) -> None:
        stage = self.record.stages[name]
        stage.status = "completed"
        stage.outputs = list(outputs)
        stage.absent = list(absent)
        stage.finished_at = utc_now()
        stage.error = None
        self.save()

    def update_output(self, name: str, ref: OutputRef) -> None:
        stage = self.record.stages.get(name)
        if stage is None:
            return
        for index, old in enumerate(stage.outputs):
            if old.path == ref.path:
                stage.outputs[index] = ref
                break
        else:
            stage.outputs.append(ref)
        self.save()

    def fail_stage(self, name: str, error: BaseException) -> None:
        stage = self.record.stages.get(name)
        if stage is not None:
            stage.status = "failed"
            stage.error = str(error)[:1000]
            stage.finished_at = utc_now()
        self.record.status = "failed"
        self.record.finished_at = utc_now()
        self.save()

    def interrupt(self) -> None:
        self.record.status = "interrupted"
        self.record.finished_at = utc_now()
        self.save()

    def finish(self) -> None:
        self.record.status = "completed"
        self.record.finished_at = utc_now()
        completed = {
            name: stage.input_hash
            for name, stage in self.record.stages.items()
            if stage.status == "completed" and stage.input_hash is not None
        }
        self.record.input_hash = fingerprint(completed) if completed else None
        settings = {
            name: stage.settings_hash
            for name, stage in self.record.stages.items()
            if stage.status == "completed" and stage.settings_hash is not None
        }
        self.record.settings_hash = fingerprint(settings) if settings else None
        self.save()

    def raise_if_stop(self, stop_after: str | None, stage_name: str) -> None:
        if stop_after == stage_name:
            self.interrupt()
            raise JobInterrupted(f"{stage_name} の完了後に停止しました")


# -- part change scope and review state ------------------------------------
class PartsSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    set_id: str
    canvas: tuple[int, int]
    join: str = ""
    fixed: dict[str, str] = Field(default_factory=dict)
    draw_order: tuple[str, ...] = ()
    options: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def from_partset(
        cls,
        partset: PartSet,
        option_materials: dict[str, str] | None = None,
        fixed_materials: dict[str, str] | None = None,
        join: str = "",
    ) -> "PartsSnapshot":
        option_materials = option_materials or {}
        fixed_materials = fixed_materials or {}
        options = {
            f"{slot.id}:{option.id}": option_materials.get(
                f"{slot.id}:{option.id}", ""
            )
            for slot in partset.slots
            for option in slot.options
        }
        fixed = {
            layer.id: f"{int(layer.visible)}:{fixed_materials.get(layer.id, '')}"
            for layer in partset.fixed
        }
        return cls(
            set_id=partset.set_id,
            canvas=(partset.canvas.width, partset.canvas.height),
            join=join,
            fixed=fixed,
            draw_order=tuple(partset.draw_order),
            options=options,
        )


def changed_option_keys(old: PartsSnapshot, new: PartsSnapshot) -> set[str]:
    """Options whose material changed or disappeared; added options are new."""
    return {
        key
        for key, value in old.options.items()
        if new.options.get(key) != value
    }


def global_parts_changed(old: PartsSnapshot, new: PartsSnapshot) -> bool:
    return (
        old.set_id != new.set_id
        or old.canvas != new.canvas
        or old.join != new.join
        or old.fixed != new.fixed
        or old.draw_order != new.draw_order
    )


def all_combinations(partset: PartSet) -> dict[str, dict[str, str]]:
    return {
        partset.combo_id(selection): selection
        for selection in partset.combinations()
    }


def affected_combinations(
    old: PartsSnapshot,
    new: PartsSnapshot,
    combinations: dict[str, dict[str, str]],
) -> set[str]:
    if global_parts_changed(old, new):
        return set(combinations)
    changed = changed_option_keys(old, new)
    if not changed:
        return set()
    return {
        combo_id
        for combo_id, selection in combinations.items()
        if any(f"{slot}:{option}" in changed for slot, option in selection.items())
    }


class ReviewState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    set_id: str
    accepted: set[str] = Field(default_factory=set)
    needs_review: set[str] = Field(default_factory=set)

    @classmethod
    def all_accepted(cls, set_id: str, combo_ids: Iterable[str]) -> "ReviewState":
        return cls(set_id=set_id, accepted=set(combo_ids))

    def status(self, combo_id: str) -> str:
        if combo_id in self.needs_review:
            return "needs-review"
        if combo_id in self.accepted:
            return "accepted"
        return "unreviewed"

    def invalidate(self, combo_ids: Iterable[str]) -> None:
        for combo_id in combo_ids:
            self.accepted.discard(combo_id)
            self.needs_review.add(combo_id)


def save_reviews(path: str | Path, reviews: ReviewState) -> Path:
    return atomic_write_json(path, reviews.model_dump(mode="json"))


def load_reviews(path: str | Path, set_id: str) -> ReviewState:
    path = Path(path)
    if not path.is_file():
        return ReviewState(set_id=set_id)
    reviews = ReviewState.model_validate_json(
        path.read_text(encoding="utf-8-sig")
    )
    if reviews.set_id != set_id:
        raise ValueError(
            f"レビュー状態の set_id が違います: {reviews.set_id} != {set_id}"
        )
    return reviews
