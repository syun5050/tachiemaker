"""Task 2: pick originals, crop them, and build RGB training images.

For every original the rights ledger clears for learning use (R1.1-R1.3) the
pipeline is, in this order (R1.2):

    read + EXIF orientation -> crop -> aspect-preserving resize
    -> fill transparent pixels and margins with the configured colour
    -> 8 bit RGB PNG

The crop rectangle is measured on the orientation-corrected image. The
original is only ever read; each run re-hashes it to prove it did not change.
Every original gets exactly one provenance row, accepted or not, with a
reason, and one broken file never stops the batch.

Duplicates (R1.3 and the 2026-11-28 task 2-to-3 handoff decisions) are
judged per group: the orientation-corrected size and pixels identify the
original, and the crop rectangle is part of the training-example key, so
deliberate trims stay separate. Candidates with the same key are decided
together. Different non-empty captions hold every copy, including the first,
until the captions are fixed and the run is repeated. Otherwise one
representative is accepted, preferring a copy that carries a caption; ties go
to source_id then path. The ledger is handled in canonical (source_id, path)
order, so reversing it does not change the result.

Holdout follows the original and its group: a holdout mark on one derivative
makes every derivative of the same original or group holdout (R2.2).

Output layout (design.md "制作プロジェクトとデータ契約"):

    dataset/<dataset_id>/
      images/<source_id>.png      accepted images only
      provenance.jsonl            one row per input, accepted or not
      train.jsonl                 written by prepare (task 3)

Task 3 (prepare) reads provenance.jsonl and fills caption_before /
caption_after. train.jsonl is built from the latest accepted train rows with
a caption; rows without one stay out as 要入力. Images left on disk by older
runs are never enumerated.

Run: python -m tachiemaker.dataset --project <dir> --dataset-id <id>
Exit codes: 0 = at least one image accepted, 2 = ran but nothing accepted,
1 = setup error (missing sources folder or ledger, bad setting or id).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator, Literal, Sequence

from PIL import Image, ImageChops
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .schema import validate_id

# -- vocabulary ------------------------------------------------------------
STATUSES: tuple[str, ...] = ("accepted", "held", "excluded")
STATUS_LABELS: dict[str, str] = {"accepted": "採用", "held": "保留", "excluded": "除外"}

REASON_LABELS: dict[str, str] = {
    "accepted": "変換済み",
    "learning-use-unconfirmed": "学習利用が未確認",
    "rights-denied": "学習利用が不可",
    "ledger-missing": "素材台帳に未登録",
    "ledger-invalid": "素材台帳の書式エラー",
    "ledger-duplicate-id": "source_id の重複",
    "file-missing": "原画が見つからない",
    "unreadable": "原画を読み取れない",
    "decode-failed": "デコード失敗",
    "fully-transparent": "完全透明",
    "crop-out-of-range": "範囲外のクロップ",
    "crop-transparent": "クロップ範囲が完全に透明",
    "duplicate": "同一画素の重複",
    "duplicate-caption-conflict": "重複かつキャプション矛盾",
    "source-changed": "原画が変換中に変化",
    "internal-error": "内部エラー",
}

EXIF_ORIENTATION_TAG = 0x0112
ORIENTATION_TRANSPOSE: dict[int, Image.Transpose] = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,  # EXIF 6 = rotate 90 CW to display
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,  # EXIF 8 = rotate 90 CCW to display
}

RESAMPLE = {
    "lanczos": Image.Resampling.LANCZOS,
    "bicubic": Image.Resampling.BICUBIC,
    "bilinear": Image.Resampling.BILINEAR,
}

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})
CAPTION_SUFFIXES: tuple[str, ...] = (".txt", ".tags")
PIXEL_HASH_VERSION = b"tachiemaker/pixels/v1\x00"

_SOURCE_ID_RE = re.compile(r"^[a-z0-9]+(?:[-_][a-z0-9]+)*$")
_HEX_COLOR_RE = re.compile(r"^#[0-9a-f]{6}$")
_WINDOWS_RESERVED_RE = re.compile(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])$")
_MAX_SOURCE_ID = 64
_MAX_TEXT = 2000


# -- input contract --------------------------------------------------------
class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Size(_Model):
    width: int = Field(gt=0, le=30000)
    height: int = Field(gt=0, le=30000)


def default_buckets() -> list[Size]:
    """The initial training buckets from design.md ("MOSS 学習・推論との境界")."""
    return [Size(width=832, height=1216), Size(width=1024, height=1024)]


class CropRect(_Model):
    """Crop rectangle in pixels, measured after EXIF orientation is applied."""

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)

    @property
    def box(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.width, self.y + self.height)

    def as_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


def validate_crop(crop: CropRect, width: int, height: int) -> str | None:
    """Return a Japanese problem message when the crop leaves a width x height image."""
    if crop.x + crop.width > width or crop.y + crop.height > height:
        return (
            f"x {crop.x}-{crop.x + crop.width}, y {crop.y}-{crop.y + crop.height} が "
            f"向き補正後の {width}×{height} の外に出ています"
        )
    return None


class ConversionSettings(_Model):
    background: str = "#ffffff"
    buckets: list[Size] = Field(default_factory=default_buckets, min_length=1)
    resample: Literal["lanczos", "bicubic", "bilinear"] = "lanczos"
    holdout_groups: list[str] = Field(default_factory=list)

    @field_validator("background")
    @classmethod
    def _v_background(cls, value: str) -> str:
        value = value.strip().lower()
        if not _HEX_COLOR_RE.match(value):
            raise ValueError(f"背景色 '{value}' は #rrggbb の形式で指定してください")
        return value

    @field_validator("holdout_groups")
    @classmethod
    def _v_holdout(cls, value: list[str]) -> list[str]:
        return [group.strip() for group in value if group.strip()]


class RightsEntry(_Model):
    """One row of sources/rights.jsonl (the material rights ledger)."""

    source_id: str
    path: str
    rights_id: str
    origin: str
    terms: str
    learning_use: Literal["allowed", "denied", "unconfirmed"] = "unconfirmed"
    publishable: bool | None = None  # None = 公開可否が未確認
    group: str | None = None  # 原画グループ; None は source_id と同じ
    holdout: bool = False
    crop: CropRect | None = None  # None = 向き補正後の全範囲
    note: str = ""

    @field_validator("source_id")
    @classmethod
    def _v_source_id(cls, value: str) -> str:
        value = value.strip()
        if not _SOURCE_ID_RE.match(value) or len(value) > _MAX_SOURCE_ID:
            raise ValueError(
                f"source_id '{value}' は小文字の英数字と単一のハイフン・下線で"
                f"{_MAX_SOURCE_ID} 文字までにしてください"
            )
        return value

    @field_validator("path")
    @classmethod
    def _v_path(cls, value: str) -> str:
        return _normalise_relative_path(value)

    @field_validator("rights_id", "origin", "terms")
    @classmethod
    def _v_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("空にはできません")
        if len(value) > _MAX_TEXT:
            raise ValueError(f"{_MAX_TEXT} 文字までにしてください")
        return value

    @field_validator("group")
    @classmethod
    def _v_group(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("空にはできません（省略すると source_id を使います）")
        if "/" in value or "\\" in value:
            raise ValueError("パス区切りは使えません")
        if len(value) > 100:
            raise ValueError("100 文字までにしてください")
        return value

    @field_validator("note")
    @classmethod
    def _v_note(cls, value: str) -> str:
        return value.strip()


def _normalise_relative_path(value: str) -> str:
    """Accept backslash or slash and return a relative, slash-separated path."""
    text = value.strip().replace("\\", "/")
    if not text:
        raise ValueError("path が空です")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise ValueError(f"path '{value}' は sources からの相対パスにしてください")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise ValueError(f"path '{value}' に '..' は使えません")
    return "/".join(parts)


# -- ledger loading --------------------------------------------------------
@dataclass(frozen=True)
class LedgerProblem:
    line_no: int
    message: str
    source_id: str | None = None
    path: str | None = None
    rights_id: str | None = None
    raw_line: str = ""


@dataclass(frozen=True)
class Ledger:
    entries: list[RightsEntry]
    problems: list[LedgerProblem]

    def mentioned_paths(self) -> set[str]:
        """Every path the ledger actually mentions, valid rows or not."""
        paths = {entry.path for entry in self.entries}
        paths |= {problem.path for problem in self.problems if problem.path}
        return paths


def format_validation_error(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"]) or "(行全体)"
        parts.append(f"{location}: {error['msg']}")
    return "; ".join(parts)


def load_rights(path: str | Path) -> Ledger:
    """Read a JSONL rights ledger; a bad line becomes a problem, not an exception."""
    text = Path(path).read_text(encoding="utf-8-sig")
    entries: list[RightsEntry] = []
    problems: list[LedgerProblem] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(
                LedgerProblem(
                    line_no=line_no,
                    message=f"JSON として読めません: {exc.msg}（{exc.lineno} 行 {exc.colno} 列）",
                    raw_line=line[:200],
                )
            )
            continue
        if not isinstance(raw, dict):
            problems.append(
                LedgerProblem(
                    line_no=line_no,
                    message="1 行は JSON オブジェクトで書いてください",
                    raw_line=line[:200],
                )
            )
            continue
        source_id = raw.get("source_id") if isinstance(raw.get("source_id"), str) else None
        raw_path = raw.get("path") if isinstance(raw.get("path"), str) else None
        rights_id = raw.get("rights_id") if isinstance(raw.get("rights_id"), str) else None
        try:
            entries.append(RightsEntry.model_validate(raw))
        except ValidationError as exc:
            problems.append(
                LedgerProblem(
                    line_no=line_no,
                    message=format_validation_error(exc),
                    source_id=source_id,
                    path=raw_path,
                    rights_id=rights_id,
                    raw_line=line[:200],
                )
            )
    return Ledger(entries=entries, problems=problems)


# -- provenance record -----------------------------------------------------
class ConversionRecord(_Model):
    """One provenance row. Task 3 extends it with formatted captions."""

    source_id: str | None
    status: Literal["accepted", "held", "excluded"]
    reason_code: str
    reason: str
    source_path: str | None = None
    source_sha256: str | None = None
    rights_id: str | None = None
    origin: str = ""
    terms: str = ""
    learning_use: Literal["allowed", "denied", "unconfirmed"] | None = None
    publishable: bool | None = None
    group: str | None = None
    split: Literal["train", "holdout"] | None = None
    caption_files: list[str] = Field(default_factory=list)
    caption_before: str | None = None
    caption_after: str | None = None
    duplicate_of: str | None = None
    image: str | None = None
    image_sha256: str | None = None
    original_size: tuple[int, int] | None = None
    orientation: int | None = None
    corrected_size: tuple[int, int] | None = None
    crop: dict[str, int] | None = None
    output_size: tuple[int, int] | None = None
    scaled_size: tuple[int, int] | None = None
    offset: tuple[int, int] | None = None
    margins: tuple[int, int, int, int] | None = None
    background: str | None = None
    notes: list[str] = Field(default_factory=list)

    @property
    def status_label(self) -> str:
        return STATUS_LABELS[self.status]

    @property
    def reason_label(self) -> str:
        return REASON_LABELS.get(self.reason_code, self.reason_code)


def load_records(path: str | Path) -> list[ConversionRecord]:
    """Read back provenance.jsonl (used by task 3 and the tests)."""
    text = Path(path).read_text(encoding="utf-8-sig")
    return [
        ConversionRecord.model_validate(json.loads(line))
        for line in text.splitlines()
        if line.strip()
    ]


# -- image helpers ---------------------------------------------------------
@dataclass(frozen=True)
class LoadedImage:
    image: Image.Image  # RGBA, orientation applied
    original_size: tuple[int, int]
    orientation: int


def _read_orientation(image: Image.Image) -> int:
    try:
        value = image.getexif().get(EXIF_ORIENTATION_TAG, 1)
    except Exception:  # broken EXIF must not stop the image
        return 1
    if isinstance(value, bool) or not isinstance(value, int):
        return 1
    return value if value in ORIENTATION_TRANSPOSE else 1


def load_oriented_rgba(path: str | Path) -> LoadedImage:
    """Decode an image and apply its EXIF orientation; the caller gets RGBA."""
    with Image.open(path) as raw:
        raw.load()
        original_size = raw.size
        orientation = _read_orientation(raw)
        image = raw.convert("RGBA")
    if orientation != 1:
        image = image.transpose(ORIENTATION_TRANSPOSE[orientation])
    return LoadedImage(image=image, original_size=original_size, orientation=orientation)


def normalized_pixel_hash(image: Image.Image) -> str:
    """SHA-256 of the 8 bit RGBA pixels plus their size (task 2's duplicate key)."""
    rgba = image.convert("RGBA")
    digest = hashlib.sha256()
    digest.update(PIXEL_HASH_VERSION)
    digest.update(rgba.width.to_bytes(4, "big"))
    digest.update(rgba.height.to_bytes(4, "big"))
    digest.update(rgba.tobytes())
    return digest.hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_color(value: str) -> tuple[int, int, int]:
    value = value.strip().lower()
    if not _HEX_COLOR_RE.match(value):
        raise ValueError(f"色 '{value}' は #rrggbb の形式で指定してください")
    number = int(value[1:], 16)
    return ((number >> 16) & 0xFF, (number >> 8) & 0xFF, number & 0xFF)


def choose_bucket(width: int, height: int, buckets: Sequence[Size]) -> Size:
    """The allowed bucket whose aspect ratio is closest to the crop's."""
    aspect = width / height
    return min(buckets, key=lambda bucket: abs(math.log((bucket.width / bucket.height) / aspect)))


def _fit_inside(width: int, height: int, target: Size) -> tuple[int, int]:
    scale = min(target.width / width, target.height / height)
    new_width = max(1, min(target.width, round(width * scale)))
    new_height = max(1, min(target.height, round(height * scale)))
    return new_width, new_height


def _resize_on_colour(
    source: Image.Image, size: tuple[int, int], resample: str, colour: tuple[int, int, int]
) -> Image.Image:
    """Resize RGBA and composite it onto colour; no fringe from hidden RGB.

    The colour and the alpha are resampled as separate channels after
    multiplying the colour by the alpha, so the result does not depend on
    whether the Pillow build resizes RGBA with alpha awareness.
    """
    alpha = source.getchannel("A")
    if alpha.getextrema() == (255, 255):
        return source.convert("RGB").resize(size, RESAMPLE[resample])
    alpha_rgb = Image.merge("RGB", (alpha, alpha, alpha))
    premultiplied = ImageChops.multiply(source.convert("RGB"), alpha_rgb)
    scaled_colour = premultiplied.resize(size, RESAMPLE[resample])
    scaled_alpha = alpha.resize(size, RESAMPLE[resample])
    inverse = ImageChops.invert(scaled_alpha)
    inverse_rgb = Image.merge("RGB", (inverse, inverse, inverse))
    background = Image.new("RGB", size, colour)
    return ImageChops.add(
        scaled_colour, ImageChops.multiply(background, inverse_rgb)
    )


def render_training_image(
    image: Image.Image,
    crop: CropRect,
    target: Size,
    background: str,
    resample: str = "lanczos",
) -> tuple[Image.Image, tuple[int, int], tuple[int, int]]:
    """Crop, resize with the aspect ratio kept, fill margins, return RGB.

    The order is the required one: crop, resize, then fill transparent pixels
    and margins with the configured colour. Transparent pixels are resampled
    in premultiplied alpha so their hidden colour does not reach the edges.

    Returns (rgb, scaled_size, offset); the caller records those next to the
    final size so the padding is reproducible.
    """
    colour = parse_color(background)
    source = image.convert("RGBA").crop(crop.box)
    scaled = _fit_inside(source.width, source.height, target)
    resized = _resize_on_colour(source, scaled, resample, colour)
    canvas = Image.new("RGB", (target.width, target.height), colour)
    offset = ((target.width - scaled[0]) // 2, (target.height - scaled[1]) // 2)
    canvas.paste(resized, offset)
    return canvas, scaled, offset


def save_png_atomic(image: Image.Image, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.stem + ".", suffix=".png.tmp", dir=path.parent)
    os.close(handle)
    try:
        image.save(temporary, format="PNG")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return path


# -- paths, captions and names --------------------------------------------
def _source_file(sources_dir: Path, relative: str) -> Path:
    return sources_dir.joinpath(*relative.split("/"))


def _path_key(relative: str) -> str:
    return relative.casefold()  # Windows target: ledger paths are case-insensitive


def iter_original_files(sources_dir: Path) -> Iterator[str]:
    found = [
        path.relative_to(sources_dir).as_posix()
        for path in sources_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]
    return iter(sorted(found))


def caption_files(sources_dir: Path, relative: str) -> list[str]:
    """Sidecars that follow the design's rule: same base name, .txt / .tags."""
    base = str(PurePosixPath(relative).with_suffix(""))
    found = []
    for suffix in CAPTION_SUFFIXES:
        name = base + suffix
        if _source_file(sources_dir, name).is_file():
            found.append(name)
    return found


def read_captions(sources_dir: Path, relative: str) -> dict[str, str]:
    """Read the .txt/.tags sidecars, keyed by suffix; a BOM is removed."""
    texts: dict[str, str] = {}
    for name in caption_files(sources_dir, relative):
        suffix = PurePosixPath(name).suffix
        try:
            texts[suffix] = _source_file(sources_dir, name).read_text(
                encoding="utf-8-sig", errors="replace"
            )
        except OSError:
            continue
    return texts


def parse_tags(text: str) -> list[str]:
    """Split comma-separated tags into NFC form, deduplicated case-insensitively."""
    tags: list[str] = []
    seen: set[str] = set()
    for raw in text.split(","):
        tag = unicodedata.normalize("NFC", raw.strip())
        if not tag:
            continue
        key = tag.casefold()
        if key in seen:
            continue
        seen.add(key)
        tags.append(tag)
    return tags


def caption_text(captions: dict[str, str]) -> str:
    """The caption used for conflicts and training: description, else tags."""
    description = captions.get(".txt", "").strip()
    if description:
        return description
    return ", ".join(parse_tags(captions.get(".tags", "")))


def raw_caption_text(captions: dict[str, str]) -> str | None:
    """The input text behind the caption, before formatting (for provenance)."""
    for suffix in CAPTION_SUFFIXES:
        text = captions.get(suffix)
        if text is not None and text.strip():
            return text
    return None


def captions_conflict(sources_dir: Path, first: str, second: str) -> bool:
    """True when both inputs carry different non-empty captions."""
    left = caption_text(read_captions(sources_dir, first))
    right = caption_text(read_captions(sources_dir, second))
    return bool(left) and bool(right) and left != right


def _clean_error(exc: BaseException, source: Path, relative: str) -> str:
    """Keep the reason readable without leaking an absolute source path.

    Pillow formats the file name with repr(), so a Windows path also appears
    with doubled backslashes; both forms are replaced.
    """
    text = str(exc)
    parent = str(source.parent)
    for path in (str(source), repr(str(source))[1:-1], str(source).replace("\\", "/")):
        if path:
            text = text.replace(path, relative)
    for path in (parent, repr(parent)[1:-1], parent.replace("\\", "/")):
        if path:
            text = text.replace(path, "sources")
    return " ".join(text.split())


def _safe_stem(source_id: str) -> str:
    stem = re.sub(r"[^a-z0-9_-]+", "-", source_id.lower())
    stem = re.sub(r"-{2,}", "-", stem).strip("-._")
    if not stem:
        stem = "image"
    if _WINDOWS_RESERVED_RE.match(stem):
        stem = "src-" + stem
    return stem[:60].strip("-._") or "image"


# -- the run ---------------------------------------------------------------
@dataclass(frozen=True)
class _Candidate:
    """An input that passed the per-file checks; duplicates share its key."""

    entry: RightsEntry
    fields: dict[str, Any]
    crop: CropRect
    key: tuple[str, tuple[int, int, int, int]]
    caption: str


@dataclass(frozen=True)
class _Outcome:
    """A per-file result that never reaches the duplicate decisions."""

    entry: RightsEntry
    fields: dict[str, Any]
    status: Literal["held", "excluded"]
    reason_code: str
    reason: str


@dataclass(frozen=True)
class _GroupDecision:
    conflict: bool
    representative: str | None
    anchor: str
    reason: str = ""
    pair: tuple[str, str] | None = None


def _shorten(text: str, limit: int = 40) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _holdout_closure(
    entries: Sequence[RightsEntry],
    settings: ConversionSettings,
    identities: dict[tuple[str, str], str],
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Groups, originals and pixel identities that are all holdout (R2.2).

    A holdout mark on one derivative makes every derivative of the same
    original (orientation-corrected size and pixels, identified before the
    crop), the same file, or the same original group holdout. The closure is
    computed over every ledger row, so the result does not depend on the
    ledger order.
    """
    groups = {entry.group or entry.source_id for entry in entries if entry.holdout}
    groups |= set(settings.holdout_groups)
    paths: set[str] = set()
    pixels: set[str] = set()
    changed = True
    while changed:
        changed = False
        for entry in entries:
            group = entry.group or entry.source_id
            identity = identities.get((entry.source_id, entry.path))
            if group in groups or entry.path in paths or (identity and identity in pixels):
                if group not in groups:
                    groups.add(group)
                    changed = True
                if entry.path not in paths:
                    paths.add(entry.path)
                    changed = True
                if identity and identity not in pixels:
                    pixels.add(identity)
                    changed = True
    return frozenset(groups), frozenset(paths), frozenset(pixels)


class _Converter:
    def __init__(
        self,
        sources_dir: Path,
        images_dir: Path,
        settings: ConversionSettings,
    ) -> None:
        self.sources_dir = sources_dir
        self.images_dir = images_dir
        self.settings = settings
        self.used_names: set[str] = set()

    # -- rows -------------------------------------------------------------
    def _row(
        self,
        entry: RightsEntry,
        fields: dict[str, Any],
        status: Literal["accepted", "held", "excluded"],
        reason_code: str,
        reason: str,
        **extra: Any,
    ) -> ConversionRecord:
        return ConversionRecord(
            source_id=entry.source_id,
            status=status,
            reason_code=reason_code,
            reason=reason,
            **{**fields, **extra},
        )

    def _fields(self, entry: RightsEntry) -> dict[str, Any]:
        return {
            "source_path": entry.path,
            "rights_id": entry.rights_id,
            "origin": entry.origin,
            "terms": entry.terms,
            "learning_use": entry.learning_use,
            "publishable": entry.publishable,
            "group": entry.group or entry.source_id,
            "caption_files": caption_files(self.sources_dir, entry.path),
        }

    def _outcome_row(self, outcome: _Outcome) -> ConversionRecord:
        return self._row(
            outcome.entry,
            outcome.fields,
            outcome.status,
            outcome.reason_code,
            outcome.reason,
        )

    # -- pass 1: per-file checks -----------------------------------------
    def inspect(self, entry: RightsEntry) -> _Candidate | _Outcome:
        fields = self._fields(entry)
        source = _source_file(self.sources_dir, entry.path)
        if not source.is_file():
            return _Outcome(
                entry,
                fields,
                "excluded",
                "file-missing",
                f"原画が見つかりません: {entry.path}",
            )
        try:
            fields["source_sha256"] = file_sha256(source)
        except OSError as exc:
            return _Outcome(
                entry,
                fields,
                "excluded",
                "unreadable",
                f"原画を読み取れません: {_clean_error(exc, source, entry.path)}",
            )

        if entry.learning_use == "denied":
            return _Outcome(
                entry,
                fields,
                "excluded",
                "rights-denied",
                "素材台帳で学習利用が不可になっています",
            )
        if entry.learning_use == "unconfirmed":
            return _Outcome(
                entry,
                fields,
                "held",
                "learning-use-unconfirmed",
                "学習利用が未確認です。素材台帳で可否を確認してください",
            )

        try:
            loaded = load_oriented_rgba(source)
        except Exception as exc:  # a broken file must not stop the batch (R1.3)
            return _Outcome(
                entry,
                fields,
                "excluded",
                "decode-failed",
                "デコードできません: "
                f"{type(exc).__name__}: {_clean_error(exc, source, entry.path)}",
            )

        fields.update(
            {
                "original_size": loaded.original_size,
                "orientation": loaded.orientation,
                "corrected_size": loaded.image.size,
            }
        )
        if loaded.image.getchannel("A").getbbox() is None:
            return _Outcome(
                entry,
                fields,
                "excluded",
                "fully-transparent",
                "画像全体が完全に透明です",
            )

        width, height = loaded.image.size
        crop = entry.crop or CropRect(x=0, y=0, width=width, height=height)
        fields["crop"] = crop.as_dict()
        problem = validate_crop(crop, width, height)
        if problem:
            return _Outcome(entry, fields, "excluded", "crop-out-of-range", problem)

        cropped = loaded.image.crop(crop.box)
        if cropped.getchannel("A").getbbox() is None:
            return _Outcome(
                entry,
                fields,
                "excluded",
                "crop-transparent",
                f"クロップ {crop.as_dict()} の範囲が完全に透明です",
            )

        captions = read_captions(self.sources_dir, entry.path)
        return _Candidate(
            entry=entry,
            fields=fields,
            crop=crop,
            key=(normalized_pixel_hash(loaded.image), crop.box),
            caption=caption_text(captions),
        )

    # -- pass 2: duplicate decisions and output --------------------------
    def process_all(self, entries: Sequence[RightsEntry]) -> list[ConversionRecord]:
        results: list[_Candidate | _Outcome] = []
        seen_ids: set[str] = set()
        for entry in entries:
            key = entry.source_id.casefold()
            if key in seen_ids:
                results.append(
                    _Outcome(
                        entry,
                        self._fields(entry),
                        "excluded",
                        "ledger-duplicate-id",
                        f"source_id '{entry.source_id}' が素材台帳の中で重複しています",
                    )
                )
                continue
            seen_ids.add(key)
            try:
                results.append(self.inspect(entry))
            except Exception as exc:  # one bad original must not stop the batch (R1.3)
                results.append(
                    _Outcome(
                        entry,
                        self._fields(entry),
                        "excluded",
                        "internal-error",
                        "処理中に予期しないエラーが起きました: "
                        f"{type(exc).__name__}: "
                        f"{_clean_error(exc, _source_file(self.sources_dir, entry.path), entry.path)}",
                    )
                )

        # Holdout is decided after the pixel identities are known: the same
        # orientation-corrected, pre-crop image is the same original even when
        # it is registered under another name or group.
        identities = {
            (result.entry.source_id, result.entry.path): result.key[0]
            for result in results
            if isinstance(result, _Candidate)
        }
        holdout_groups, holdout_paths, holdout_pixels = _holdout_closure(
            entries, self.settings, identities
        )
        for result in results:
            identity = identities.get((result.entry.source_id, result.entry.path))
            holdout = (
                result.fields["group"] in holdout_groups
                or result.entry.path in holdout_paths
                or (identity is not None and identity in holdout_pixels)
            )
            result.fields["split"] = "holdout" if holdout else "train"

        groups: dict[tuple[str, tuple[int, int, int, int]], list[_Candidate]] = {}
        for result in results:
            if isinstance(result, _Candidate):
                groups.setdefault(result.key, []).append(result)
        decisions = {key: self._decide(group) for key, group in groups.items()}

        rows: list[ConversionRecord] = []
        for result in results:
            if isinstance(result, _Outcome):
                rows.append(self._outcome_row(result))
                continue
            decision = decisions[result.key]
            if decision.conflict:
                rows.append(self._conflict_row(result, decision))
            elif result.entry.source_id != decision.representative:
                rows.append(self._duplicate_row(result, decision.representative))
            else:
                try:
                    rows.append(self._accept(result))
                except Exception as exc:  # keep the batch alive
                    rows.append(self.failed(result.entry, exc))
        return rows

    def _decide(self, group: list[_Candidate]) -> _GroupDecision:
        captioned = [candidate for candidate in group if candidate.caption]
        distinct: list[str] = []
        for candidate in captioned:
            if candidate.caption not in distinct:
                distinct.append(candidate.caption)
        anchor = group[0].entry.source_id
        if len(distinct) >= 2:
            pair = self._conflict_pair(captioned)
            reason = (
                "同じ画素の重複で説明文が異なります"
                f"（'{pair[0].entry.source_id}': 「{_shorten(pair[0].caption)}」 / "
                f"'{pair[1].entry.source_id}': 「{_shorten(pair[1].caption)}」）。"
                "全件を説明の修正まで保留します"
            )
            return _GroupDecision(
                conflict=True,
                representative=None,
                anchor=anchor,
                reason=reason,
                pair=(pair[0].entry.source_id, pair[1].entry.source_id),
            )
        representative = captioned[0].entry.source_id if captioned else anchor
        return _GroupDecision(conflict=False, representative=representative, anchor=anchor)

    @staticmethod
    def _conflict_pair(captioned: Sequence[_Candidate]) -> tuple[_Candidate, _Candidate]:
        for index, first in enumerate(captioned):
            for second in captioned[index + 1 :]:
                if first.caption != second.caption:
                    return first, second
        raise AssertionError("conflict pair requested without two captions")

    def _conflict_row(
        self, candidate: _Candidate, decision: _GroupDecision
    ) -> ConversionRecord:
        pair = decision.pair
        if pair is None:
            raise AssertionError("conflict decision without a pair")
        source_id = candidate.entry.source_id
        if source_id == decision.anchor:
            if source_id == pair[0]:
                duplicate_of = pair[1]
            elif source_id == pair[1]:
                duplicate_of = pair[0]
            else:
                duplicate_of = pair[0]
        else:
            duplicate_of = decision.anchor
        return self._row(
            candidate.entry,
            candidate.fields,
            "held",
            "duplicate-caption-conflict",
            decision.reason,
            duplicate_of=duplicate_of,
            notes=["説明文を直して再実行すると保留を解除できます"],
        )

    def _duplicate_row(
        self, candidate: _Candidate, representative: str | None
    ) -> ConversionRecord:
        if representative is None:
            raise AssertionError("duplicate row without a representative")
        return self._row(
            candidate.entry,
            candidate.fields,
            "excluded",
            "duplicate",
            f"'{representative}' と同じ画素の重複です",
            duplicate_of=representative,
        )

    def _accept(self, candidate: _Candidate) -> ConversionRecord:
        source = _source_file(self.sources_dir, candidate.entry.path)
        if file_sha256(source) != candidate.fields["source_sha256"]:
            return self._row(
                candidate.entry,
                candidate.fields,
                "excluded",
                "source-changed",
                "変換中に原画が変更されました",
            )
        loaded = load_oriented_rgba(source)
        target = choose_bucket(
            candidate.crop.width, candidate.crop.height, self.settings.buckets
        )
        rgb, scaled, offset = render_training_image(
            loaded.image,
            candidate.crop,
            target,
            self.settings.background,
            self.settings.resample,
        )
        name = self._unique_name(candidate.entry.source_id)
        image_path = save_png_atomic(rgb, self.images_dir / name)
        margins = (
            offset[0],
            offset[1],
            target.width - offset[0] - scaled[0],
            target.height - offset[1] - scaled[1],
        )
        return self._row(
            candidate.entry,
            candidate.fields,
            "accepted",
            "accepted",
            f"変換済み（{target.width}×{target.height}、背景 {self.settings.background}）",
            image=f"images/{name}",
            image_sha256=file_sha256(image_path),
            output_size=(target.width, target.height),
            scaled_size=scaled,
            offset=offset,
            margins=margins,
            background=self.settings.background,
        )

    def _unique_name(self, source_id: str) -> str:
        stem = _safe_stem(source_id)
        candidate = stem
        number = 2
        while candidate.casefold() in self.used_names:
            candidate = f"{stem}-{number}"
            number += 1
        self.used_names.add(candidate.casefold())
        return f"{candidate}.png"

    def failed(self, entry: RightsEntry, exc: BaseException) -> ConversionRecord:
        """An unexpected error still becomes a row instead of stopping the batch."""
        return self._row(
            entry,
            self._fields(entry),
            "excluded",
            "internal-error",
            f"処理中に予期しないエラーが起きました: "
            f"{type(exc).__name__}: "
            f"{_clean_error(exc, _source_file(self.sources_dir, entry.path), entry.path)}",
        )


def _unregistered_row(sources_dir: Path, relative: str) -> ConversionRecord:
    fields: dict[str, Any] = {
        "source_path": relative,
        "learning_use": None,
        "publishable": None,
        "group": None,
        "split": None,
        "caption_files": caption_files(sources_dir, relative),
    }
    try:
        fields["source_sha256"] = file_sha256(_source_file(sources_dir, relative))
    except OSError:
        pass
    return ConversionRecord(
        source_id=None,
        status="held",
        reason_code="ledger-missing",
        reason="素材台帳に登録がないため、学習利用を確認できません",
        **fields,
    )


# -- results ---------------------------------------------------------------
@dataclass
class ConversionResult:
    dataset_dir: Path
    sources_dir: Path
    settings: ConversionSettings
    records: list[ConversionRecord]
    provenance_path: Path

    def by_status(self, status: str) -> list[ConversionRecord]:
        return [record for record in self.records if record.status == status]

    @property
    def accepted(self) -> list[ConversionRecord]:
        return self.by_status("accepted")

    @property
    def held(self) -> list[ConversionRecord]:
        return self.by_status("held")

    @property
    def excluded(self) -> list[ConversionRecord]:
        return self.by_status("excluded")

    def counts(self) -> dict[str, int]:
        return {status: len(self.by_status(status)) for status in STATUSES}

    def summary(self) -> str:
        counts = self.counts()
        return (
            f"採用 {counts['accepted']} / 保留 {counts['held']} / "
            f"除外 {counts['excluded']}（合計 {len(self.records)}）"
        )


def _display_width(text: str) -> int:
    return sum(
        2 if unicodedata.east_asian_width(character) in ("W", "F") else 1
        for character in text
    )


def _pad(text: str, width: int) -> str:
    return text + " " * (width - _display_width(text))


def format_table(records: Iterable[ConversionRecord]) -> str:
    rows = [("source_id", "状態", "出力", "理由")]
    for record in records:
        rows.append(
            (
                record.source_id or "(台帳外)",
                record.status_label,
                record.image or "-",
                record.reason,
            )
        )
    widths = [max(_display_width(row[i]) for row in rows) for i in range(4)]
    lines = []
    for index, row in enumerate(rows):
        line = "  ".join(_pad(row[i], widths[i]) for i in range(4)).rstrip()
        lines.append(line)
        if index == 0:
            lines.append("  ".join("-" * widths[i] for i in range(4)))
    return "\n".join(lines)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def write_provenance(path: str | Path, records: Iterable[ConversionRecord]) -> Path:
    path = Path(path)
    lines = [
        json.dumps(record.model_dump(mode="json"), ensure_ascii=False) for record in records
    ]
    atomic_write_text(path, "".join(line + "\n" for line in lines))
    return path


# -- entry points ----------------------------------------------------------
def convert_sources(
    sources_dir: str | Path,
    rights_path: str | Path,
    out_dir: str | Path,
    settings: ConversionSettings | None = None,
) -> ConversionResult:
    """Convert every ledger entry and every stray original in sources_dir.

    Writes out_dir/images/ and out_dir/provenance.jsonl. A missing ledger or a
    bad setting is an error; a bad image is a row. Ledger entries are handled
    in canonical (source_id, path) order, so reversing the ledger does not
    change the decisions. The images folder is not pruned: a rerun overwrites
    the files it writes and leaves older ones alone, so task 3 must build
    train.jsonl from the provenance rows.
    """
    sources_dir = Path(sources_dir)
    out_dir = Path(out_dir)
    rights_path = Path(rights_path)
    settings = settings or ConversionSettings()

    if not sources_dir.is_dir():
        raise FileNotFoundError(f"原画フォルダがありません: {sources_dir}")
    if not rights_path.is_file():
        raise FileNotFoundError(f"素材台帳がありません: {rights_path}")
    if out_dir.resolve() == sources_dir.resolve():
        raise ValueError("出力先を原画フォルダと同じにはできません")
    if out_dir.resolve().is_relative_to(sources_dir.resolve()):
        raise ValueError("出力先を原画フォルダの中には置けません（原画を変更しないため）")

    ledger = load_rights(rights_path)
    entries = sorted(ledger.entries, key=lambda entry: (entry.source_id, entry.path))
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    converter = _Converter(sources_dir, images_dir, settings)

    records: list[ConversionRecord] = []
    for problem in ledger.problems:
        records.append(
            ConversionRecord(
                source_id=problem.source_id,
                status="excluded",
                reason_code="ledger-invalid",
                reason=f"素材台帳 {problem.line_no} 行目: {problem.message}",
                source_path=problem.path,
                rights_id=problem.rights_id,
                notes=[problem.raw_line] if problem.raw_line else [],
            )
        )

    records.extend(converter.process_all(entries))

    mentioned = {_path_key(path) for path in ledger.mentioned_paths()}
    for relative in iter_original_files(sources_dir):
        if _path_key(relative) not in mentioned:
            records.append(_unregistered_row(sources_dir, relative))

    provenance_path = write_provenance(out_dir / "provenance.jsonl", records)
    return ConversionResult(
        dataset_dir=out_dir,
        sources_dir=sources_dir,
        settings=settings,
        records=records,
        provenance_path=provenance_path,
    )


def convert_project(
    project_dir: str | Path,
    dataset_id: str,
    settings: ConversionSettings | None = None,
    rights_name: str = "rights.jsonl",
) -> ConversionResult:
    """Convert <project>/sources into <project>/dataset/<dataset_id>."""
    project_dir = Path(project_dir)
    validate_id(dataset_id, "データセット ID")
    sources_dir = project_dir / "sources"
    if not sources_dir.is_dir():
        raise FileNotFoundError(f"原画フォルダがありません: {sources_dir}")
    rights_path = sources_dir / rights_name
    if not rights_path.is_file():
        raise FileNotFoundError(f"素材台帳がありません: {rights_path}")
    return convert_sources(
        sources_dir, rights_path, project_dir / "dataset" / dataset_id, settings
    )


def _parse_bucket(text: str) -> Size:
    match = re.fullmatch(r"(\d+)\s*[xX×]\s*(\d+)", text.strip())
    if not match:
        raise argparse.ArgumentTypeError(f"'{text}' は WIDTHxHEIGHT の形式で指定してください")
    try:
        return Size(width=int(match.group(1)), height=int(match.group(2)))
    except ValidationError as exc:
        raise argparse.ArgumentTypeError(format_validation_error(exc)) from exc


def add_conversion_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--background", default="#ffffff", help="余白と透明部分を埋める色 #rrggbb"
    )
    parser.add_argument(
        "--bucket",
        action="append",
        type=_parse_bucket,
        default=None,
        metavar="WxH",
        help="許可する出力寸法（複数指定可、既定 832x1216 と 1024x1024）",
    )
    parser.add_argument(
        "--holdout-group",
        action="append",
        default=[],
        help="検証用（train.jsonl から除く）原画グループ",
    )
    parser.add_argument(
        "--resample",
        choices=sorted(RESAMPLE),
        default="lanczos",
        help="縮小の補間方法（既定 lanczos）",
    )


def settings_from_args(args: argparse.Namespace) -> ConversionSettings:
    return ConversionSettings(
        background=args.background,
        buckets=args.bucket or default_buckets(),
        resample=args.resample,
        holdout_groups=args.holdout_group,
    )


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="python -m tachiemaker.dataset",
        description="原画を選別し、クロップと学習用 RGB 画像への変換を行います。",
    )
    parser.add_argument("--project", required=True, help="制作フォルダ（sources/ を持つ）")
    parser.add_argument("--dataset-id", required=True, help="dataset/<dataset_id>/ の名前")
    parser.add_argument(
        "--rights",
        default=None,
        help="素材台帳（既定: <project>/sources/rights.jsonl）",
    )
    add_conversion_arguments(parser)
    args = parser.parse_args(argv)

    try:
        settings = settings_from_args(args)
    except ValidationError as exc:
        print(f"設定が不正です: {format_validation_error(exc)}", file=sys.stderr)
        return 1

    project_dir = Path(args.project)
    rights_path = Path(args.rights) if args.rights else project_dir / "sources" / "rights.jsonl"
    try:
        validate_id(args.dataset_id, "データセット ID")
        result = convert_sources(
            project_dir / "sources",
            rights_path,
            project_dir / "dataset" / args.dataset_id,
            settings,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"変換できません: {exc}", file=sys.stderr)
        return 1

    print(format_table(result.records))
    print()
    print(f"データセット: {result.dataset_dir}")
    print(f"変換記録: {result.provenance_path}")
    print(result.summary())
    return 0 if result.counts()["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
