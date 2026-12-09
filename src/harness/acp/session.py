"""Session state, env-driven model catalog, config options and prompt conversion."""

from __future__ import annotations

import asyncio
import binascii
import json
import logging
import os
import re
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from acp.schema import SessionConfigOptionSelect, SessionConfigSelectOption

from harness.llm import (
    MAX_IMAGE_BYTES,
    ImagePart,
    ScriptedModel,
    image_from_base64,
    sniff_image_mime,
)
from harness.protocol import CodeOnlyProtocol

log = logging.getLogger("harness.acp.session")

MODEL_CONFIG_ID = "model"
MAX_STEPS_CONFIG_ID = "max_steps"
MAX_STEPS_CHOICES: tuple[int, ...] = (10, 30, 60, 120)
MAX_PROMPT_NOTES = 20_000
HISTORY_MAX_TURNS = 20
SESSION_DIR_ENV = "HARNESS_SESSION_DIR"


class ModelNotConfigured(RuntimeError):
    """Raised at startup when neither ``HARNESS_MODEL`` nor ``HARNESS_SCRIPT`` is set."""


# ---------------------------------------------------------------------------
# Conversation history persistence (for session/resume after a restart)
# ---------------------------------------------------------------------------
class SessionHistoryStore:
    """JSON files of prior turns so ``session/resume`` survives a restart."""

    def __init__(self, root: str | Path | None = None) -> None:
        base = root or os.environ.get(SESSION_DIR_ENV)
        self._root = Path(base) if base else Path.home() / ".harness" / "sessions"
        self._lock = threading.Lock()

    @property
    def root(self) -> Path:
        return self._root

    def path_for(self, session_id: str) -> Path:
        safe = re.sub(r"[^0-9A-Za-z_.-]+", "_", session_id) or "session"
        return self._root / f"{safe}.json"

    def load(self, session_id: str) -> list[dict[str, str]]:
        """Read prior turns; malformed or missing files yield ``[]``."""
        path = self.path_for(session_id)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except Exception:  # noqa: BLE001 - corrupt history must not break resume
            log.warning("ignoring unreadable session history at %s", path)
            return []
        if not isinstance(raw, list):
            return []
        turns: list[dict[str, str]] = []
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            user = item.get("user")
            assistant = item.get("assistant")
            if isinstance(user, str) and isinstance(assistant, str):
                turns.append({"user": user, "assistant": assistant})
        return turns[-HISTORY_MAX_TURNS:]

    def save(self, session_id: str, history: list[dict[str, str]]) -> None:
        """Atomically persist the last ``HISTORY_MAX_TURNS`` turns."""
        path = self.path_for(session_id)
        payload = history[-HISTORY_MAX_TURNS:]
        try:
            with self._lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".json.tmp")
                tmp.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                os.replace(tmp, path)
        except Exception:  # noqa: BLE001 - history is best effort
            log.warning("failed to persist session history at %s", path, exc_info=True)


# ---------------------------------------------------------------------------
# ACP system prompt
# ---------------------------------------------------------------------------
@dataclass
class AcpProtocol(CodeOnlyProtocol):
    """Code-only protocol with an ACP/T3 Code preamble and MCP tool hints."""

    mcp_tools: tuple[str, ...] = ()
    shell: str = "the system shell"

    def system_prompt(self, *, recursion_enabled: bool) -> str:
        base = super().system_prompt(recursion_enabled=recursion_enabled)
        lines = [
            "",
            "You are editing the user's project through T3 Code over the Agent Client",
            "Protocol (ACP). The session cwd is the project workspace.",
            "- Use read_file / write_file / list_dir / run_command for workspace work",
            "  instead of open(), pathlib or subprocess directly, so the client sees and",
            "  approves each action.",
            f"- run_command executes in {self.shell}; prefer POSIX commands (ls, cat,",
            "  grep, find) over cmd.exe-specific ones.",
            "- Attached resources in the task text are context, not user prose.",
            "- Put the Python you want to run in the response content itself, not only in",
            "  hidden reasoning — the harness executes the response text.",
            "- Do not print() tool results or intermediate values, and keep tool output",
            "  out of chat: the client already shows each tool card and command output.",
            "  Keep the returned answer concise.",
        ]
        if self.mcp_tools:
            names = ", ".join(sorted(self.mcp_tools)[:40])
            lines += [
                "- Integration tools from MCP servers are bound as mcp_<server>_<tool>",
                "  functions; call them like normal functions.",
                f"  Available MCP tools: {names}",
            ]
        lines += [
            "- Finish by returning a concise summary of the changes you made and any",
            "  tests/commands you ran.",
        ]
        return base + "\n" + "\n".join(lines)


# ---------------------------------------------------------------------------
# Environment / model catalog
# ---------------------------------------------------------------------------
def load_model_catalog(env: Mapping[str, str] | None = None) -> list[str]:
    """Return the model catalog from ``HARNESS_MODEL`` + ``HARNESS_MODELS``."""
    environ: Mapping[str, str] = os.environ if env is None else env
    default = (environ.get("HARNESS_MODEL") or "").strip()
    if not default:
        if environ.get("HARNESS_SCRIPT"):
            default = "scripted"
        else:
            raise ModelNotConfigured(
                "HARNESS_MODEL is not set. Set HARNESS_MODEL=<model spec> "
                "(or HARNESS_SCRIPT for a scripted model) before starting harness-acp."
            )
    catalog = [default]
    for raw in (environ.get("HARNESS_MODELS") or "").split(","):
        spec = raw.strip()
        if spec and spec not in catalog:
            catalog.append(spec)
    return catalog


def scripted_payload(env: Mapping[str, str] | None = None) -> list[str]:
    """Parse ``HARNESS_SCRIPT`` (a JSON array of assistant replies)."""
    environ: Mapping[str, str] = os.environ if env is None else env
    raw = environ.get("HARNESS_SCRIPT")
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return [raw]
    if isinstance(data, list):
        return [str(item) for item in data]
    return [str(data)]


def resolve_model(spec: str) -> Any:
    """Turn a model spec into something ``ConfigOverride(model=...)`` accepts.

    ``ScriptedModel`` is stateful, so a fresh instance is returned on every call.
    ``HARNESS_STREAM=1`` makes the scripted stub emit chunks (test-only).
    """
    if spec == "scripted":
        return ScriptedModel(
            responses=scripted_payload(),
            stream=_truthy(os.environ.get("HARNESS_STREAM")),
        )
    if spec.startswith("gateway:"):
        from harness.gateway import vercel_model

        return vercel_model(spec.split(":", 1)[1])
    return spec


def _truthy(raw: str | None) -> bool:
    return (raw or "").strip().lower() not in {"", "0", "false", "no", "off"}


def parse_recursion(env: Mapping[str, str] | None = None) -> bool:
    environ: Mapping[str, str] = os.environ if env is None else env
    raw = (environ.get("HARNESS_RECURSION") or "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    return True


def parse_max_steps(env: Mapping[str, str] | None = None) -> int:
    environ: Mapping[str, str] = os.environ if env is None else env
    raw = (environ.get("HARNESS_MAX_STEPS") or "").strip()
    try:
        value = int(raw)
    except ValueError:
        return 30
    return value if value > 0 else 30


def parse_exec_timeout(env: Mapping[str, str] | None = None) -> float | None:
    environ: Mapping[str, str] = os.environ if env is None else env
    raw = (environ.get("HARNESS_EXEC_TIMEOUT") or "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if value > 0 else None


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
@dataclass
class Session:
    """Mutable per-conversation state."""

    session_id: str
    cwd: str
    catalog: list[str]
    model_spec: str
    max_steps: int
    recursion_enabled: bool = True
    exec_timeout: float | None = None
    client_reads_files: bool = False
    client_writes_files: bool = False
    history: list[dict[str, str]] = field(default_factory=list)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    cached_model: Any = field(default=None, repr=False)
    cached_model_spec: str | None = field(default=None, repr=False)
    mcp: Any = field(default=None, repr=False)
    trace: Any = field(default=None, repr=False)

    def model(self) -> Any:
        """Resolve the session model, caching it per session (never across sessions).

        Stateful models such as ``ScriptedModel`` keep their cursor for the whole
        conversation, so a multi-turn script advances between prompts.
        """
        if self.cached_model is None or self.cached_model_spec != self.model_spec:
            self.cached_model = resolve_model(self.model_spec)
            self.cached_model_spec = self.model_spec
        return self.cached_model


def new_session_id() -> str:
    return f"sess_{uuid.uuid4().hex}"


def _max_steps_choices(session: Session) -> list[int]:
    """Preset step counts plus the session's current value, sorted."""
    choices = set(MAX_STEPS_CHOICES)
    choices.add(session.max_steps)
    return sorted(choices)


def build_config_options(session: Session) -> list[SessionConfigOptionSelect]:
    """The ``session/set_config_option`` catalog shown by ACP clients (T3 Code)."""
    model_option = SessionConfigOptionSelect(
        id=MODEL_CONFIG_ID,
        name="Model",
        description="Model spec used for prompts in this session.",
        category="model",
        type="select",
        current_value=session.model_spec,
        options=[
            SessionConfigSelectOption(value=spec, name=spec)
            for spec in session.catalog
        ],
    )
    max_steps_option = SessionConfigOptionSelect(
        id=MAX_STEPS_CONFIG_ID,
        name="Max steps",
        description="Maximum number of model/tool steps per prompt.",
        category="model_config",
        type="select",
        current_value=str(session.max_steps),
        options=[
            SessionConfigSelectOption(value=str(choice), name=str(choice))
            for choice in _max_steps_choices(session)
        ],
    )
    return [model_option, max_steps_option]


def apply_initial_config_options(
    session: Session, config_options: list[Any] | None
) -> None:
    """Apply ``session/new`` initial config options (model / max_steps).

    Unknown ids and out-of-range values are ignored so a client can send a
    superset of our options.
    """
    for option in config_options or []:
        config_id = _field(option, "config_id", "configId", "id")
        value = _field(option, "value", "current_value", "currentValue")
        if not isinstance(config_id, str):
            continue
        if config_id == MODEL_CONFIG_ID:
            if isinstance(value, str) and value in session.catalog:
                session.model_spec = value
        elif config_id == MAX_STEPS_CONFIG_ID:
            try:
                parsed = int(str(value))
            except (TypeError, ValueError):
                continue
            if parsed > 0:
                session.max_steps = parsed


# ---------------------------------------------------------------------------
# Prompt content conversion
# ---------------------------------------------------------------------------
def _field(block: Any, *names: str, default: Any = None) -> Any:
    """Read a field from either a Pydantic model or a plain dict."""
    for name in names:
        if isinstance(block, Mapping):
            if name in block and block[name] is not None:
                return block[name]
        else:
            value = getattr(block, name, None)
            if value is not None:
                return value
    return default


def _block_type(block: Any) -> str | None:
    value = _field(block, "type")
    return value if isinstance(value, str) else None


def file_uri_to_path(uri: str) -> str | None:
    """Best-effort ``file://`` URI to filesystem path conversion."""
    parsed = urlparse(uri)
    if parsed.scheme != "file":
        return None
    path = unquote(parsed.path)
    if parsed.netloc and parsed.netloc not in {"", "localhost"}:
        path = f"//{parsed.netloc}{path}"
    if os.name == "nt" and len(path) > 2 and path[0] == "/" and path[2] == ":":
        path = path[1:]
    return path or None


def _describe_resource_link(block: Any) -> str:
    uri = str(_field(block, "uri", default="") or "")
    path = file_uri_to_path(uri) or uri
    name = _field(block, "name")
    title = _field(block, "title")
    description = _field(block, "description")
    label = title or name or path
    note = f"- resource_link: {path}"
    if label and label != path:
        note += f" ({label})"
    if description:
        note += f" — {description}"
    return note


def _describe_embedded_resource(block: Any) -> str:
    resource = _field(block, "resource")
    if resource is None:
        return "- resource: (empty embedded resource)"
    uri = str(_field(resource, "uri", default="") or "")
    mime = _field(resource, "mime_type", "mimeType")
    text = _field(resource, "text")
    header = "- resource: embedded content"
    if uri:
        header += f" from {uri}"
    if mime:
        header += f" [{mime}]"
    if isinstance(text, str):
        clipped = text
        if len(clipped) > MAX_PROMPT_NOTES:
            clipped = clipped[:MAX_PROMPT_NOTES] + "\n… [truncated]"
        return f"{header}\n```\n{clipped}\n```"
    if _field(resource, "blob") is not None:
        return f"{header}\n(binary blob content is not supported and was omitted)"
    return header


def describe_blocks(prompt: list[Any]) -> list[dict[str, Any]]:
    """Compact description of prompt content blocks (for the trace)."""
    described: list[dict[str, Any]] = []
    for block in prompt or []:
        kind = _block_type(block) or "unknown"
        entry: dict[str, Any] = {"type": kind}
        if kind in {None, "text"}:
            text = _field(block, "text")
            if isinstance(text, str):
                entry["chars"] = len(text)
        elif kind == "resource_link":
            uri = str(_field(block, "uri", default="") or "")
            entry["path"] = file_uri_to_path(uri) or uri
            entry["name"] = _field(block, "name")
        elif kind == "resource":
            resource = _field(block, "resource")
            entry["path"] = str(_field(resource, "uri", default="") or "")
        elif kind == "image":
            data = _field(block, "data")
            entry["mime_type"] = _field(block, "mime_type", "mimeType")
            entry["base64_chars"] = len(data) if isinstance(data, str) else 0
        described.append(entry)
    return described


_ATTACHED_IMAGE_RE = re.compile(
    r'\[Attached image "(?P<name>[^"]*)" is saved at: (?P<path>[^\]]+)\]'
)

_ATTACHED = "attached"
_NOT_ATTACHED = "not attached"
T3_USERDATA_ENV = "T3_USERDATA_DIR"
#: Amplification guards: a single prompt can never attach more than this many
#: images or this many total bytes, regardless of how many prompts/blocks say so.
MAX_IMAGES_PER_PROMPT = 8
MAX_IMAGE_TOTAL_BYTES = 32 * 1024 * 1024
#: Keep at most this many distinct drop reasons in the trace (cheap, bounded).
MAX_TRACE_DROP_REASONS = 8


@dataclass
class ImageExtraction:
    """Outcome of pulling images out of an ACP prompt.

    * ``images`` — decodable, in-budget images ready to attach.
    * ``block_status`` — one entry per ACP ``image`` block, in prompt order:
      ``"attached"`` or ``"not attached"`` (drives the model-visible notes).
    * ``placeholder_attempted`` / ``placeholder_failed`` — T3 text fallback.
    * ``drop_reasons`` — bounded, detailed reasons for the trace only.
    """

    images: list[ImagePart] = field(default_factory=list)
    block_status: list[str] = field(default_factory=list)
    placeholder_attempted: int = 0
    placeholder_failed: int = 0
    dropped: int = 0
    drop_reasons: list[str] = field(default_factory=list)
    total_bytes: int = 0

    def drop(self, reason: str) -> None:
        self.dropped += 1
        if len(self.drop_reasons) < MAX_TRACE_DROP_REASONS:
            self.drop_reasons.append(reason)

    @property
    def skipped_count(self) -> int:
        return self.dropped


def _accept_image(result: ImageExtraction, image: ImagePart) -> bool:
    """Append an image if the per-prompt count/byte caps still allow it."""
    if len(result.images) >= MAX_IMAGES_PER_PROMPT:
        result.drop("image count limit reached")
        return False
    if result.total_bytes + len(image.data) > MAX_IMAGE_TOTAL_BYTES:
        result.drop("total image size limit reached")
        return False
    result.images.append(image)
    result.total_bytes += len(image.data)
    return True


def _normalise_image_mime(mime: str) -> str:
    normalised = (mime or "").strip().lower()
    return "image/jpeg" if normalised == "image/jpg" else normalised


def _decode_image_block(block: Any) -> tuple[ImagePart | None, str]:
    """Decode one ACP ``image`` block, returning ``(image, status)``."""
    data = _field(block, "data")
    if not isinstance(data, str) or not data:
        return None, "empty image data"
    mime = _field(block, "mime_type", "mimeType")
    mime = mime if isinstance(mime, str) and mime else "image/png"
    if not mime.strip().lower().startswith("image/"):
        return None, f"unsupported mime type {mime!r}"
    uri = _field(block, "uri")
    name = os.path.basename(file_uri_to_path(str(uri)) or "") if uri else None
    try:
        part = image_from_base64(data, mime_type=mime, name=name or None)
    except (binascii.Error, IndexError, ValueError) as exc:
        log.warning("dropping image content block: %s", exc)
        return None, f"undecodable image block ({exc})"
    sniffed = sniff_image_mime(part.data)
    if sniffed is None:
        return None, "image content is not a recognised format"
    if _normalise_image_mime(mime) != sniffed:
        return None, f"declared mime {mime!r} does not match content {sniffed}"
    return ImagePart(data=part.data, mime_type=sniffed, name=part.name), _ATTACHED


def _t3_attachment_roots() -> list[Path]:
    override = os.environ.get(T3_USERDATA_ENV)
    base = Path(override) if override else Path.home() / ".t3" / "userdata"
    return [base / "attachments"]


def _allowed_image_roots(cwd: str | None) -> list[Path]:
    """Directories an attached-image path may live in (cwd + T3 attachments)."""
    candidates: list[Path] = []
    if cwd:
        candidates.append(Path(cwd))
    candidates.extend(_t3_attachment_roots())
    roots: list[Path] = []
    for root in candidates:
        try:
            roots.append(root.resolve())
        except (OSError, ValueError):
            continue
    return roots


def _within_any(path: Path, roots: list[Path]) -> bool:
    for root in roots:
        try:
            if path == root or path.is_relative_to(root):
                return True
        except (OSError, ValueError):
            continue
    return False


def _load_placeholder_image(
    path_str: str,
    roots: list[Path],
    display_name: str | None,
    seen: set[str],
) -> tuple[ImagePart | None, str]:
    try:
        raw = Path(path_str.strip())
    except (OSError, ValueError):
        return None, "invalid path"
    if not raw.is_absolute():
        return None, "path is not absolute"
    try:
        # ``strict`` + ``resolve`` follows symlinks: a link that escapes the
        # allowlist resolves outside it and is rejected by the check below.
        # ValueError covers an embedded NUL byte (POSIX) and Path validation.
        resolved = raw.resolve(strict=True)
    except (OSError, ValueError, RuntimeError):
        return None, "path does not exist"
    if not _within_any(resolved, roots):
        return None, "path is outside the allowed attachment roots"
    # Dedupe by resolved path (normalised for Windows case) before reading, so a
    # prompt repeating one placeholder cannot force repeated reads.
    key = os.path.normcase(str(resolved))
    if key in seen:
        return None, "duplicate attachment"
    seen.add(key)
    try:
        if not resolved.is_file():
            return None, "path is not a file"
        size = resolved.stat().st_size
    except OSError:
        return None, "path is unreadable"
    if size > MAX_IMAGE_BYTES:
        return None, f"file is too large ({size} bytes > {MAX_IMAGE_BYTES})"
    try:
        data = resolved.read_bytes()
    except OSError:
        return None, "path is unreadable"
    if len(data) > MAX_IMAGE_BYTES:
        return None, "file grew past the size cap"
    sniffed = sniff_image_mime(data)
    if sniffed is None:
        return None, "content is not a recognised image"
    name = display_name or raw.name
    return ImagePart(data=data, mime_type=sniffed, name=name), _ATTACHED


def extract_images_detailed(
    prompt: list[Any], cwd: str | None = None
) -> ImageExtraction:
    """Collect images from an ACP prompt, bounded and with drop reasons."""
    result = ImageExtraction()
    texts: list[str] = []
    for block in prompt or []:
        kind = _block_type(block)
        if kind == "image":
            image, status = _decode_image_block(block)
            if image is None:
                result.drop(status)
                result.block_status.append(_NOT_ATTACHED)
            elif _accept_image(result, image):
                result.block_status.append(_ATTACHED)
            else:
                result.block_status.append(_NOT_ATTACHED)
        elif kind in {None, "text"}:
            text = _field(block, "text")
            if isinstance(text, str) and text:
                texts.append(text)
    # T3 degrades attachments to placeholder text; only fall back when no ACP
    # image block produced an image (avoids double-attaching).
    if not result.images and texts:
        roots = _allowed_image_roots(cwd)
        seen: set[str] = set()
        for text in texts:
            for match in _ATTACHED_IMAGE_RE.finditer(text):
                result.placeholder_attempted += 1
                image, status = _load_placeholder_image(
                    match.group("path"), roots, match.group("name") or None, seen
                )
                if image is None:
                    result.placeholder_failed += 1
                    result.drop(status)
                elif not _accept_image(result, image):
                    result.placeholder_failed += 1
    return result


def extract_images(prompt: list[Any], cwd: str | None = None) -> list[ImagePart]:
    """Collect the images carried by an ACP prompt (blocks first, then paths)."""
    return extract_images_detailed(prompt, cwd).images


def build_task(prompt: list[Any], extraction: ImageExtraction) -> str:
    """Compose the harness ``task`` string from ACP prompt content blocks.

    ``extraction`` (from :func:`extract_images_detailed`) is required so the
    image notes are always honest: "attached" only for images we produced,
    a single generic "not attached" otherwise (never a per-path drop reason,
    which would be a local-filesystem existence/size oracle).
    """
    texts: list[str] = []
    notes: list[str] = []
    block_index = 0
    any_not_attached = False
    for block in prompt or []:
        kind = _block_type(block)
        if kind in {None, "text"}:
            text = _field(block, "text")
            if isinstance(text, str) and text:
                texts.append(text)
            continue
        if kind == "resource_link":
            notes.append(_describe_resource_link(block))
            continue
        if kind == "resource":
            notes.append(_describe_embedded_resource(block))
            continue
        if kind == "image":
            status = (
                extraction.block_status[block_index]
                if block_index < len(extraction.block_status)
                else _NOT_ATTACHED
            )
            block_index += 1
            if status == _ATTACHED:
                notes.append("- image: attached to this prompt as an image part")
            else:
                any_not_attached = True
            continue
        if kind == "audio":
            notes.append(
                "- audio: omitted (this agent does not advertise audio prompt "
                "capabilities)"
            )
            continue
        notes.append(f"- {kind}: unsupported content block, ignored")

    # One generic note for any/all drops: never a per-path existence/size oracle
    # and never amplified by a prompt repeating many bad attachments.
    if any_not_attached or extraction.placeholder_failed:
        notes.append("- image: not attached")

    task = "\n\n".join(texts).strip()
    if notes:
        section = "Attached content (not part of the user text):\n" + "\n".join(notes)
        task = f"{task}\n\n{section}" if task else section
    return task
