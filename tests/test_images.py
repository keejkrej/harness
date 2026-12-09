"""Image prompt support: ACP image blocks, T3 path fallback, and wire format."""

from __future__ import annotations

import base64
import json
import os

import pytest

from acp.schema import ImageContentBlock, TextContentBlock
from harness.acp.session import (
    MAX_IMAGES_PER_PROMPT,
    build_task,
    describe_blocks,
    extract_images,
    extract_images_detailed,
)
from harness.invoke import invoke
from harness.llm import ChatMessage, Completion, ImagePart, image_from_path
from harness.openai_http import _message_payload

# A 1x1 transparent PNG.
PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmM"
    "IQAAAABJRU5ErkJggg=="
)
PNG_B64 = base64.b64encode(PNG_BYTES).decode("ascii")


def test_extract_images_from_acp_image_block():
    prompt = [
        {"type": "text", "text": "what is this"},
        {"type": "image", "data": PNG_B64, "mimeType": "image/png"},
    ]
    images = extract_images(prompt)
    assert len(images) == 1
    assert images[0].data == PNG_BYTES
    assert images[0].mime_type == "image/png"


def test_extract_images_from_real_acp_image_block():
    # A genuine pydantic ACP content block, not a plain dict.
    block = ImageContentBlock(data=PNG_B64, mime_type="image/png")
    images = extract_images([TextContentBlock(text="look"), block])
    assert len(images) == 1
    assert images[0].data == PNG_BYTES
    assert images[0].mime_type == "image/png"


def test_real_acp_image_block_flows_into_first_user_message():
    from harness import configure

    prompt = [
        TextContentBlock(text="describe this picture"),
        ImageContentBlock(data=PNG_B64, mime_type="image/png"),
    ]
    extraction = extract_images_detailed(prompt)
    images = extraction.images
    task = build_task(prompt, extraction)
    assert "describe this picture" in task
    assert "attached to this prompt as an image part" in task
    assert "not attached" not in task

    model = _CapturingModel()
    configure(model=model, max_steps=3)
    invoke(images=images, task=task)

    first_user = next(m for m in model.seen[0] if m.role == "user")
    assert len(first_user.images) == 1
    assert first_user.images[0].data == PNG_BYTES
    assert first_user.images[0].mime_type == "image/png"



def test_extract_images_falls_back_to_t3_path_placeholder(tmp_path):
    path = tmp_path / "image.png"
    path.write_bytes(PNG_BYTES)
    prompt = [
        {
            "type": "text",
            "text": (
                "did t3code render the message incorrectly\n\n"
                f'[Attached image "image.png" is saved at: {path}]'
            ),
        }
    ]
    images = extract_images(prompt, cwd=str(tmp_path))
    assert len(images) == 1
    assert images[0].data == PNG_BYTES
    assert images[0].name == "image.png"


def test_extract_images_ignores_missing_path(tmp_path):
    prompt = [
        {
            "type": "text",
            "text": f'[Attached image "gone.png" is saved at: {tmp_path / "gone.png"}]',
        }
    ]
    assert extract_images(prompt, cwd=str(tmp_path)) == []


def test_extract_images_placeholder_relative_path_rejected(tmp_path):
    (tmp_path / "rel.png").write_bytes(PNG_BYTES)
    prompt = [{"type": "text", "text": '[Attached image "rel.png" is saved at: rel.png]'}]
    assert extract_images(prompt, cwd=str(tmp_path)) == []


def test_extract_images_placeholder_outside_allowlist_rejected(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    path = elsewhere / "secret.png"
    path.write_bytes(PNG_BYTES)
    prompt = [
        {"type": "text", "text": f'[Attached image "secret.png" is saved at: {path}]'}
    ]
    # Only ``workspace`` is permitted; a path that resolves outside it is dropped.
    assert extract_images(prompt, cwd=str(workspace)) == []


def test_extract_images_placeholder_non_image_rejected(tmp_path):
    path = tmp_path / "fake.png"  # image extension, but not image bytes
    path.write_bytes(b"this is definitely not an image payload")
    prompt = [
        {"type": "text", "text": f'[Attached image "fake.png" is saved at: {path}]'}
    ]
    assert extract_images(prompt, cwd=str(tmp_path)) == []


def test_extract_images_placeholder_size_cap(tmp_path, monkeypatch):
    monkeypatch.setattr("harness.acp.session.MAX_IMAGE_BYTES", 32)
    path = tmp_path / "big.png"
    path.write_bytes(PNG_BYTES + b"\x00" * 64)
    prompt = [
        {"type": "text", "text": f'[Attached image "big.png" is saved at: {path}]'}
    ]
    assert extract_images(prompt, cwd=str(tmp_path)) == []


def test_extract_images_accepts_t3_attachments_root(tmp_path, monkeypatch):
    userdata = tmp_path / "userdata"
    attachments = userdata / "attachments"
    attachments.mkdir(parents=True)
    path = attachments / "att-1234.png"
    path.write_bytes(PNG_BYTES)
    monkeypatch.setenv("T3_USERDATA_DIR", str(userdata))
    prompt = [
        {"type": "text", "text": f'[Attached image "att-1234.png" is saved at: {path}]'}
    ]
    # No cwd passed: the T3 attachments root alone is enough.
    images = extract_images(prompt)
    assert len(images) == 1
    assert images[0].data == PNG_BYTES
    assert images[0].name == "att-1234.png"


def test_extract_images_image_block_strict_base64_drops_garbage():
    prompt = [
        {"type": "image", "data": "not-valid-base64!!!", "mimeType": "image/png"}
    ]
    assert extract_images(prompt) == []


def test_extract_images_image_block_rejects_non_image_mime():
    block = ImageContentBlock(data=PNG_B64, mime_type="text/plain")
    assert extract_images([block]) == []


def test_extract_images_image_block_rejects_mime_content_mismatch():
    gif = base64.b64encode(b"GIF89a" + b"\x00" * 32).decode("ascii")
    block = {"type": "image", "data": gif, "mimeType": "image/png"}
    assert extract_images([block]) == []


def test_extract_images_image_block_size_cap(monkeypatch):
    monkeypatch.setattr("harness.llm.MAX_IMAGE_BYTES", len(PNG_BYTES) - 1)
    block = {"type": "image", "data": PNG_B64, "mimeType": "image/png"}
    assert extract_images([block]) == []


def test_build_task_marks_dropped_images_as_not_attached():
    block = ImageContentBlock(data=PNG_B64, mime_type="text/plain")
    prompt = [TextContentBlock(text="look"), block]
    task = build_task(prompt, extract_images_detailed(prompt))
    assert "not attached" in task
    assert "attached to this prompt" not in task
    # Generic only: no per-path existence/size oracle leaks into the task text.
    assert "outside" not in task
    assert "too large" not in task


def test_build_task_marks_attached_image_honestly():
    block = ImageContentBlock(data=PNG_B64, mime_type="image/png")
    prompt = [TextContentBlock(text="look"), block]
    task = build_task(prompt, extract_images_detailed(prompt))
    assert "attached to this prompt as an image part" in task
    assert "not attached" not in task


def test_build_task_requires_extraction():
    # There must be exactly one way to build the task: with a real extraction.
    with pytest.raises(TypeError):
        build_task([{"type": "text", "text": "hello"}])


def test_build_task_no_longer_drops_images():
    prompt = [{"type": "image", "data": PNG_B64, "mimeType": "image/png"}]
    task = build_task(prompt, extract_images_detailed(prompt))
    assert "attached to this prompt as an image part" in task
    assert "image" in task


def test_extract_images_data_uri_without_comma_rejected():
    block = {"type": "image", "data": "data:image/png;base64", "mimeType": "image/png"}
    assert extract_images([block]) == []


def test_extract_images_tolerates_whitespace_in_base64():
    wrapped = PNG_B64[:8] + "\n" + PNG_B64[8:16] + " \r\n" + PNG_B64[16:]
    block = {"type": "image", "data": wrapped, "mimeType": "image/png"}
    images = extract_images([block])
    assert len(images) == 1
    assert images[0].data == PNG_BYTES


def test_extract_images_mime_check_is_case_insensitive():
    block = {"type": "image", "data": PNG_B64, "mimeType": "IMAGE/PNG"}
    images = extract_images([block])
    assert len(images) == 1
    assert images[0].mime_type == "image/png"


def test_extract_images_nul_path_rejected(tmp_path):
    text = (
        f'[Attached image "nul.png" is saved at: '
        f'{tmp_path}{os.sep}nul\x00.png]'
    )
    assert extract_images([{"type": "text", "text": text}], cwd=str(tmp_path)) == []


def test_extract_images_symlink_escape_rejected(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    real = outside / "real.png"
    real.write_bytes(PNG_BYTES)
    link = workspace / "link.png"
    try:
        link.symlink_to(real)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation not permitted on this platform")
    prompt = [
        {"type": "text", "text": f'[Attached image "link.png" is saved at: {link}]'}
    ]
    assert extract_images(prompt, cwd=str(workspace)) == []


def test_extract_images_dedupes_repeated_placeholders(tmp_path):
    path = tmp_path / "dup.png"
    path.write_bytes(PNG_BYTES)
    line = f'[Attached image "dup.png" is saved at: {path}]'
    prompt = [{"type": "text", "text": f"{line} {line} {line}"}]
    extraction = extract_images_detailed(prompt, cwd=str(tmp_path))
    assert len(extraction.images) == 1
    assert extraction.placeholder_failed == 2
    assert extraction.placeholder_attempted == 3


def test_extract_images_count_cap(tmp_path):
    paths = []
    for i in range(MAX_IMAGES_PER_PROMPT + 3):
        path = tmp_path / f"img{i}.png"
        path.write_bytes(PNG_BYTES)
        paths.append(path)
    text = " ".join(
        f'[Attached image "img{i}.png" is saved at: {path}]'
        for i, path in enumerate(paths)
    )
    extraction = extract_images_detailed(
        [{"type": "text", "text": text}], cwd=str(tmp_path)
    )
    assert len(extraction.images) == MAX_IMAGES_PER_PROMPT
    assert extraction.placeholder_failed == 3


def test_describe_blocks_records_image_metadata():
    described = describe_blocks(
        [{"type": "image", "data": PNG_B64, "mimeType": "image/png"}]
    )
    assert described == [
        {"type": "image", "mime_type": "image/png", "base64_chars": len(PNG_B64)}
    ]


def test_message_payload_uses_image_url_parts():
    message = ChatMessage(
        role="user",
        content="look",
        images=[ImagePart(data=PNG_BYTES, mime_type="image/png")],
    )
    payload = _message_payload(message)
    assert payload["role"] == "user"
    assert payload["content"][0] == {"type": "text", "text": "look"}
    assert payload["content"][1]["type"] == "image_url"
    assert payload["content"][1]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )


def test_message_payload_stays_a_string_without_images():
    payload = _message_payload(ChatMessage(role="user", content="plain"))
    assert payload == {"role": "user", "content": "plain"}


def test_image_from_path_guesses_mime(tmp_path):
    path = tmp_path / "shot.jpg"
    path.write_bytes(b"jpegbytes")
    image = image_from_path(str(path))
    assert image.mime_type == "image/jpeg"
    assert image.name == "shot.jpg"


class _CapturingModel:
    """Completer that records the transcript and returns a fixed reply."""

    def __init__(self) -> None:
        self.seen: list[list[ChatMessage]] = []

    def complete_sync(self, messages: list[ChatMessage]) -> Completion:
        self.seen.append(list(messages))
        return Completion(content="return 'ok'", tokens=1)


def test_invoke_attaches_images_to_the_first_user_message():
    from harness import configure

    model = _CapturingModel()
    configure(model=model, max_steps=3)
    image = ImagePart(data=PNG_BYTES, mime_type="image/png")
    result = invoke(images=[image], task="describe the picture")
    assert result == "ok"
    first_user = next(m for m in model.seen[0] if m.role == "user")
    assert first_user.images == [image]
    assert "describe the picture" in first_user.content


def test_invoke_without_images_keeps_messages_plain():
    from harness import configure

    model = _CapturingModel()
    configure(model=model, max_steps=3)
    invoke(task="no pictures")
    first_user = next(m for m in model.seen[0] if m.role == "user")
    assert first_user.images == []
