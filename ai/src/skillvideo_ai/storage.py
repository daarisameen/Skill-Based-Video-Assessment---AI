"""Storage for recordings and job outputs, shared with the API.

By default the API and this service share a local folder, ``MEDIA_ROOT``: a "container" is a subfolder and a blob
path is a relative path inside it (``<MEDIA_ROOT>/clinical-skills/<path>``). With ``STORAGE_BACKEND=azure`` they share
an Azure storage account instead. Jobs only touch the container in ``CLINICAL_SKILLS_CONTAINER``; the router rejects
requests for any other container, and the local store refuses any path that would leave its container folder, so a
caller cannot use a job to read or delete other files.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from skillvideo_ai.settings import Settings

_UPLOAD_CONCURRENCY = 4
_CONTAINER_NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789-_")


class BlobStore(Protocol):
    async def download(self, container: str, path: str, target: Path) -> None:
        """Stream a blob to a local file."""
        ...

    async def read_text(self, container: str, path: str) -> str:
        """A small text blob."""
        ...

    async def upload_file(self, container: str, path: str, source: Path, content_type: str) -> None:
        """Upload a local file, replacing any blob at ``path``."""
        ...

    async def upload_json(self, container: str, path: str, data: dict[str, Any]) -> None:
        """Upload ``data`` as UTF-8 JSON."""
        ...

    async def delete(self, container: str, path: str) -> None:
        """Delete a blob if it exists."""
        ...


class UnsafePathError(ValueError):
    """A container or blob path that would leave the storage folder."""


class LocalFolderStore:
    """Containers as subfolders of one root folder that the API also uses.

    Paths use forward slashes like blob names. Absolute paths, ``..`` parts, backslashes and anything that resolves
    (symlinks included) outside ``<root>/<container>`` are refused. Writes go to a temporary file first and are then
    renamed into place, so the API never reads a half-written file.
    """

    def __init__(self, root: Path) -> None:
        self._root = Path(root).expanduser().resolve()

    @property
    def root(self) -> Path:
        """The folder that holds the containers."""
        return self._root

    def resolve(self, container: str, path: str) -> Path:
        """The file for ``container``/``path``; :class:`UnsafePathError` when it is not inside the container folder."""
        if not container or set(container) - _CONTAINER_NAME_CHARS or container.startswith(("-", "_")):
            msg = f"'{container}' is not a valid container name."
            raise UnsafePathError(msg)
        if not path or "\\" in path or "\x00" in path or "//" in path:
            msg = f"'{path}' is not a valid path."
            raise UnsafePathError(msg)
        relative = PurePosixPath(path)
        if relative.is_absolute() or any(part in ("..", "") for part in relative.parts) or path.endswith("/"):
            msg = f"'{path}' is not a valid path inside the container."
            raise UnsafePathError(msg)
        folder = (self._root / container).resolve()
        target = (folder / Path(*relative.parts)).resolve()
        if folder != self._root / container or not target.is_relative_to(folder) or target == folder:
            msg = f"'{path}' is outside the '{container}' container."
            raise UnsafePathError(msg)
        return target

    async def download(self, container: str, path: str, target: Path) -> None:
        """Copy the stored file to ``target``."""
        source = self.resolve(container, path)
        if not source.is_file():
            msg = f"{container}/{path} does not exist."
            raise FileNotFoundError(msg)
        await asyncio.to_thread(shutil.copyfile, source, target)

    async def read_text(self, container: str, path: str) -> str:
        """Read a small text file such as a QCPR export."""
        source = self.resolve(container, path)
        data = await asyncio.to_thread(source.read_bytes)
        return data.decode("utf-8-sig", errors="replace")

    async def upload_file(self, container: str, path: str, source: Path, content_type: str) -> None:  # noqa: ARG002 - the file extension says what it is
        """Copy ``source`` into the container, replacing any file at ``path``."""
        target = self.resolve(container, path)
        await asyncio.to_thread(self._write, target, lambda handle: _copy_into(source, handle))

    async def upload_json(self, container: str, path: str, data: dict[str, Any]) -> None:
        """Write a JSON document."""
        target = self.resolve(container, path)
        body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        await asyncio.to_thread(self._write, target, lambda handle: handle.write(body))

    async def delete(self, container: str, path: str) -> None:
        """Delete the file; a missing file is not an error."""
        target = self.resolve(container, path)
        await asyncio.to_thread(target.unlink, missing_ok=True)

    @staticmethod
    def _write(target: Path, fill: Any) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=".upload-", suffix=".part", dir=target.parent)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                fill(handle)
            Path(temporary).replace(target)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise


def _copy_into(source: Path, handle: Any) -> None:
    with source.open("rb") as reader:
        shutil.copyfileobj(reader, handle, length=1024 * 1024)


class AzureBlobStore:
    """Azure Blob Storage with a connection string (``STORAGE_BACKEND=azure``; needs the ``azure`` extra)."""

    def __init__(self, connection_string: str) -> None:
        if not connection_string:
            msg = "AZURE_STORAGE_CONNECTION_STRING is not set."
            raise ValueError(msg)
        from azure.storage.blob import BlobServiceClient

        self._client = BlobServiceClient.from_connection_string(connection_string)

    def _blob(self, container: str, path: str) -> Any:
        return self._client.get_blob_client(container=container, blob=path)

    async def download(self, container: str, path: str, target: Path) -> None:
        """Stream in chunks so a long recording never sits in memory."""

        def _download() -> None:
            downloader = self._blob(container, path).download_blob(max_concurrency=_UPLOAD_CONCURRENCY)
            with target.open("wb") as handle:
                for chunk in downloader.chunks():
                    handle.write(chunk)

        await asyncio.to_thread(_download)

    async def read_text(self, container: str, path: str) -> str:
        """Read a small blob such as a QCPR export."""
        data = await asyncio.to_thread(lambda: self._blob(container, path).download_blob().readall())
        return data.decode("utf-8-sig", errors="replace")

    async def upload_file(self, container: str, path: str, source: Path, content_type: str) -> None:
        """Upload with the content type set so browsers can stream it."""
        from azure.storage.blob import ContentSettings

        def _upload() -> None:
            with source.open("rb") as handle:
                self._blob(container, path).upload_blob(
                    handle,
                    overwrite=True,
                    max_concurrency=_UPLOAD_CONCURRENCY,
                    content_settings=ContentSettings(content_type=content_type),
                )

        await asyncio.to_thread(_upload)

    async def upload_json(self, container: str, path: str, data: dict[str, Any]) -> None:
        """Upload a JSON document."""
        from azure.storage.blob import ContentSettings

        body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        await asyncio.to_thread(
            lambda: self._blob(container, path).upload_blob(
                body,
                overwrite=True,
                content_settings=ContentSettings(content_type="application/json; charset=utf-8"),
            ),
        )

    async def delete(self, container: str, path: str) -> None:
        """Delete the blob and its snapshots; a missing blob is not an error."""
        from azure.core.exceptions import ResourceNotFoundError

        def _delete() -> None:
            try:
                self._blob(container, path).delete_blob(delete_snapshots="include")
            except ResourceNotFoundError:
                return

        await asyncio.to_thread(_delete)


def build_store(settings: Settings) -> BlobStore:
    """The store chosen by ``STORAGE_BACKEND``."""
    if settings.STORAGE_BACKEND == "azure":
        return AzureBlobStore(settings.AZURE_STORAGE_CONNECTION_STRING)
    return LocalFolderStore(settings.media_root)
