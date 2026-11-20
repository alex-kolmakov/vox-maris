"""The library's object storage: any S3-compatible bucket (SeaweedFS in docker-compose.yml, a
cloud provider's bucket elsewhere). It holds every recording that was uploaded or downloaded, and
everything made from one: listening pages, clips, covers, teasers, and what each run recorded.

Jobs work on local copies (the pipeline needs files) and publish what they make here; the web app
reads small files from here, and sends browsers to signed links for media.

  recordings/<id>/<file>         the recording as it arrived
  library/<id>/cover.jpg         its picture in the library
  library/<id>/page/...          its listening page; page/clips/<n>.jpg|m4a, rendered as needed
  library/relief.jpg             the map
  runs/<id>/...                  the run's summary, manifest, event log, script and narration
"""

from __future__ import annotations

import io
import mimetypes
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from botocore.exceptions import ClientError

if TYPE_CHECKING:
    from mypy_boto3_s3.client import S3Client
    from mypy_boto3_s3.type_defs import ObjectIdentifierTypeDef

PART = 16 * 1024 * 1024  # an upload goes in parts this large
LINK_FOR_S = 3600  # how long a signed link works
_TRANSFER = TransferConfig(multipart_threshold=PART, multipart_chunksize=PART)


@dataclass(frozen=True)
class Bucket:
    endpoint: str  # where this app reaches the bucket
    public: str  # where browsers reach it, for signed links (the same, unless a proxy is between)
    name: str
    key: str
    secret: str
    region: str = "us-east-1"


class Storage:
    def __init__(self, bucket: Bucket) -> None:
        self.bucket = bucket.name
        self.client = self._client(bucket, bucket.endpoint)
        self.signer = self._client(bucket, bucket.public or bucket.endpoint)

    @staticmethod
    def _client(bucket: Bucket, endpoint: str) -> S3Client:
        return boto3.client(
            "s3", endpoint_url=endpoint, aws_access_key_id=bucket.key,
            aws_secret_access_key=bucket.secret, region_name=bucket.region,
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        )  # fmt: skip

    def ensure(self) -> None:
        """Make the bucket if it is not there."""
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError:
            self.client.create_bucket(Bucket=self.bucket)

    def exists(self, key: str) -> bool:
        return self.modified(key) is not None

    def modified(self, key: str) -> datetime | None:
        """When the object was last written; None if there is none."""
        try:
            found: datetime = self.client.head_object(Bucket=self.bucket, Key=key)["LastModified"]
        except ClientError as err:
            if err.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return None
            raise
        return found.astimezone(UTC)

    def read(self, key: str) -> bytes | None:
        try:
            body: bytes = self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except ClientError as err:
            if err.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return None
            raise
        return body

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def write(self, key: str, data: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=_type(key))

    def put_file(self, path: Path, key: str) -> None:
        self.client.upload_file(str(path), self.bucket, key, ExtraArgs=_kind(key), Config=_TRANSFER)

    def put_stream(
        self, blocks: Iterable[bytes], key: str, on_progress: Callable[[int], None]
    ) -> None:
        """Upload what `blocks` yields, in parts; `on_progress` hears the bytes sent so far."""
        sent = 0

        def heard(count: int) -> None:
            nonlocal sent
            sent += count
            on_progress(sent)

        reader = io.BufferedReader(_Blocks(iter(blocks)), PART)
        self.client.upload_fileobj(
            reader, self.bucket, key, ExtraArgs=_kind(key), Config=_TRANSFER, Callback=heard
        )

    def get_file(self, key: str, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        self.client.download_file(self.bucket, key, str(partial), Config=_TRANSFER)
        partial.replace(path)

    def publish(self, folder: Path, prefix: str, only: Iterable[Path] | None = None) -> int:
        """Put every file under `folder` (or only those in `only`) at `prefix` + its path
        relative to the folder. Returns how many were put."""
        files = [p for p in (only if only is not None else folder.rglob("*")) if p.is_file()]
        for path in files:
            self.put_file(path, prefix + path.relative_to(folder).as_posix())
        return len(files)

    def remove(self, prefix: str) -> None:
        """Every object whose key starts with `prefix`."""
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix
        )
        for page in pages:
            keys: list[ObjectIdentifierTypeDef] = [
                {"Key": o["Key"]} for o in page.get("Contents", []) if "Key" in o
            ]
            if keys:
                self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": keys})

    def link(self, key: str, save_as: str = "") -> str:
        """A signed link a browser can open for an hour; with `save_as`, it downloads the file
        under that name instead of showing it."""
        params: dict[str, Any] = {"Bucket": self.bucket, "Key": key}
        if save_as:
            params["ResponseContentDisposition"] = f'attachment; filename="{save_as}"'
        url: str = self.signer.generate_presigned_url(
            "get_object", Params=params, ExpiresIn=LINK_FOR_S
        )
        return url


def _type(key: str) -> str:
    return mimetypes.guess_type(key)[0] or "application/octet-stream"


def _kind(key: str) -> dict[str, str]:
    return {"ContentType": _type(key)}


class _Blocks(io.RawIOBase):
    """A stream of blocks read as a file, for uploading without one."""

    def __init__(self, blocks: Iterator[bytes]) -> None:
        self.blocks, self.held = blocks, b""

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        while not self.held:
            try:
                self.held = next(self.blocks)
            except StopIteration:
                return 0
        size = min(len(buffer), len(self.held))
        buffer[:size], self.held = self.held[:size], self.held[size:]
        return size
