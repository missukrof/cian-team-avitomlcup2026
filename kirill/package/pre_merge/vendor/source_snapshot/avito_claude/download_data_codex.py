"""Fetch selected entries from the public ZIP using parallel HTTP ranges and CRC checks."""

import argparse
import concurrent.futures as cf
import io
import json
import os
from pathlib import Path
import struct
import time
import urllib.request
import zipfile
import zlib

URL = "https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip"


def fetch(start, length):
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                URL, headers={"Range": f"bytes={start}-{start + length - 1}"}
            )
            with urllib.request.urlopen(req, timeout=90) as r:
                if r.status != 206:
                    raise RuntimeError(f"Expected range response, got {r.status}")
                data = r.read()
            if len(data) != length:
                raise IOError(f"Short range {len(data)} != {length}")
            return data
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2**attempt)


class RemoteZip(io.RawIOBase):
    def __init__(self):
        self.pos = 0
        self.size = int(
            urllib.request.urlopen(urllib.request.Request(URL, method="HEAD")).headers[
                "Content-Length"
            ]
        )

    def seek(self, offset, whence=0):
        self.pos = (
            offset
            if whence == 0
            else self.pos + offset
            if whence == 1
            else self.size + offset
        )
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        data = fetch(self.pos, n)
        self.pos += len(data)
        return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("work/data"))
    p.add_argument("--train-shards", type=int, default=8)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    with zipfile.ZipFile(RemoteZip()) as z:
        infos = z.infolist()
    train_files = sorted(
        x.filename for x in infos if "/train/impressions/part-" in x.filename
    )
    selected_train = (
        set(train_files[: a.train_shards]) if a.train_shards else set(train_files)
    )
    infos = [
        x
        for x in infos
        if "/train/impressions/part-" not in x.filename or x.filename in selected_train
    ]
    a.root.mkdir(parents=True, exist_ok=True)
    manifest = []
    tasks = []
    # Metadata and small validation/test shards first; training embeddings in parallel chunks.
    infos.sort(
        key=lambda x: (x.file_size > 32 * 1024**2, "/train/" in x.filename, x.filename)
    )
    for info in infos:
        dest = a.root / info.filename
        marker = dest.with_name(dest.name + ".verified")
        if dest.exists() and dest.stat().st_size == info.file_size and marker.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        h = fetch(info.header_offset, 30)
        name_len, extra_len = struct.unpack_from("<HH", h, 26)
        start = info.header_offset + 30 + name_len + extra_len
        packed = dest.with_name(dest.name + ".packed")
        fd = os.open(packed, os.O_RDWR | os.O_CREAT, 0o600)
        os.ftruncate(fd, info.compress_size)
        manifest.append((info, dest, marker, packed, fd))
        for off in range(0, info.compress_size, 16 * 1024**2):
            size = min(16 * 1024**2, info.compress_size - off)
            tasks.append((fd, off, start + off, size))
    total = sum(x[3] for x in tasks)
    print(
        f"Download {len(manifest)} files, {total / 1e9:.2f} GB with {a.workers} workers",
        flush=True,
    )
    began = time.time()
    done = 0

    def run(task):
        fd, off, start, size = task
        b = fetch(start, size)
        view = memoryview(b)
        while view:
            n = os.pwrite(fd, view, off)
            view = view[n:]
            off += n
        return size

    with cf.ThreadPoolExecutor(a.workers) as ex:
        futures = [ex.submit(run, task) for task in tasks]
        for i, future in enumerate(cf.as_completed(futures)):
            done += future.result()
            if i % 20 == 0 or i == len(tasks) - 1:
                print(
                    f"{done / 1e9:.2f}/{total / 1e9:.2f} GB, {done / max(1, time.time() - began) / 1e6:.1f} MB/s",
                    flush=True,
                )
    for info, dest, marker, packed, fd in manifest:
        os.close(fd)
        crc = 0
        size = 0
        tmp = dest.with_name(dest.name + ".partial")
        decomp = (
            zlib.decompressobj(-15)
            if info.compress_type == zipfile.ZIP_DEFLATED
            else None
        )
        with packed.open("rb") as src, tmp.open("wb") as out:
            while chunk := src.read(4 * 1024**2):
                b = decomp.decompress(chunk) if decomp else chunk
                out.write(b)
                size += len(b)
                crc = zlib.crc32(b, crc)
            if decomp:
                b = decomp.flush()
                out.write(b)
                size += len(b)
                crc = zlib.crc32(b, crc)
        if crc != info.CRC or size != info.file_size:
            raise IOError(f"ZIP verification failed: {info.filename}")
        tmp.replace(dest)
        marker.write_text(json.dumps({"crc32": crc, "bytes": size, "url": URL}))
        packed.unlink()
        print(f"Verified {info.filename}", flush=True)
    print(f"Complete in {time.time() - began:.1f}s", flush=True)


if __name__ == "__main__":
    main()
