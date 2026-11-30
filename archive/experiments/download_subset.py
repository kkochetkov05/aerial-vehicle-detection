"""Скачать только выбранные файлы ZIP по HTTP Range, без полного архива."""
import io
import json
import random
import struct
import sys
import zipfile
import zlib
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


class RemoteZipFile(io.RawIOBase):
    def __init__(self, url):
        response = requests.head(url, allow_redirects=True, timeout=30)
        response.raise_for_status()
        self.url = response.url
        self.size = int(response.headers['Content-Length'])
        self.position = 0

    def fetch(self, start, end):
        for attempt in range(3):
            try:
                response = requests.get(self.url, headers={'Range': f'bytes={start}-{end}'}, timeout=60)
                response.raise_for_status()
                if response.status_code != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {start}-'):
                    raise ValueError('Сервер не поддержал запрошенный диапазон')
                return response.content
            except (requests.RequestException, ValueError):
                if attempt == 2:
                    raise

    def seek(self, offset, whence=0):
        self.position = offset + (self.position if whence == 1 else self.size if whence == 2 else 0)
        return self.position

    def tell(self):
        return self.position

    def read(self, count=-1):
        if count < 0:
            count = self.size - self.position
        if count == 0:
            return b''
        data = self.fetch(self.position, min(self.size - 1, self.position + count - 1))
        self.position += len(data)
        return data


def download(split, count, seed, destination):
    url = f'https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-{split}.zip'
    remote = RemoteZipFile(url)
    with zipfile.ZipFile(remote) as archive:
        entries = {entry.filename: entry for entry in archive.infolist()}
    images = sorted(name for name in entries if '/images/' in name and name.endswith('.jpg'))
    selected = sorted(random.Random(seed).sample(images, count))
    files = selected + [name.replace('/images/', '/annotations/').removesuffix('.jpg') + '.txt' for name in selected]
    destination = Path(destination)
    for kind in ('images', 'annotations'):
        (destination / kind).mkdir(parents=True, exist_ok=True)

    def extract(name):
        entry = entries[name]
        data = remote.fetch(entry.header_offset, min(remote.size - 1, entry.header_offset + entry.compress_size + 4096))
        if data[:4] != b'PK\x03\x04':
            raise ValueError(f'Неверный заголовок {name}')
        name_len, extra_len = struct.unpack_from('<HH', data, 26)
        start = 30 + name_len + extra_len
        compressed = data[start:start + entry.compress_size]
        if entry.compress_type == zipfile.ZIP_DEFLATED:
            content = zlib.decompress(compressed, -15)
        elif entry.compress_type == zipfile.ZIP_STORED:
            content = compressed
        else:
            raise ValueError(f'Неподдерживаемое сжатие {entry.compress_type}')
        if len(content) != entry.file_size or zlib.crc32(content) != entry.CRC:
            raise ValueError(f'Ошибка контрольной суммы {name}')
        target = destination / ('images' if name.endswith('.jpg') else 'annotations') / Path(name).name
        target.write_bytes(content)
        return str(target.relative_to(destination)), hashlib.sha256(content).hexdigest()

    hashes = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (name, checksum) in enumerate(pool.map(extract, files), 1):
            hashes[name] = checksum
            if i % 50 == 0:
                print(split, i, '/', len(files), flush=True)
    manifest = dict(url=url, seed=seed, count=count, images=[Path(n).name for n in selected], sha256=hashes)
    (destination / 'source.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    download(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
