"""Rasterize the three wave marks for Tauri using only the standard library."""
from math import cos, pi
from pathlib import Path
from struct import pack
from zlib import compress, crc32


def chunk(kind, body):
    return pack('>I', len(body)) + kind + body + pack('>I', crc32(kind + body))


def raster(n):
    rows = bytearray()
    for j in range(n):
        rows.append(0)
        y = (j + .5) * 32 / n
        for i in range(n):
            x = (i + .5) * 32 / n
            dx, dy = max(abs(x - 16) - 7, 0), max(abs(y - 16) - 7, 0)
            wave = 3.3 * cos((x - 10.5) * pi / 10)
            if dx * dx + dy * dy > 81:
                rows.extend((0, 0, 0, 0))
            elif 5 < x < 27 and any(abs(y + wave - k) <= 1.2 for k in (11, 16, 21)):
                rows.extend((248, 249, 245, 255))
            else:
                rows.extend((32, 49, 44, 255))
    header = pack('>IIBBBBB', n, n, 8, 6, 0, 0, 0)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', compress(rows, 9)) + chunk(b'IEND', b'')


if __name__ == '__main__':
    folder = Path(__file__).resolve().parents[1] / 'src-tauri/icons'
    folder.mkdir(parents=True, exist_ok=True)
    sizes = (32, 64, 128, 256)
    index, payload = bytearray(pack('<HHH', 0, 1, len(sizes))), bytearray()
    for size in sizes:
        png = raster(size)
        offset = 6 + 16 * len(sizes) + len(payload)
        index.extend(pack('<BBBBHHII', size % 256, size % 256, 0, 0, 1, 32, len(png), offset))
        payload.extend(png)
    (folder / 'tm1.ico').write_bytes(index + payload)
    (folder / 'tm1.png').write_bytes(raster(32))
