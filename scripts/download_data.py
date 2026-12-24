"""Tải và giải nén dữ liệu thô từ UCI. Chạy: python scripts/download_data.py

File thô không bao giờ bị sửa: nếu file .zip đã có và đúng mã SHA-256 thì bỏ qua bước tải.
"""
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SOURCES = {
    "oulad/oulad.zip": (
        "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip",
        "f2ed1902616c1fe8d2824d872c0b7d2d72be435bf0124d077044fe4be2c6d3e4",
    ),
    "sms/sms.zip": (
        "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
        "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3",
    ),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    for rel, (url, digest) in SOURCES.items():
        path = RAW / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            print("Đang tải", url)
            urllib.request.urlretrieve(url, path)
        if sha256(path) != digest:
            sys.exit(f"Sai mã SHA-256: {path}. Hãy xóa file và tải lại.")
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                target = path.parent / info.filename
                if not target.exists() or target.stat().st_size != info.file_size:
                    z.extract(info, path.parent)
        print("OK", rel, "->", sorted(p.name for p in path.parent.iterdir()))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
