"""Cek salinan foto sendiri sebelum eksperimen. Tidak mengubah file."""
import csv
import hashlib
from pathlib import Path
from PIL import Image

CAKES = dict(K01="Bingka mini", K02="Wadai cincin", K03="Amparan tatak",
             K04="Dessert box", K05="Donat King", K06="Donat warung")
PAIRS = [f"{k}_{a}" for k in CAKES for a in (90, 45, 30)]
PLAN = [f"{k}_{p}_{a}" for k in CAKES for p in ("P", "K") for a in (90, 45, 30)]


def scan(folder):
    found, errors, hashes = {}, [], {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        key = path.stem.upper()
        if key not in PLAN or path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            errors.append(f"{path.name} - cek nama, format atau folder")
            continue
        if key in found:
            errors.append(f"{path.name} - kode foto ganda")
            continue
        try:
            with Image.open(path) as im:
                im.load()
                size = im.size
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except (OSError, ValueError, Image.DecompressionBombError):
            errors.append(f"{path.name} - gagal dibaca")
            continue
        if digest in hashes:
            errors.append(f"{path.name} - file identik dengan {hashes[digest]}")
            continue
        hashes[digest] = path.name
        found[key] = (path, *size)
    return found, errors


def pairs(found):
    return sum(all(key.replace("_", f"_{p}_") in found for p in ("P", "K"))
               for key in PAIRS)


def save_report(found, out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "audit.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["kode", "jenis", "penyajian", "sudut", "file", "lebar", "tinggi", "status"])
        for key in PLAN:
            cake, plate, angle = key.split("_")
            path, w, h = found.get(key, (None, "", ""))
            writer.writerow([key, CAKES[cake], "piring" if plate == "P" else "kemasan",
                             angle, path.name if path else "", w, h, "ada" if path else "belum"])


if __name__ == "__main__":
    found, problems = scan(Path("data/main"))
    save_report(found, Path("outputs"))
    print(f"{len(found)}/36 foto terbaca dan unik secara file | {pairs(found)}/18 pasangan")
    for k, name in CAKES.items():
        print(name, "kurang", ", ".join(x for x in PLAN if x.startswith(k) and x not in found) or "-")
    for message in problems:
        print("PERIKSA", message)
    print("Minimum 20 foto:", "cukup secara jumlah" if len(found) >= 20 else "belum cukup")
    print("Cek manual sumber, isi, fokus dan minimal 3 bukti NIM. Detail di outputs/audit.csv")
    if problems:
        raise SystemExit(1)
