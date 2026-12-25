"""Batch YOLO untuk foto sendiri. Gunakan --foto untuk demo satu file."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
from statistics import mean
from audit import PLAN, scan


def summary(rows):
    scores = {"cake": [], "donut": []}
    for label, score, *_ in rows:
        scores.setdefault(label, []).append(score)
    return [(label, len(values), mean(values) if values else None)
            for label, values in scores.items()]


def run(model, files, out, conf, log):
    (out / "hasil").mkdir(parents=True, exist_ok=False)
    with (out / "rekap.csv").open("w", newline="", encoding="utf8") as a, (
        out / "boxes.csv").open("w", newline="", encoding="utf8") as b, (
        out / "sumber_foto.txt").open("w", encoding="utf8") as sources:
        recap, boxes = csv.writer(a), csv.writer(b)
        recap.writerow(["sumber", "file", "kelas", "jumlah", "mean_conf"])
        boxes.writerow(["file", "kelas", "confidence", "x1", "y1", "x2", "y2"])
        for i, path in enumerate(files, 1):
            result = model(str(path), conf=conf, verbose=False, save=False)[0]
            result.save(filename=str(out / "hasil" / path.name))
            rows = []
            for box in result.boxes:
                row = [result.names[int(box.cls.item())], float(box.conf.item()),
                       *box.xyxy[0].tolist()]
                rows.append(row)
                boxes.writerow([path.name, *row])
            sources.write(f"S{i} {path.name} sendiri\n")
            parts = []
            for name, count, avg in summary(rows):
                recap.writerow([f"S{i}", path.name, name, count, avg])
                parts.append(f"{name}={count}" + (f" ({avg:.4f})" if count else ""))
            log(f"S{i} {path.name} | " + " | ".join(parts))
    log(f"Hasil: {out.resolve()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nim", required=True)
    parser.add_argument("--model", choices=["yolo11n.pt", "yolo11s.pt"], default="yolo11n.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--foto", help="Kode foto utama tanpa ekstensi")
    args = parser.parse_args()
    if not args.nim.isdigit() or not 0 <= args.conf <= 1:
        parser.error("Cek NIM dan threshold 0 sampai 1")
    found, errors = scan(Path("data/main"))
    if errors:
        parser.error("Jalankan python audit.py dan perbaiki file bermasalah")
    keys = [k for k in PLAN if k in found]
    if args.foto:
        if args.foto.upper() not in found:
            parser.error("Kode foto tidak tersedia")
        keys = [args.foto.upper()]
    elif len(keys) < 20:
        parser.error("Batch utama perlu minimal 20 foto. Gunakan --foto untuk demo.")
    now = datetime.now()
    out = Path("outputs") / now.strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    with (out / "run.log").open("w", encoding="utf8") as f:
        def log(line):
            print(line, flush=True)
            print(line, file=f, flush=True)
        log(f"NIM : {args.nim}")
        log(f"Waktu: {now:%d-%m-%Y %H:%M:%S}")
        log(f"Model {args.model} | conf {args.conf} | total {len(keys)} foto")
        from ultralytics import YOLO
        model = YOLO(args.model)
        run(model, [found[k][0] for k in keys], out, args.conf, log)


if __name__ == "__main__":
    main()
