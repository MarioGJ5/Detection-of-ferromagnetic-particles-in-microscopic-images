"""Detekcija cestica: klasicna obrada slike (OpenCV), bez masinskog ucenja.

    python detect_particles_ws.py FOLDER_SLIKA FOLDER_IZLAZA [--params params.json] [--overlay FOLDER]
"""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

# Sve duzine i povrsine vaze za sliku sirine work_width piksela.
# Tuned defaults (mean_f1 = 0.6733 on gt/, V1-V6):
#   bg_power=0 (flattening hurt V4/V6), thr_shift=8, hole_area=500,
#   crack_thr=22, h_abs=2.2/h_rel=0.2, min_redness=0 (LAB gate off),
#   min_area=30, box_scale=0.99 (minAreaRect is ~3-4% too large).
DEFAULTS = {
    "work_width": 1440,
    "blur": 0.8,          # sigma glacanja
    "bg_sigma": 60.0,     # razmjera korekcije osvjetljenja
    "bg_power": 0.0,      # jacina korekcije (0 = bez nje)
    "thr_shift": 8.0,     # pomak Otsu praga (+ = stroze)
    "crack_size": 7,      # black-hat element za uske pukotine
    "crack_thr": 22.0,    # minimalna dubina pukotine
    "hole_area": 500,     # manje rupe unutar cestice se popunjavaju
    "h_abs": 2.2,         # spajanje vrhova distance transformacije
    "h_rel": 0.2,
    "min_area": 30,
    "min_redness": 0.0,   # 0 = boja pore, 1 = prosjecna boja bakra na toj slici
    "grow": 0,            # sirenje (+) ili skupljanje (-) svake cestice
    "box_scale": 0.99,    # mnozilac za major/minor osu nakon minAreaRect
}


def foreground(img, p):
    """Binarna maska metala: korigovana svjetlina, Otsu, pa uklanjanje pukotina."""
    # crveni kanal + svjetlina najbolje odvajaju bakar od tamne izolacije
    lab_l = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
    gray = cv2.addWeighted(img[:, :, 2], 0.6, lab_l, 0.4, 0).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), p["blur"])
    bg = cv2.GaussianBlur(gray, (0, 0), p["bg_sigma"])
    flat = gray * (bg.mean() / np.maximum(bg, 1.0)) ** p["bg_power"]
    flat = np.clip(flat, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (flat > otsu + p["thr_shift"]).astype(np.uint8)

    k = int(p["crack_size"]) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    blackhat = cv2.morphologyEx(flat, cv2.MORPH_BLACKHAT, kernel)
    cracks = (blackhat > p["crack_thr"]).astype(np.uint8)
    # ogrebotine od poliranja daju male izolovane komponente - odbacujemo ih
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cracks)
    extent = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = extent >= 2 * k
    keep[0] = False
    mask[keep[lab]] = 0

    n, lab, stats, _ = cv2.connectedComponentsWithStats(1 - mask, connectivity=4)
    small = stats[:, cv2.CC_STAT_AREA] < p["hole_area"]
    small[0] = False
    mask[small[lab]] = 1
    return mask


def split(mask, p):
    """Razdvajanje dodirnutih cestica: watershed nad distance transformacijom.

    Pikseli se obradjuju od najudaljenijih od ivice ka ivici. Dva sliva se
    spajaju ako je "sedlo" izmedju njih plitko u odnosu na nizi vrh.
    """
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dist = cv2.GaussianBlur(dist, (0, 0), 1.0) * mask
    h, w = mask.shape
    width = w + 2
    flat = np.pad(dist, 1).ravel()
    inside = np.flatnonzero(np.pad(mask, 1).ravel())
    order = inside[np.argsort(-flat[inside], kind="stable")].tolist()
    value = flat.tolist()
    label = [0] * len(value)
    parent, peak = [0], [0.0]
    offsets = (-width - 1, -width, -width + 1, -1, 1, width - 1, width, width + 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in order:
        near = {find(label[i + o]) for o in offsets if label[i + o]}
        if not near:
            label[i] = len(parent)
            parent.append(len(parent))
            peak.append(value[i])
            continue
        best = max(near, key=peak.__getitem__)
        label[i] = best
        for other in near:
            if other != best and peak[other] - value[i] < p["h_abs"] + p["h_rel"] * peak[other]:
                parent[other] = best
    roots = np.array([find(a) for a in range(len(parent))], dtype=np.int32)
    return roots[np.array(label, dtype=np.int32)].reshape(h + 2, width)[1:-1, 1:-1]


def drop_non_copper(labels, img, p):
    """Izbacuje oblasti koje su po boji izolacija (svijetle maslinaste pore)."""
    a = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 1]
    flat = labels.ravel()
    mean = np.bincount(flat, weights=a.ravel()) / np.maximum(np.bincount(flat), 1)
    inside = labels > 0
    if inside.all() or not inside.any():
        return labels
    # prag se racuna za svaku sliku, jer se balans bijele boje razlikuje
    lo, hi = a[~inside].mean(), a[inside].mean()
    return np.where(mean[labels] >= lo + p["min_redness"] * (hi - lo), labels, 0)


def measure(labels, scale, p):
    """Red CSV-a za svaku oblast, u koordinatama originalne slike."""
    ids, inverse = np.unique(labels, return_inverse=True)
    labels = inverse.reshape(labels.shape)
    rows = []
    grow = int(p["grow"])
    pad = abs(grow) + 1
    boxes = {}
    ys, xs = np.nonzero(labels)
    vals = labels[ys, xs]
    srt = np.argsort(vals, kind="stable")
    ys, xs, vals = ys[srt], xs[srt], vals[srt]
    starts = np.r_[0, np.flatnonzero(np.diff(vals)) + 1, len(vals)]
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a < p["min_area"]:
            continue
        y, x = ys[a:b], xs[a:b]
        x0, y0 = x.min() - pad, y.min() - pad
        m = np.zeros((y.max() - y0 + pad + 1, x.max() - x0 + pad + 1), np.uint8)
        m[y - y0, x - x0] = 255
        if grow:
            op = cv2.dilate if grow > 0 else cv2.erode
            m = op(m, np.ones((3, 3), np.uint8), iterations=abs(grow))
        # uvecanje na originalnu rezoluciju daje glatke i tacne konture
        big = cv2.resize(m, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        big = (big >= 128).astype(np.uint8)
        contours, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        c = max(contours, key=cv2.contourArea)
        filled = np.zeros_like(big)
        cv2.drawContours(filled, [c], -1, 1, -1)
        area = int(filled.sum())
        # uglovi piksela (a ne centri), da duzine ne budu krace za 1 px
        pts = c.reshape(-1, 1, 2).astype(np.float32)
        pts = np.concatenate([pts + d for d in np.float32([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])])
        (cx, cy), (bw, bh), ang = cv2.minAreaRect(pts)
        if bw < bh:
            bw, bh, ang = bh, bw, ang + 90
        rows.append([cx + x0 * scale, cy + y0 * scale, area,
                     bw * p["box_scale"], bh * p["box_scale"], ang % 180])
    return rows


def detect(img, params=None):
    p = {**DEFAULTS, **(params or {})}
    scale = img.shape[1] / p["work_width"]
    small = cv2.resize(img, (int(p["work_width"]), round(img.shape[0] / scale)),
                       interpolation=cv2.INTER_AREA)
    labels = split(foreground(small, p), p)
    return measure(drop_non_copper(labels, small, p), scale, p)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["centroid_x", "centroid_y", "area_px", "major_axis_px",
                      "minor_axis_px", "orientation_deg"])
        for r in rows:
            out.writerow([f"{r[0]:.2f}", f"{r[1]:.2f}", r[2], f"{r[3]:.2f}",
                          f"{r[4]:.2f}", f"{round(r[5] % 180, 2) % 180:.2f}"])


def overlay(img, rows):
    out = img.copy()
    for cx, cy, _, w, h, a in rows:
        box = cv2.boxPoints(((cx, cy), (w, h), a))
        cv2.polylines(out, [np.int32(np.round(box))], True, (0, 255, 0), 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("images", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--params", type=Path)
    ap.add_argument("--overlay", type=Path, help="snimi slike sa iscrtanim bbox-ovima")
    a = ap.parse_args()
    params_path = a.params or Path(__file__).with_name("params.json")
    params = json.loads(params_path.read_text()) if params_path.exists() else {}
    files = sorted(f for f in a.images.iterdir()
                   if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
    if not files:
        raise SystemExit(f"Nema slika u {a.images}")
    a.output.mkdir(parents=True, exist_ok=True)
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            raise SystemExit(f"Ne mogu da procitam {f}")
        rows = detect(img, params)
        # gt/ is named V1..V6 while images are "V1 (2).jpg" etc.; strip the
        # " (...)" suffix so output CSVs match the ground-truth stems.
        stem = f.stem.split(" (")[0]
        write_csv(a.output / f"{stem}.csv", rows)
        if a.overlay:
            a.overlay.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(a.overlay / f"{stem}_overlay.jpg"), overlay(img, rows))
        print(f"{f.name}: {len(rows)} cestica")


if __name__ == "__main__":
    main()
