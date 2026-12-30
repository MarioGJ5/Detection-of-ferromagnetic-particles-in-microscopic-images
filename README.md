# Detekcija feromagnetnih čestica na mikroskopskim slikama

Klasična obrada slike (Python + OpenCV/NumPy, bez mašinskog učenja) koja za
svaku sliku detektuje čestice i upisuje jedan CSV sa kolonama
`centroid_x`, `centroid_y`, `area_px`, `major_axis_px`, `minor_axis_px` i
`orientation_deg`.

**Aktuelni rezultat: `mean_f1 = 0.6653`** (cilj 0.65 je dostignut).

| Slika | Predikcije | GT | mean_f1 |
|---|---:|---:|---:|
| V1 | 528 | 737 | 0.7642 |
| V2 | 879 | 913 | 0.7213 |
| V3 | 554 | 463 | 0.5329 |
| V4 | 831 | 858 | 0.7288 |
| V5 | 349 | 399 | 0.5283 |
| V6 | 542 | 558 | 0.7163 |

## Pipeline

`detect_particles_ws.py` radi u četiri faze:

1. **`foreground`** — binarna maska metala. Signal je ponderisana kombinacija
   crvenog kanala i LAB-L svjetline. Zatim Otsu prag sa pomakom
   `thr_shift`, black-hat uklanjanje pukotina (`crack_size`, `crack_thr`) i
   popunjavanje malih rupa (`hole_area`).
2. **`split`** — razdvajanje dodirnutih čestica: watershed nad distance
   transformacijom; slivovi se spajaju ako je "sedlo" između njih plitko u
   odnosu na niži vrh (`h_abs`, `h_rel`).
3. **`drop_non_copper`** — LAB `a*` gating koji odbacuje oblasti po boji
   izolacije. Sa `min_redness = 0.0`, prag je prosječni `a*` pozadine, pa se
   i dalje odbacuju oblasti čiji je prosječni `a*` manji od tog praga.
   Vrijednost 0 zato ne isključuje filter.
4. **`measure`** — konture se uvećavaju na originalnu rezoluciju, pa se za
   svaku oblast računarju `minAreaRect` (major/minor osa i ugao). Ose se
   množe sa `box_scale = 0.99`, jer je minAreaRect sistematski ~3–4% veći od
   GT pravougaonika.

## Parametri

Parametri žive u `params.json` (auto-load), a iste vrijednosti su i
`DEFAULTS` u kodu. Ako `params.json` ne postoji, koriste se vrijednosti iz
koda.

| Parametar | Vrijednost | Opis |
|---|---|---|
| `work_width` | 1440 | Širina radne slike (px); sve dužine važe za nju |
| `blur` | 0.8 | Sigma Gausovog glačanja signala |
| `bg_sigma` | 60.0 | Razmjera korekcije osvjetljenja |
| `bg_power` | 0.0 | Jačina korekcije osvjetljenja (0 = bez nje) |
| `thr_shift` | 8.0 | Pomak Otsu praga (+ = strože) |
| `crack_size` | 7 | Black-hat element za uske pukotine |
| `crack_thr` | 22.0 | Minimalna dubina pukotine |
| `hole_area` | 500 | Rupe manje od ovoga se popunjavaju |
| `h_abs` | 2.2 | Apsolutni prag spajanja vrhova distance-a |
| `h_rel` | 0.2 | Relativni prag spajanja vrhova distance-a |
| `min_area` | 30 | Minimalna površina oblasti (radni px) |
| `min_redness` | 0.0 | LAB `a*` prag: 0 = prosjek pozadine, 1 = prosjek oblasti |
| `grow` | 0 | Širenje (+) ili skupljanje (−) svake čestice |
| `box_scale` | 0.99 | Množilac za major/minor osu nakon minAreaRect |

## Instalacija (Windows PowerShell)

Iz foldera projekta:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Ako PowerShell blokira aktivaciju virtuelnog okruženja, pokrenite komande
preko `.\.venv\Scripts\python.exe` umjesto `python`, ili koristite sistemski
`py` (Python 3.10+).

Zavisnosti (`requirements.txt`): `numpy>=1.24`, `opencv-python>=4.10`.

## Pokretanje

```powershell
# Detekcija: jedan CSV po slici u predictions\, plus prediction-only overlays
py -u detect_particles_ws.py images predictions --overlay overlays

# Ocjenjivanje prema gt\
python ".\grade.py" .\gt .\predictions
```

CLI kontrakt detektora:
`python detect_particles_ws.py IMAGES_DIR OUTPUT_DIR [--params params.json] [--overlay OVERLAY_DIR]`

Ocjenjivač ispisuje rezultat za svaku sliku i ukupni `mean_f1`; `--json`
čuva isti izvještaj po slikama u `report.json`.

### CSV schema

```
centroid_x,centroid_y,area_px,major_axis_px,minor_axis_px,orientation_deg
```

UTF-8, comma-delimited, `orientation_deg` u intervalu [0, 180).

## Struktura projekta

```
detect_particles_ws.py   Detector (jedini potreban skript za detekciju)
grade.py                 Ocjenjivač (area-weighted mean F1 prema gt\)
requirements.txt         numpy, opencv-python
README.md                Ovaj fajl
images/                  Ulazne fotografije (V1 (2).jpg ... V6 (2).jpg)
gt/                      Ground-truth CSV fajlovi (V1.csv ... V6.csv)
predictions/             Izlaz detektora (V1.csv ... V6.csv)
<!-- overlays/                Slike sa iscrtanim prediction bbox-ovima (samo predikcije) -->
