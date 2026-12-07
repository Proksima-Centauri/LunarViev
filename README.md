# Lunar Viewer

Wizualizator Księżyca w PyVista/VTK z lotem statkiem kosmicznym i warsztatem
do budowania własnych statków.

## Uruchomienie

Wymagany jest Python oraz lokalne dane terenu: kafelki SLDEM2015, pliki GeoTIFF
LOLA dla bieguna północnego i południowego oraz katalog gwiazd HYG. Dane te nie
są przechowywane w tym repozytorium. Po zainstalowaniu zależności uruchom:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python main.py \
  --data /path/to/SLDEM2015 \
  --lola-north /path/to/LDEM_60N_60MPP_ADJ.TIF \
  --lola-south /path/to/LDEM_60S_60MPP_ADJ.TIF \
  --stars /path/to/hyg_v41.csv
```

W menu startowym wybierz **Workshop**, aby otworzyć edytor 3D. Przeciągaj
podzespoły z przybornika do sceny i przesuwaj je myszą. Zaznaczony silnik
manewrowy zmienia kierunek klawiszem `T`; `Delete` usuwa część. Projekt statku
zapisuje się automatycznie w `~/.config/moon_viewer/ship.json` (albo
`$XDG_CONFIG_HOME/moon_viewer/ship.json`) i jest używany w trybie SpaceShip.
Wszystkie elementy statku są generowane proceduralnie; repozytorium nie zawiera
modeli NASA.
Domyślny statek zajmuje około 10% wysokości kadru przy chase camera 1280×800.
Widok globusa korzysta z dołączonej zoptymalizowanej tekstury kolorów Księżyca;
jej źródło i warunki użycia opisano w [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Licencje

Licencja MIT w pliku [`LICENSE`](LICENSE) dotyczy kodu projektu.
Zależności Pythona i niebundlowane dane zewnętrzne są opisane w
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
