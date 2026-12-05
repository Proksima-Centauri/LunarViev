# Lunar Viewer

Wizualizator Księżyca w PyVista/VTK z trybem lotu statkiem kosmicznym.

## Uruchomienie

Wymagany jest Python oraz lokalne dane terenu: kafelki SLDEM2015, pliki GeoTIFF
LOLA dla bieguna północnego i południowego oraz katalog gwiazd HYG. Dane te nie
są przechowywane w tym repozytorium. Po zainstalowaniu zależności uruchom:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python main.py \
  --mode spaceship \
  --data /path/to/SLDEM2015 \
  --lola-north /path/to/LDEM_60N_60MPP_ADJ.TIF \
  --lola-south /path/to/LDEM_60S_60MPP_ADJ.TIF \
  --stars /path/to/hyg_v41.csv
```

W repozytorium znajduje się wyłącznie model Space Shuttle (D) wymagany przez
tryb SpaceShip. Jego źródło i warunki użycia opisano w
[`assets/spaceships/nasa-models/LICENSES.md`](assets/spaceships/nasa-models/LICENSES.md).

## Licencje

Licencja MIT w pliku [`LICENSE`](LICENSE) dotyczy oryginalnego kodu projektu.
Nie obejmuje zewnętrznego modelu ani pakietów Pythona; zobacz
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Zewnętrzne dane terenu i
katalog gwiazd nie są dołączone; użytkownik odpowiada za ich źródło i warunki
użycia.
