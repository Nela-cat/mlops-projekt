# MLOps Projekt
Numer albumu: 99788
## Porównanie narzędzi do zarządzania środowiskiem i danymi

| Narzędzie | Zmierzony czas instalacji | Plik definicji zależności | Odtworzenie środowiska jedną komendą | Kiedy stosować (Rekomendacja) |
| :--- | :--- | :--- | :--- | :--- |
| **venv** | ~18.5 s | `requirements.txt` | `pip install -r requirements.txt` | Standardowe, proste projekty w czystym Pythonie bez skomplikowanych zależności systemowych; środowiska, w których nie można instalować zewnętrznych narzędzi. |
| **uv** | **3.09 s** | `requirements.txt` / `pyproject.toml` | `uv pip install -r requirements.txt` (lub `uv sync`) | Nowoczesne projekty Python i pipeline'y CI/CD (np. Docker, GitHub Actions), gdzie kluczowa jest maksymalna prędkość budowania środowiska. |
| **Conda** | ~35.0 s | `environment.yml` | `conda env create -f environment.yml` | Projekty Data Science / Deep Learning wymagające bibliotek spoza ekosystemu Pythona (C/C++, MKL), kompilatorów oraz wsparcia dla GPU (CUDA). |
| **DVC** | *N/D (narzędzie danych)* | `*.dvc` (np. `data/housing.csv.dvc`), `.dvc/config` | `dvc pull` | Wersjonowanie dużych zbiorów danych i modeli ML. W odróżnieniu od Gita, przechowuje właściwe pliki w zewnętrznym magazynie (remote), a w repozytorium zapisuje jedynie lekkie pliki-wskaźniki z sumami kontrolnymi (MD5). |



## Ćwiczenie nr 3: Weryfikacja odtwarzalności środowiska i danych (Peer Review)

Sklonowano repozytorium zewnętrznego członka zespołu: `https://github.com/Dana123098/mlops-projekt.git` do niezależnego katalogu.

### 1. Wymagane polecenia do odtworzenia projektu:
```bash
# Sklonowanie repozytorium
git clone [https://github.com/Dana123098/mlops-projekt.git](https://github.com/Dana123098/mlops-projekt.git) projekt_peer
cd projekt_peer

# Próba utworzenia środowiska przez uv
uv venv
.venv\Scripts\activate
uv pip install -r requirements.txt
uv pip install dvc

# Próba odtworzenia danych z magazynu DVC
dvc pull
```

## Obrazy Docker i porównanie rozmiarów

| Obraz | Wariant budowy | IMAGE ID | Rozmiar |
| --- | --- | --- | --- |
| `projekt-api:0.1` | Jednoetapowy (single-stage) | `ba451e3cb6b8` | 1.12GB |
| `projekt-api:0.2` | Wieloetapowy (multi-stage) | `32060a22c6a2` | 904MB |

Wariant wieloetapowy jest mniejszy o około 216 MB (~19%). Różnica wynika głównie z użycia flagi `--no-cache-dir` podczas instalacji zależności oraz porzucenia pośredniego etapu `builder` — do finalnego obrazu trafiają wyłącznie gotowe pakiety skopiowane z `/install` do `/usr/local`, konfiguracja i kod aplikacji, bez pamięci podręcznej `pip` ani zbędnych artefaktów etapu budowania.