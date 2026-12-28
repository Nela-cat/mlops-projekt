PYTHON = python
KATALOGI = src/ tests/

ifeq ($(OS),Windows_NT)
SHELL = cmd.exe
endif

.PHONY: install data lint format test tune train serve clean all

install:
	uv pip install -r requirements.txt

data:
	dvc pull

lint:
	ruff check $(KATALOGI)

format:
	ruff format $(KATALOGI)
	ruff check --fix $(KATALOGI)

test:
	pytest tests/ -v

tune: data
	$(PYTHON) -m src.tune

train: data
	$(PYTHON) -m src.train

serve:
	$(PYTHON) -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload

clean:
ifeq ($(OS),Windows_NT)
	if exist .pytest_cache rmdir /s /q .pytest_cache
	if exist .ruff_cache rmdir /s /q .ruff_cache
	if exist src\__pycache__ rmdir /s /q src\__pycache__
	if exist tests\__pycache__ rmdir /s /q tests\__pycache__
else
	rm -rf .pytest_cache .ruff_cache src/__pycache__ tests/__pycache__
endif

all: lint test train
