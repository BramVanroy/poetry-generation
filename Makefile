quality:
	ruff check src/poetry_gen scripts/
	ruff format --check src/poetry_gen scripts/

style:
	ruff check src/poetry_gen scripts/ --fix
	ruff format src/poetry_gen scripts/

style-unsafe:
	ruff check src/poetry_gen scripts/ --fix --unsafe-fixes
	ruff format src/poetry_gen scripts/

# Run tests
test:
	pytest
