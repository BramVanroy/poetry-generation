# Format source code automatically
style:
	black src/poetry_gen tests
	isort src/poetry_gen tests

# Control quality
quality:
	black --check --diff src/poetry_gen tests
	isort --check-only src/poetry_gen tests
	flake8 src/poetry_gen tests

# Run tests
test:
	pytest
