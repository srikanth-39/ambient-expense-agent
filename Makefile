.PHONY: install playground test lint run

install:
	uv sync --dev

playground:
	uv run uvicorn expense_agent.fast_api_app:app --host 127.0.0.1 --port 8080

test:
	uv run pytest tests/integration

lint:
	agents-cli lint --fix

run:
	uv run uvicorn expense_agent.fast_api_app:app --host 127.0.0.1 --port 8080

generate-traces:
	uv run python tests/eval/generate_traces.py

grade:
	uv run python tests/eval/grade_traces.py

