.PHONY: install test run docker figures
install:
	pip install -r requirements.txt && pip install -e .
test:
	pytest -v --cov=carbon_assistant
run:
	uvicorn carbon_assistant.api:app --reload --port 8000
docker:
	docker build -t carbon-assistant . && docker run --rm -p 8000:8000 --env-file .env carbon-assistant
figures:
	python docs/make_figures.py
