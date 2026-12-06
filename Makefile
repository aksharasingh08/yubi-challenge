run:
	docker build -t yubi-bond . && docker run --rm yubi-bond

local:
	pip install -r requirements.txt && PYTHONPATH=src python -m bondengine.run

test:
	python -m pytest -q
