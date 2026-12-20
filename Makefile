PYTHON := python
APP_PORT := 8502

QUESTION := How many hours per week may a student work in pre-completion OPT while school is in session?

.PHONY: test eval app search compile

test:
	$(PYTHON) -m pytest -q

eval:
	$(PYTHON) -m eval.run_eval --provider ollama --top-k 5

app:
	$(PYTHON) -u -m streamlit run app/streamlit_app.py \
		--server.port $(APP_PORT) \
		--server.headless true \
		--server.fileWatcherType none

search:
	$(PYTHON) -u -m retrieval.search "$(QUESTION)"

compile:
	$(PYTHON) -m py_compile \
		app/streamlit_app.py \
		app/pages/1_Evaluation.py \
		eval/metrics.py \
		eval/run_eval.py \
		generation/answer.py \
		generation/llm.py \
		generation/prompts.py \
		retrieval/index.py \
		retrieval/rerank.py \
		retrieval/search.py
