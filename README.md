# Beauty Intelligence — AI for Product & Consumer Insights

End-to-end project analysing 1M+ Sephora skincare reviews to find what drives
negative reviews and prioritise product issues.
Data → ML → NLP → RAG → API → app → Docker, fully local and CPU-only.

Work in progress

## Run the data pipeline
1. Download the Kaggle dataset "Sephora Products and Skincare Reviews" into `data/raw/`.
2. `pip install -r requirements.txt`
3. `python -m src.data.ingest` then `python -m src.data.clean`
4. `pytest -v`