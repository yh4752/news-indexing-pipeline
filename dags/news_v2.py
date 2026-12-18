"""RECONSTRUCTED DAG registration; configure explicitly, never seed Source during import."""

import json
import os
from pathlib import Path

from news_rag_reconstruction.airflow_dag import create_dag
from news_rag_reconstruction.orchestration import DagConfig

if config_path := os.environ.get("NEWS_RAG_V2_DAG_CONFIG"):
    data = json.loads(Path(config_path).read_text())
    if not isinstance(data, dict):
        raise ValueError("DAG config must be a JSON object")
    dag = create_dag(DagConfig.from_dict(data))
