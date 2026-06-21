import traceback
from unittest.mock import MagicMock
import google.auth
mock_creds = MagicMock()
mock_creds.universe_domain = "googleapis.com"
google.auth.default = lambda *args, **kwargs: (mock_creds, "dummy")

from rich.console import Console
from vertexai._genai.types.common import EvaluationDataset
from google.agents.cli.eval.eval_utils import prepare_eval_metrics
import vertexai

console = Console()
try:
    metrics, local_custom_count, remote_custom_count = prepare_eval_metrics(
        config_path="tests/eval/eval_config.yaml",
        metrics_str=None,
        default_config_path=None,
        console=console,
    )
    print(f"Metrics prepared: {metrics}")

    with open("artifacts/traces/generated_traces.json", "r", encoding="utf-8") as f:
        dataset = EvaluationDataset.model_validate_json(f.read())

    print("Loaded dataset. Running evaluate...")
    client = vertexai.Client(project="dummy", location="us-central1")
    result = client.evals.evaluate(dataset=dataset, metrics=metrics)
    print("Success!")
    print(result)
except Exception as e:
    traceback.print_exc()
