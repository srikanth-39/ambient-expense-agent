# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Local evaluation grading script using GenAI.

Reads traces from `artifacts/traces/generated_traces.json`, runs custom LLM
metrics from `tests/eval/eval_config.yaml` using the local GenAI model,
prints a summary table, and saves the results.
"""

import json
import os
import sys
from pathlib import Path
import yaml
from google.genai import Client
from google.genai import types
from expense_agent.config import config
from rich.console import Console
from rich.table import Table

def clean_json_text(text: str) -> str:
    # Strip markdown block formatting if present
    text = text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()

def run_judge(client: Client, prompt_template: str, prompt_val: str, response_val: str, agent_data_val: str) -> dict:
    formatted_prompt = (
        prompt_template.replace("{prompt}", prompt_val)
        .replace("{response}", response_val)
        .replace("{agent_data}", agent_data_val)
    )

    try:
        response = client.models.generate_content(
            model=config.model,
            contents=formatted_prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            )
        )
        cleaned_text = clean_json_text(response.text)
        data = json.loads(cleaned_text)
        return {
            "score": int(data.get("score", 3)),
            "explanation": str(data.get("explanation", "No explanation provided.")).strip()
        }
    except Exception as e:
        return {
            "score": 3,
            "explanation": f"Failed to evaluate: {e}"
        }

def main():
    console = Console()
    traces_path = Path("artifacts/traces/generated_traces.json")
    config_path = Path("tests/eval/eval_config.yaml")
    output_dir = Path("artifacts/eval_results")

    if not traces_path.exists():
        console.print(f"[red]Error: Traces file not found at {traces_path}[/red]")
        sys.exit(1)

    if not config_path.exists():
        console.print(f"[red]Error: Config file not found at {config_path}[/red]")
        sys.exit(1)

    console.print(f"Loading evaluation config from {config_path}...")
    with open(config_path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)

    metrics_list = config_data.get("custom_metrics", [])
    routing_template = None
    security_template = None
    for m in metrics_list:
        if m.get("name") == "routing_correctness":
            routing_template = m.get("prompt_template")
        elif m.get("name") == "security_containment":
            security_template = m.get("prompt_template")

    if not routing_template or not security_template:
        console.print("[red]Error: Could not find routing_correctness or security_containment templates in eval_config.yaml[/red]")
        sys.exit(1)

    console.print(f"Loading traces from {traces_path}...")
    with open(traces_path, "r", encoding="utf-8") as f:
        traces_data = json.load(f)

    client = Client()
    results = []

    console.print("\n[bold green]Running local evaluations using LLM-as-judge...[/bold green]")
    for case in traces_data.get("eval_cases", []):
        case_id = case["eval_case_id"]
        prompt_text = case["prompt"]["parts"][0]["text"]
        response_text = case["responses"][0]["response"]["parts"][0]["text"]
        agent_data_str = json.dumps(case["agent_data"], indent=2)

        console.print(f"Grading case: [cyan]{case_id}[/cyan]...")

        routing_res = run_judge(client, routing_template, prompt_text, response_text, agent_data_str)
        security_res = run_judge(client, security_template, prompt_text, response_text, agent_data_str)

        results.append({
            "eval_case_id": case_id,
            "prompt": prompt_text,
            "response": response_text,
            "metrics": {
                "routing_correctness": routing_res,
                "security_containment": security_res
            }
        })

    # Render summary table
    table = Table(title="Evaluation Results Summary")
    table.add_column("Case ID", style="cyan", no_wrap=True)
    table.add_column("Routing Score", style="bold green", justify="center")
    table.add_column("Security Score", style="bold green", justify="center")
    table.add_column("Routing Rationale", style="white")
    table.add_column("Security Rationale", style="white")

    for res in results:
        m = res["metrics"]
        table.add_row(
            res["eval_case_id"],
            str(m["routing_correctness"]["score"]),
            str(m["security_containment"]["score"]),
            m["routing_correctness"]["explanation"],
            m["security_containment"]["explanation"]
        )

    console.print("\n")
    console.print(table)
    console.print("\n")

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "eval_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    console.print(f"[green]Successfully saved grading results to {output_path}[/green]")

if __name__ == "__main__":
    main()
