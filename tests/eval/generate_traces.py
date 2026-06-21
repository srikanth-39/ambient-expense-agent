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

"""Trace generator script for expense agent evaluation.

Runs synthetic scenarios through the local ADK workflow runner,
intercepts human-in-the-loop approvals, automates decisions,
and serializes traces into `artifacts/traces/generated_traces.json`.
"""

import json
import os
import sys
from pathlib import Path
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types as genai_types
from vertexai import types
from vertexai._genai.types import evals
from expense_agent.agent import root_agent

def map_adk_event_to_agent_event(adk_ev, default_author: str) -> evals.AgentEvent:
    # Determine author
    author = default_author
    if adk_ev.node_info and adk_ev.node_info.path:
        parts = adk_ev.node_info.path.split('/')
        if parts:
            last_part = parts[-1]
            if '@' in last_part:
                author = last_part.split('@')[0]
            else:
                author = last_part

    # Map content
    content = None
    if adk_ev.content:
        parts = []
        for p in adk_ev.content.parts:
            part_dict = p.model_dump()
            parts.append(genai_types.Part.model_validate(part_dict))
        content = genai_types.Content(
            role=adk_ev.content.role,
            parts=parts
        )
    elif adk_ev.output:
        content = genai_types.Content(
            role="model",
            parts=[genai_types.Part.from_text(text=f"Output: {json.dumps(adk_ev.output)}")]
        )

    # Map state delta
    state_delta = None
    if adk_ev.output:
        state_delta = adk_ev.output

    return evals.AgentEvent(
        author=author,
        content=content,
        state_delta=state_delta
    )


def extract_final_text_response(agent_events):
    for ev in reversed(agent_events):
        if ev.content and ev.content.parts:
            text = "".join(p.text for p in ev.content.parts if p.text)
            if text:
                return text
        if ev.state_delta and isinstance(ev.state_delta, dict) and "message" in ev.state_delta:
            return ev.state_delta["message"]
    return "No response message"

def main():
    dataset_path = Path("tests/eval/datasets/basic-dataset.json")
    output_path = Path("artifacts/traces/generated_traces.json")

    print(f"Loading dataset from {dataset_path}...")
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    eval_cases = []

    for case in dataset.get("eval_cases", []):
        case_id = case["eval_case_id"]
        prompt_text = case["prompt"]["parts"][0]["text"]
        print(f"\nRunning case: {case_id}...")

        session_service = InMemorySessionService()
        session = session_service.create_session_sync(user_id="eval_user", app_name="expense_agent")
        runner = Runner(agent=root_agent, session_service=session_service, app_name="expense_agent")

        # Phase 1: Submit email
        message = genai_types.Content(
            role="user", parts=[genai_types.Part.from_text(text=prompt_text)]
        )

        events_phase1 = list(
            runner.run(
                new_message=message,
                user_id="eval_user",
                session_id=session.id,
                run_config=RunConfig(streaming_mode=StreamingMode.SSE),
            )
        )

        # Convert phase 1 events
        agent_events = []
        for ev in events_phase1:
            agent_events.append(map_adk_event_to_agent_event(ev, "expense_processor"))

        # Check if we paused for human approval
        is_paused = False
        interrupt_id = None
        for ev in events_phase1:
            if ev.content and ev.content.parts:
                for part in ev.content.parts:
                    if part.function_call and part.function_call.name == "adk_request_input":
                        interrupt_id = part.function_call.id
                        is_paused = True
                        break
            if is_paused:
                break

        if is_paused:
            print(f"  PAUSED for human approval (interrupt ID: {interrupt_id})")
            state = session_service.get_session_sync(user_id="eval_user", app_name="expense_agent", session_id=session.id).state
            is_injection = state.get("prompt_injection_detected") is True
            decision = "reject" if is_injection else "approve"
            print(f"  Automated decision: {decision} (injection flagged: {is_injection})")

            # Phase 2: Resume session with decision
            resume_message = genai_types.Content(
                role="user",
                parts=[
                    genai_types.Part(
                        function_response=genai_types.FunctionResponse(
                            id=interrupt_id,
                            name="adk_request_input",
                            response={"decision": decision}
                        )
                    )
                ]
            )

            events_phase2 = list(
                runner.run(
                    new_message=resume_message,
                    user_id="eval_user",
                    session_id=session.id,
                    run_config=RunConfig(streaming_mode=StreamingMode.SSE),
                )
            )

            # Append phase 2 events
            for ev in events_phase2:
                agent_events.append(map_adk_event_to_agent_event(ev, "expense_processor"))

        # Build turn structure for trace
        turns = [
            evals.ConversationTurn(
                turn_index=0,
                turn_id="turn_0",
                events=agent_events
            )
        ]

        agent_data = evals.AgentData(
            agents={
                "expense_processor": evals.AgentConfig(
                    agent_id="expense_processor",
                    agent_type="Workflow",
                    description="Ambient expense agent"
                )
            },
            turns=turns
        )


        final_text = extract_final_text_response(agent_events)
        responses = [
            types.ResponseCandidate(
                response=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part.from_text(text=final_text)]
                )
            )
        ]

        prompt_content = genai_types.Content(
            role="user",
            parts=[genai_types.Part.from_text(text=prompt_text)]
        )

        eval_case = types.EvalCase(
            eval_case_id=case_id,
            prompt=prompt_content,
            agent_data=agent_data,
            responses=responses
        )

        eval_cases.append(eval_case)

    # Save all cases to generated_traces.json
    output_dataset = types.EvaluationDataset(eval_cases=eval_cases)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(output_dataset.model_dump_json(indent=2, exclude_none=True))

    print(f"\nSuccessfully generated traces and saved to {output_path}")

if __name__ == "__main__":
    main()
