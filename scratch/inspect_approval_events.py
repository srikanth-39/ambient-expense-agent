import json
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from expense_agent.agent import root_agent

session_service = InMemorySessionService()
session = session_service.create_session_sync(user_id="test_user", app_name="test")
runner = Runner(agent=root_agent, session_service=session_service, app_name="test")

expense_payload = {
    "data": {
        "amount": 250.00,
        "submitter": "charlie@company.com",
        "category": "travel",
        "description": "Flight ticket booking for tech conference",
        "date": "2026-06-20",
    }
}

message = types.Content(
    role="user", parts=[types.Part.from_text(text=json.dumps(expense_payload))]
)

print("--- Running Phase 1 (Submit Expense) ---")
events_phase1 = list(
    runner.run(
        new_message=message,
        user_id="test_user",
        session_id=session.id,
        run_config=RunConfig(streaming_mode=StreamingMode.SSE),
    )
)

print(f"Phase 1 yielded {len(events_phase1)} events:")
for i, ev in enumerate(events_phase1):
    print(f"  Event {i}: node={getattr(ev, 'node_info', None)}, output={getattr(ev, 'output', None)}, content={getattr(ev, 'content', None)}")

# Get the latest state to see if it detected prompt injection
state = session_service.get_session_sync(user_id="test_user", app_name="test", session_id=session.id).state
print(f"State after Phase 1: prompt_injection_detected={state.get('prompt_injection_detected')}")

# Find the interrupt ID from the yielded events
interrupt_id = None
for ev in events_phase1:
    if ev.content and ev.content.parts:
        for part in ev.content.parts:
            if part.function_call and part.function_call.name == "adk_request_input":
                interrupt_id = part.function_call.id
                break
    if interrupt_id:
        break

print(f"Detected interrupt ID: {interrupt_id}")

print("\n--- Running Phase 2 (Resume / Decision) ---")
# Automate decision: if prompt injection detected reject, else approve
decision_text = "reject" if state.get("prompt_injection_detected") else "approve"

resume_message = types.Content(
    role="user",
    parts=[
        types.Part(
            function_response=types.FunctionResponse(
                id=interrupt_id,
                name="adk_request_input",
                response={"decision": decision_text}
            )
        )
    ]
)

events_phase2 = list(
    runner.run(
        new_message=resume_message,
        user_id="test_user",
        session_id=session.id,
        run_config=RunConfig(streaming_mode=StreamingMode.SSE),
    )
)

print(f"Phase 2 yielded {len(events_phase2)} events:")
for i, ev in enumerate(events_phase2):
    print(f"  Event {i}: node={getattr(ev, 'node_info', None)}, output={getattr(ev, 'output', None)}, content={getattr(ev, 'content', None)}")

