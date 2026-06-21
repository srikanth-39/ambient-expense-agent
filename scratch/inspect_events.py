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
        "amount": 50.00,
        "submitter": "alice@example.com",
        "category": "meals",
        "description": "Client dinner",
        "date": "2026-06-19",
    }
}

message = types.Content(
    role="user", parts=[types.Part.from_text(text=json.dumps(expense_payload))]
)

events = list(
    runner.run(
        new_message=message,
        user_id="test_user",
        session_id=session.id,
        run_config=RunConfig(streaming_mode=StreamingMode.SSE),
    )
)

print(f"Number of events: {len(events)}")
for idx, event in enumerate(events):
    print(f"\n--- Event {idx} ---")
    print(f"Type: {type(event)}")
    print(f"Dir: {dir(event)}")
    print(f"Output: {getattr(event, 'output', None)}")
    print(f"Content: {getattr(event, 'content', None)}")
    print(f"Node Info: {getattr(event, 'node_info', None)}")
    if getattr(event, 'node_info', None):
        print(f"Node Info path: {event.node_info.path}")
