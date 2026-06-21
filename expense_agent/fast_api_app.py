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
import base64
from contextlib import aclosing
import json
import logging
import os
import uuid
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.cli.utils.service_factory import create_session_service_from_options
from google.adk.runners import Runner
from google.genai import types
from pydantic import BaseModel, Field

from expense_agent.agent import root_agent
from expense_agent.app_utils.telemetry import setup_telemetry
from expense_agent.app_utils.typing import Feedback

# Setup standard Python logging for console logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Telemetry configuration
setup_telemetry()
otel_to_cloud = False  # Set to False per rules

allow_origins = (
    os.getenv("ALLOW_ORIGINS", "").split(",") if os.getenv("ALLOW_ORIGINS") else None
)

# Artifact bucket for ADK (created by Terraform, passed via env var)
logs_bucket_name = os.environ.get("LOGS_BUCKET_NAME")

# In-memory session configuration - no persistent storage
session_service_uri = None

artifact_service_uri = f"gs://{logs_bucket_name}" if logs_bucket_name else None

AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    web=True,
    artifact_service_uri=artifact_service_uri,
    allow_origins=allow_origins,
    session_service_uri=session_service_uri,
    otel_to_cloud=otel_to_cloud,
)
app.title = "ambient-expense-agent"
app.description = "API for interacting with the Agent ambient-expense-agent"

# Initialize Session Service and Runner for the custom trigger endpoint
session_service = create_session_service_from_options(
    base_dir=AGENT_DIR,
    session_service_uri=session_service_uri,
)
runner = Runner(
    agent=root_agent,
    session_service=session_service,
    app_name="expense_agent",
)

# Pub/Sub Payload schemas
class PubSubMessage(BaseModel):
    data: Optional[Any] = Field(default=None, description="Base64-encoded message data or JSON object.")
    attributes: Optional[dict[str, str]] = Field(default=None, description="Message attributes.")
    messageId: Optional[str] = Field(default=None, description="Pub/Sub message ID.")
    publishTime: Optional[str] = Field(default=None, description="Publish timestamp.")

class PubSubPayload(BaseModel):
    message: PubSubMessage
    subscription: Optional[str] = Field(
        default=None,
        description="Full subscription name (e.g. projects/p/subscriptions/s).",
    )

@app.post("/feedback")
def collect_feedback(feedback: Feedback) -> dict[str, str]:
    """Collect and log feedback.

    Args:
        feedback: The feedback data to log

    Returns:
        Success message
    """
    logger.info(f"Feedback: {feedback.model_dump()}")
    return {"status": "success"}

@app.post("/pubsub")
@app.post("/trigger/pubsub")
@app.post("/apps/expense_agent/trigger/pubsub")
async def trigger_pubsub(payload: PubSubPayload) -> dict[str, str]:
    """Custom Pub/Sub push subscription endpoint.
    
    Normalizes the subscription path down to the short subscription name
    to keep session records readable.
    """
    subscription_path = payload.subscription or "pubsub-caller"
    # Normalize: e.g. "projects/my-project/subscriptions/my-subscription" -> "my-subscription"
    subscription_short_name = subscription_path.split("/")[-1]
    
    logger.info(
        f"Received Pub/Sub message: ID={payload.message.messageId}, "
        f"Subscription={subscription_path} (normalized to: {subscription_short_name})"
    )
    
    # Handle direct dictionary/object or base64 data
    data_str = ""
    if payload.message.data is not None:
        data = payload.message.data
        if isinstance(data, dict):
            data_str = json.dumps(data)
        elif isinstance(data, str):
            try:
                # Try decoding as base64 first
                data_bytes = base64.b64decode(data, validate=True)
                data_str = data_bytes.decode("utf-8")
            except Exception:
                # Fall back to raw string
                data_str = data
        else:
            data_str = str(data)
            
    # Run the workflow with the decoded message
    message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=data_str)]
    )
    
    session_id = str(uuid.uuid4())
    
    # Retrieve or create session
    session = await session_service.get_session(
        app_name="expense_agent",
        user_id=subscription_short_name,
        session_id=session_id,
    )
    if not session:
        session = await session_service.create_session(
            app_name="expense_agent",
            user_id=subscription_short_name,
            session_id=session_id,
        )
        
    events = []
    try:
        async with aclosing(
            runner.run_async(
                user_id=subscription_short_name,
                session_id=session.id,
                new_message=message,
            )
        ) as agen:
            async for event in agen:
                events.append(event)
    except Exception as e:
        logger.error(f"Error running workflow: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Agent workflow execution failed: {e}",
        )
        
    # Check if workflow paused (requires approval)
    is_paused = False
    for event in events:
        if hasattr(event, "node_info") and event.node_info and event.node_info.path:
            if "request_approval" in str(event.node_info.path):
                is_paused = True
                break
                
    if is_paused:
        return {
            "status": "paused",
            "session_id": session_id,
            "message": "Expense requires manager approval."
        }
        
    # Otherwise, return approved or final status
    last_output = events[-1].output if (events and hasattr(events[-1], "output")) else {}
    status = last_output.get("status", "success")
    
    message_val = last_output.get("message")
    if not message_val:
        amount = last_output.get("amount", 0.0)
        submitter = last_output.get("submitter", "unknown")
        message_val = f"Expense auto-approved: ${amount:.2f} from {submitter}"
        
    return {
        "status": status,
        "session_id": session_id,
        "message": message_val
    }

# Main execution
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
