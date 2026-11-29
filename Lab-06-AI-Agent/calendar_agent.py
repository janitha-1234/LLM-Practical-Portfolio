import os
from datetime import datetime, timedelta, timezone
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

SCOPES = ["https://www.googleapis.com/auth/calendar"]
SL_TZ = timezone(timedelta(hours=5, minutes=30))  # Asia/Colombo (+05:30)


def get_calendar_service():
    creds = None
    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
            creds = flow.run_local_server(port=0)
        with open("token.json", "w") as token:
            token.write(creds.to_json())
    return build("calendar", "v3", credentials=creds)


@tool
def get_todays_schedule() -> str:
    """Retrieves all events scheduled for today on the user's Google Calendar."""
    print("\n[EXECUTING] Fetching today's Google Calendar events...")
    service = get_calendar_service()
    now = datetime.now(SL_TZ)
    start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    end_of_day = now.replace(hour=23, minute=59, second=59, microsecond=0).isoformat()

    events_result = (
        service.events()
        .list(
            calendarId="primary",
            timeMin=start_of_day,
            timeMax=end_of_day,
            singleEvents=True,
            orderBy="startTime",
        )
        .execute()
    )
    events = events_result.get("items", [])

    if not events:
        return "You have no events scheduled for today."

    lines = []
    for event in events:
        start = event["start"].get("dateTime", event["start"].get("date"))
        lines.append(f"- {event.get('summary', 'Untitled')} ({start})")
    return "Today's schedule:\n" + "\n".join(lines)


@tool
def create_calendar_event(summary: str, date: str, start_time: str, end_time: str) -> str:
    """Creates a new event in Google Calendar.
    Args:
        summary: Title of the event (e.g., 'AI Lab Review').
        date: Date in YYYY-MM-DD format (e.g., '2026-11-30').
        start_time: Start time in 24-hour HH:MM format (e.g., '14:00').
        end_time: End time in 24-hour HH:MM format (e.g., '15:00').
    """
    print(f"\n[EXECUTING] Creating calendar event '{summary}' on {date} ({start_time}-{end_time})...")
    service = get_calendar_service()
    event_body = {
        "summary": summary,
        "start": {
            "dateTime": f"{date}T{start_time}:00+05:30",
            "timeZone": "Asia/Colombo",
        },
        "end": {
            "dateTime": f"{date}T{end_time}:00+05:30",
            "timeZone": "Asia/Colombo",
        },
    }
    created = service.events().insert(calendarId="primary", body=event_body).execute()
    return f"Event '{summary}' created successfully! Link: {created.get('htmlLink')}"


llm = ChatOllama(model="llama3.2:3b", temperature=0)
tools = [get_todays_schedule, create_calendar_event]
llm_with_tools = llm.bind_tools(tools)
tool_map = {t.name: t for t in tools}


def run_agent(question: str):
    today_str = datetime.now(SL_TZ).strftime("%Y-%m-%d")
    messages = [
        SystemMessage(
            content=(
                f"You are a Google Calendar AI Assistant. Today's date is {today_str}. "
                "Use get_todays_schedule to check today's events. "
                "Use create_calendar_event to add a new event (convert times to 24-hour HH:MM format)."
            )
        ),
        HumanMessage(content=question),
    ]

    response = llm_with_tools.invoke(messages)
    messages.append(response)

    if response.tool_calls:
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            print(f"\n[TOOL SELECTED] {tool_name}")
            print(f"[TOOL ARGUMENTS] {tool_args}")

            result = tool_map[tool_name].invoke(tool_args)
            print(f"[TOOL RESULT]\n{result}")

            messages.append(
                ToolMessage(content=str(result), tool_call_id=tool_call["id"])
            )

        final_response = llm_with_tools.invoke(messages)
        print(f"\nAgent: {final_response.content}\n")
    else:
        print(f"\nAgent: {response.content}\n")


if __name__ == "__main__":
    print("=== Part D: Google Calendar AI Agent (type 'exit' to quit) ===")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break
        run_agent(user_input)