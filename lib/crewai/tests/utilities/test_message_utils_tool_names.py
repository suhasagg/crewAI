from crewai.utilities.message_utils import messages_content_text


def test_messages_content_text_handles_non_string_tool_names() -> None:
    messages = [
        {
            "role": "assistant",
            "content": "Checking.",
            "tool_calls": [
                {"function": {"name": None}},
                {"function": {"name": 123}},
            ],
        }
    ]

    assert messages_content_text(messages) == "Checking. [tool calls: unknown, 123]"
