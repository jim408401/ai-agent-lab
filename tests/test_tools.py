import json
from typing import Literal

from agentlab.tools import ToolRegistry


def make():
    reg = ToolRegistry(max_output_chars=50)

    @reg.tool
    def get_weather(city: str, unit: Literal["celsius", "fahrenheit"] = "celsius") -> dict:
        """Get the current weather. Use for weather questions.

        Args:
            city: City name, e.g. "Taipei".
            unit: Temperature unit.
        """
        if city == "boom":
            raise RuntimeError("upstream down")
        return {"city": city, "temp": 28, "unit": unit}

    @reg.tool(name="echo")
    def _echo(text: str) -> str:
        """Echo text back."""
        return text

    return reg


def test_schema_from_signature_and_docstring():
    s = make().schemas()[0]["function"]
    assert s["name"] == "get_weather"
    assert s["description"] == "Get the current weather. Use for weather questions."
    props = s["parameters"]["properties"]
    assert props["city"] == {"type": "string", "description": 'City name, e.g. "Taipei".'}
    assert props["unit"]["enum"] == ["celsius", "fahrenheit"]
    assert s["parameters"]["required"] == ["city"]


def test_execute_success_and_custom_name():
    reg = make()
    assert json.loads(reg.execute("get_weather", '{"city": "Taipei"}'))["temp"] == 28
    assert reg.execute("echo", {"text": "hi"}) == "hi"


def test_errors_are_returned_not_raised():
    reg = make()
    assert json.loads(reg.execute("nope", "{}"))["error"]["type"] == "UnknownTool"
    assert json.loads(reg.execute("get_weather", "{bad json"))["error"]["type"] == "InvalidJSON"
    assert json.loads(reg.execute("get_weather", '{"town": "x"}'))["error"]["type"] == "InvalidArguments"
    err = json.loads(reg.execute("get_weather", '{"city": "boom"}'))["error"]
    assert err["type"] == "RuntimeError" and "upstream down" in err["message"]


def test_long_output_is_truncated():
    out = make().execute("echo", {"text": "x" * 200})
    assert out.startswith("x" * 50) and "truncated" in out
