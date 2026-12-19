from unittest.mock import Mock

import pytest
import requests

from night_school.clients.comfy import ComfyClient


def test_default_base_url():
    client = ComfyClient()

    assert client.base_url == "http://127.0.0.1:8188"


def test_custom_base_url():
    client = ComfyClient("http://localhost:9000")

    assert client.base_url == "http://localhost:9000"


def test_removes_trailing_slash():
    client = ComfyClient("http://localhost:8188/")

    assert client.base_url == "http://localhost:8188"
    
def test_get_returns_json():
    session = Mock()
    response = session.get.return_value
    response.json.return_value = {"status": "ready"}

    client = ComfyClient(session=session)

    result = client.get("system_stats")

    assert result == {"status": "ready"}

    session.get.assert_called_once_with(
        "http://127.0.0.1:8188/system_stats",
        timeout=30
    )

    response.raise_for_status.assert_called_once()


def test_get_handles_leading_slash():
    session = Mock()
    client = ComfyClient(session=session)

    client.get("/system_stats")

    session.get.assert_called_once_with(
        "http://127.0.0.1:8188/system_stats",
        timeout=30
    )


def test_get_raises_http_error():
    session = Mock()

    session.get.return_value.raise_for_status.side_effect = (
        requests.HTTPError("Server error")
    )

    client = ComfyClient(session=session)

    with pytest.raises(requests.HTTPError):
        client.get("system_stats")