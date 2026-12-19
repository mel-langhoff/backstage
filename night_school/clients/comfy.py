import requests


class ComfyClient:
    def __init__(
        self,
        base_url="http://127.0.0.1:8188",
        session=None
    ):
        self.base_url = base_url.rstrip("/")
        self.session = session if session is not None else requests.Session()

    def get(self, endpoint):
        url = f"{self.base_url}/{endpoint.lstrip('/')}"

        response = self.session.get(url, timeout=30)
        response.raise_for_status()

        return response.json()