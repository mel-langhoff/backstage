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
    
    def system_stats(self):
        return self.get("system_stats")

    def node_info(self, node_name):
        return self.get(f"object_info/{node_name}")

    def checkpoints(self):
        data = self.node_info("CheckpointLoaderSimple")
        return data["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]

    def loras(self):
        data = self.node_info("LoraLoader")
        return data["LoraLoader"]["input"]["required"]["lora_name"][0]

    def controlnets(self):
        data = self.node_info("ControlNetLoader")
        return data["ControlNetLoader"]["input"]["required"]["control_net_name"][0]
    
    def post(self, endpoint, payload):
        url = f"{self.base_url}/{endpoint.lstrip('/')}"

        response = self.session.post(
            url,
            json=payload,
            timeout=30
        )

        if not response.ok:
            print("\nCOMFYUI ERROR:")
            print(response.text)
            print()

        response.raise_for_status()

        return response.json()
    
    def post(self, endpoint, payload):
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        response = self.session.post(
            url,
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        return response.json()