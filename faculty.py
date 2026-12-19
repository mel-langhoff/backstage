from night_school.clients.comfy import ComfyClient


def main():
    client = ComfyClient()

    categories = {
        "Base Models": client.checkpoints(),
        "LoRAs": client.loras(),
        "ControlNet Models": client.controlnets(),
    }

    print("\nNIGHT SCHOOL — FACULTY DIRECTORY")

    for category, models in categories.items():
        print(f"\n{category} ({len(models)})")

        for model in models:
            print(f"  - {model}")

        if not models:
            print("  No faculty recruited yet.")


if __name__ == "__main__":
    main()