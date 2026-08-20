import os


GOOGLE_CREDENTIALS_ENV = "GOOGLE_APPLICATION_CREDENTIALS_JSON"
GOOGLE_CREDENTIALS_PATH = "/tmp/gcp-service-account.json"

DEFAULT_SIGNED_URL_EXPIRATION_SECONDS = int(
    os.environ.get("SIGNED_URL_EXPIRATION_SECONDS", "3600")
)


def setup_google_credentials() -> None:
    """Write the GCP service-account JSON supplied through a RunPod secret."""
    credentials_json = os.environ.get(GOOGLE_CREDENTIALS_ENV)

    if not credentials_json:
        return

    with open(GOOGLE_CREDENTIALS_PATH, "w", encoding="utf-8") as file:
        file.write(credentials_json)

    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = GOOGLE_CREDENTIALS_PATH