import os


GOOGLE_CREDENTIALS_ENV = "GOOGLE_APPLICATION_CREDENTIALS_JSON"
GOOGLE_CREDENTIALS_PATH = "/tmp/gcp-service-account.json"

DEFAULT_SIGNED_URL_EXPIRATION_SECONDS = int(
    os.environ.get("SIGNED_URL_EXPIRATION_SECONDS", "3600")
)


def setup_google_credentials():
    """
    RunPod 不是 GCP 环境，所以需要从环境变量读取 service account JSON。

    RunPod Environment Variables 里需要有：
    GOOGLE_APPLICATION_CREDENTIALS_JSON={{ RUNPOD_SECRET_gcp_credentials_json }}
    """
    credentials_json = os.environ.get(GOOGLE_CREDENTIALS_ENV)

    if credentials_json:
        with open(GOOGLE_CREDENTIALS_PATH, "w") as f:
            f.write(credentials_json)

        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = GOOGLE_CREDENTIALS_PATH
        