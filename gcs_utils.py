import os
import tempfile
from datetime import timedelta
from urllib.parse import urlparse

import requests
from google.cloud import storage


class GCSStorage:
    def __init__(self) -> None:
        self.client = storage.Client()

    @staticmethod
    def parse_gcs_uri(gcs_uri: str) -> tuple[str, str]:
        if not gcs_uri.startswith("gs://"):
            raise ValueError("GCS URI must start with gs://")

        parsed = urlparse(gcs_uri)
        bucket_name = parsed.netloc
        blob_name = parsed.path.lstrip("/")

        if not bucket_name or not blob_name:
            raise ValueError(
                "Invalid GCS URI; expected gs://bucket/path/file.wav"
            )

        return bucket_name, blob_name

    def download_from_gcs(
        self,
        gcs_uri: str,
        suffix: str = ".wav",
    ) -> str:
        bucket_name, blob_name = self.parse_gcs_uri(gcs_uri)
        blob = self.client.bucket(bucket_name).blob(blob_name)

        temp_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix,
        )
        temp_file.close()

        blob.download_to_filename(temp_file.name)

        return temp_file.name

    @staticmethod
    def download_from_http(
        url: str,
        suffix: str = ".wav",
    ) -> str:
        with requests.get(url, timeout=60, stream=True) as response:
            response.raise_for_status()

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix,
            ) as temp_file:
                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):
                    if chunk:
                        temp_file.write(chunk)

                return temp_file.name

    def download_reference_audio(
        self,
        source: str,
        suffix: str = ".wav",
    ) -> str:
        if source.startswith("gs://"):
            return self.download_from_gcs(source, suffix=suffix)

        if source.startswith(("http://", "https://")):
            return self.download_from_http(source, suffix=suffix)

        raise ValueError(
            "voice_url must start with gs://, http://, or https://"
        )

    def upload_file(
        self,
        local_path: str,
        output_uri: str,
    ) -> int:
        bucket_name, blob_name = self.parse_gcs_uri(output_uri)
        blob = self.client.bucket(bucket_name).blob(blob_name)

        blob.upload_from_filename(
            local_path,
            content_type="audio/wav",
        )

        return os.path.getsize(local_path)

    def generate_signed_url(
        self,
        gcs_uri: str,
        expiration_seconds: int = 3600,
    ) -> str:
        bucket_name, blob_name = self.parse_gcs_uri(gcs_uri)
        blob = self.client.bucket(bucket_name).blob(blob_name)

        return blob.generate_signed_url(
            version="v4",
            expiration=timedelta(
                seconds=expiration_seconds
            ),
            method="GET",
        )