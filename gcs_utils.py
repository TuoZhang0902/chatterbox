import os
import tempfile
from datetime import timedelta
from urllib.parse import urlparse

import requests
from google.cloud import storage


class GCSStorage:
    def __init__(self):
        self.client = storage.Client()

    def parse_gcs_uri(self, gcs_uri: str):
        """
        gs://bucket-name/path/to/file.wav
        ->
        bucket-name, path/to/file.wav
        """
        if not gcs_uri.startswith("gs://"):
            raise ValueError("GCS uri must start with gs://")

        parsed = urlparse(gcs_uri)
        bucket_name = parsed.netloc
        blob_name = parsed.path.lstrip("/")

        if not bucket_name or not blob_name:
            raise ValueError("Invalid GCS uri. Expected gs://bucket/path/file.wav")

        return bucket_name, blob_name

    def download_from_gcs(self, gcs_uri: str, suffix=".wav") -> str:
        bucket_name, blob_name = self.parse_gcs_uri(gcs_uri)

        bucket = self.client.bucket(bucket_name)
        blob = bucket.blob(blob_name)

        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        temp_file.close()

        blob.download_to_filename(temp_file.name)

        return temp_file.name

    def download_from_http(self, url: str, suffix=".wav") -> str:
        response = requests.get(url, timeout=60)
        response.raise_for_status()

        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        temp_file.write(response.content)
        temp_file.close()

        return temp_file.name

    def download_reference_audio(self, source: str, suffix=".wav") -> str:
        """
        支持：
        1. gs://... 私有 GCS 音频
        2. https://... 公网音频或 signed URL
        """
        if source.startswith("gs://"):
            return self.download_from_gcs(source, suffix=suffix)

        if source.startswith("http://") or source.startswith("https://"):
            return self.download_from_http(source, suffix=suffix)

        raise ValueError("voice_url must start with gs://, http://, or https://")

    def upload_file(self, local_path: str, output_uri: str) -> int:
        bucket_name, blob_name = self.parse_gcs_uri(output_uri)

        bucket = self.client.bucket(bucket_name)
        blob = bucket.blob(blob_name)

        blob.upload_from_filename(
            local_path,
            content_type="audio/wav"
        )

        return os.path.getsize(local_path)

    def generate_signed_url(self, gcs_uri: str, expiration_seconds: int = 3600) -> str:
        bucket_name, blob_name = self.parse_gcs_uri(gcs_uri)

        bucket = self.client.bucket(bucket_name)
        blob = bucket.blob(blob_name)

        return blob.generate_signed_url(
            version="v4",
            expiration=timedelta(seconds=expiration_seconds),
            method="GET"
        )
    