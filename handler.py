import os
import tempfile
from urllib.parse import urlparse

import numpy as np
import requests
import runpod
import torch
import soundfile as sf
from google.cloud import storage

from chatterbox.tts import ChatterboxTTS


def setup_google_credentials():
    """
    RunPod 不是 GCP 环境，所以需要从环境变量读取 service account JSON。

    RunPod Environment Variables 里需要有：
    GOOGLE_APPLICATION_CREDENTIALS_JSON={{ RUNPOD_SECRET_gcp_credentials_json }}
    """
    credentials_json = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS_JSON")

    if credentials_json:
        credentials_path = "/tmp/gcp-service-account.json"

        with open(credentials_path, "w") as f:
            f.write(credentials_json)

        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = credentials_path


setup_google_credentials()


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading Chatterbox model on {DEVICE}...")
model = ChatterboxTTS.from_pretrained(device=DEVICE)
print("Model loaded.")


def parse_gcs_uri(gcs_uri: str):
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


def download_file_from_http_url(url: str, suffix=".wav") -> str:
    """
    下载公开的 https/http 参考音频。
    """
    response = requests.get(url, timeout=60)
    response.raise_for_status()

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp_file.write(response.content)
    temp_file.close()

    return temp_file.name


def download_file_from_gcs(gcs_uri: str, suffix=".wav") -> str:
    """
    下载私有 GCS 参考音频。
    需要 GOOGLE_APPLICATION_CREDENTIALS_JSON 有读取权限。
    """
    bucket_name, blob_name = parse_gcs_uri(gcs_uri)

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp_file.close()

    blob.download_to_filename(temp_file.name)

    return temp_file.name


def download_reference_audio(source: str, suffix=".wav") -> str:
    """
    voice_url 支持两种格式：

    1. gs://bucket/path/file.wav
       用 GCS SDK 下载，适合私有用户音频。

    2. https://example.com/file.wav
       用 requests 下载，适合公开音频或 signed URL。
    """
    if source.startswith("gs://"):
        return download_file_from_gcs(source, suffix=suffix)

    if source.startswith("http://") or source.startswith("https://"):
        return download_file_from_http_url(source, suffix=suffix)

    raise ValueError("voice_url must start with gs://, http://, or https://")


def normalize_audio_array(wav):
    """
    把 Chatterbox 输出整理成 soundfile 可以写入的 numpy audio array。
    """
    if isinstance(wav, torch.Tensor):
        wav = wav.detach().cpu().float().numpy()

    wav = np.asarray(wav, dtype=np.float32)

    # Chatterbox 可能返回 [1, T] 或 [T]
    wav = np.squeeze(wav)

    # 防止 NaN / inf
    wav = np.nan_to_num(wav)

    # 音频安全范围
    wav = np.clip(wav, -1.0, 1.0)

    return wav


def upload_file_to_gcs(local_path: str, output_uri: str) -> int:
    """
    把 RunPod 本地生成的 wav 上传到 GCS。
    返回文件大小 size_bytes。
    """
    bucket_name, blob_name = parse_gcs_uri(output_uri)

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)

    blob.upload_from_filename(
        local_path,
        content_type="audio/wav"
    )

    return os.path.getsize(local_path)


def handler(job):
    job_input = job.get("input", {})

    text = job_input.get("text")
    voice_url = job_input.get("voice_url")
    output_uri = job_input.get("output_uri")

    if not text:
        return {"error": "Missing required field: text"}

    if not voice_url:
        return {"error": "Missing required field: voice_url"}

    if not output_uri:
        return {"error": "Missing required field: output_uri"}

    if not output_uri.startswith("gs://"):
        return {"error": "output_uri must start with gs://"}

    reference_audio_path = None
    output_path = None

    try:
        # 1. 下载参考音频
        reference_audio_path = download_reference_audio(voice_url)

        # 2. 用 Chatterbox 生成语音
        exaggeration = job_input.get("exaggeration", 0.7)
        cfg_weight = job_input.get("cfg_weight", 0.3)

        wav = model.generate(
            text,
            audio_prompt_path=reference_audio_path,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight
        )

        sample_rate = getattr(model, "sr", 24000)
        wav_np = normalize_audio_array(wav)

        # 3. 写成本地临时 wav
        output_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        output_path = output_file.name
        output_file.close()

        sf.write(output_path, wav_np, sample_rate, format="WAV")

        # 4. 上传到 GCS
        size_bytes = upload_file_to_gcs(output_path, output_uri)

        # 5. 返回和原 GCP service 一致的结构
        return {
            "uri": output_uri,
            "size_bytes": size_bytes
        }

    except Exception as e:
        return {"error": str(e)}

    finally:
        if reference_audio_path and os.path.exists(reference_audio_path):
            os.remove(reference_audio_path)

        if output_path and os.path.exists(output_path):
            os.remove(output_path)


runpod.serverless.start({"handler": handler})