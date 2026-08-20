import time
import json
import math

PROCESS_STARTED_AT = time.perf_counter()

import gc
import os
import subprocess
import threading

import runpod
import torch

from config import (
    DEFAULT_SIGNED_URL_EXPIRATION_SECONDS,
    setup_google_credentials,
)
from gcs_utils import GCSStorage
from tts_service import ChatterboxService


# Worker-level configuration.
# These values are not read from job["input"].
TTS_LANGUAGE = os.getenv("TTS_LANGUAGE", "en")
TTS_EXAGGERATION = float(
    os.getenv("TTS_EXAGGERATION", "0.6")
)
TTS_CFG_WEIGHT = float(
    os.getenv("TTS_CFG_WEIGHT", "0.4")
)

ENABLE_GPU_DEBUG = (
    os.getenv("ENABLE_GPU_DEBUG", "false").lower()
    == "true"
)

CLEAR_CUDA_CACHE_AFTER_REQUEST = (
    os.getenv(
        "CLEAR_CUDA_CACHE_AFTER_REQUEST",
        "false",
    ).lower()
    == "true"
)

MAX_CONCURRENT_REQUESTS_PER_WORKER = int(
    os.getenv(
        "MAX_CONCURRENT_REQUESTS_PER_WORKER",
        "1",
    )
)

def make_json_safe(value):
    """Convert nested values into standard JSON-safe Python types."""

    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                f"Non-finite float in result: {value}"
            )
        return value

    # Handle NumPy/PyTorch scalar-like values.
    if hasattr(value, "item"):
        return make_json_safe(value.item())

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            make_json_safe(item)
            for item in value
        ]

    raise TypeError(
        f"Unsupported result type: "
        f"{type(value).__name__}"
    )

def print_gpu_debug(prefix: str) -> None:
    if not ENABLE_GPU_DEBUG:
        return

    print(
        f"===== GPU DEBUG: {prefix} =====",
        flush=True,
    )

    print(
        f"CUDA available: {torch.cuda.is_available()}",
        flush=True,
    )

    if torch.cuda.is_available():
        print(
            f"GPU name: {torch.cuda.get_device_name(0)}",
            flush=True,
        )

        print(
            f"torch allocated GB: "
            f"{torch.cuda.memory_allocated(0) / 1024**3:.2f}",
            flush=True,
        )

        print(
            f"torch reserved GB: "
            f"{torch.cuda.memory_reserved(0) / 1024**3:.2f}",
            flush=True,
        )

    try:
        result = subprocess.run(
            ["nvidia-smi"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
            check=False,
        )

        print(
            result.stdout,
            flush=True,
        )

        if result.stderr:
            print(
                f"nvidia-smi stderr: {result.stderr}",
                flush=True,
            )

    except Exception as error:
        print(
            f"nvidia-smi failed: {error}",
            flush=True,
        )


print(
    f"[startup] Python imports completed in "
    f"{time.perf_counter() - PROCESS_STARTED_AT:.2f}s",
    flush=True,
)

setup_google_credentials()

storage_service = GCSStorage()

print_gpu_debug(
    "before ChatterboxService"
)

tts_service = ChatterboxService()

print_gpu_debug(
    "after ChatterboxService"
)

gpu_semaphore = threading.Semaphore(
    MAX_CONCURRENT_REQUESTS_PER_WORKER
)

print(
    f"[startup] Worker initialized in "
    f"{time.perf_counter() - PROCESS_STARTED_AT:.2f}s; "
    f"max_concurrency="
    f"{MAX_CONCURRENT_REQUESTS_PER_WORKER}; "
    f"language={TTS_LANGUAGE}; "
    f"exaggeration={TTS_EXAGGERATION}; "
    f"cfg_weight={TTS_CFG_WEIGHT}",
    flush=True,
)


def adjust_concurrency(
    current_concurrency: int,
) -> int:
    print(
        f"[concurrency] "
        f"current={current_concurrency}, "
        f"target="
        f"{MAX_CONCURRENT_REQUESTS_PER_WORKER}",
        flush=True,
    )

    return MAX_CONCURRENT_REQUESTS_PER_WORKER


def handler(job: dict) -> dict:
    job_id = job.get(
        "id",
        "unknown",
    )

    job_input = (
        job.get("input")
        or {}
    )

    # Three required input fields.
    text = job_input.get("text")
    voice_url = job_input.get("voice_url")
    output_uri = job_input.get("output_uri")

    # Optional. When omitted, a signed download URL is returned by default.
    return_download_url = bool(
        job_input.get("return_download_url", True)
    )

    if not text:
        return {
            "error": "Missing required field: text"
        }

    if not voice_url:
        return {
            "error": "Missing required field: voice_url"
        }

    if not output_uri:
        return {
            "error": "Missing required field: output_uri"
        }

    if not output_uri.startswith("gs://"):
        return {
            "error": "output_uri must start with gs://"
        }

    reference_audio_path = None
    output_path = None

    request_started_at = time.perf_counter()

    print(
        f"[{job_id}] START",
        flush=True,
    )

    try:
        with gpu_semaphore:
            acquired_at = time.perf_counter()

            print(
                f"[{job_id}] GPU slot acquired after "
                f"{acquired_at - request_started_at:.2f}s",
                flush=True,
            )

            download_started_at = (
                time.perf_counter()
            )

            reference_audio_path = (
                storage_service.download_reference_audio(
                    voice_url
                )
            )

            print(
                f"[{job_id}] Reference audio downloaded in "
                f"{time.perf_counter() - download_started_at:.2f}s",
                flush=True,
            )

            print_gpu_debug(
                f"before generate job={job_id}"
            )

            generation_started_at = (
                time.perf_counter()
            )

            with torch.inference_mode():
                (
                    output_path,
                    sample_rate,
                    duration,
                    word_timestamps,
                    sentence_timestamps,
                ) = (
                    tts_service.generate_to_file(
                        text=text,
                        reference_audio_path=(
                            reference_audio_path
                        ),
                        exaggeration=(
                            TTS_EXAGGERATION
                        ),
                        cfg_weight=(
                            TTS_CFG_WEIGHT
                        ),
                        language=TTS_LANGUAGE,
                    )
                )

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            print(
                f"[{job_id}] TTS generated in "
                f"{time.perf_counter() - generation_started_at:.2f}s",
                flush=True,
            )

            print_gpu_debug(
                f"after generate job={job_id}"
            )

            upload_started_at = (
                time.perf_counter()
            )

            size_bytes = (
                storage_service.upload_file(
                    output_path,
                    output_uri,
                )
            )

            print(
                f"[{job_id}] Output uploaded in "
                f"{time.perf_counter() - upload_started_at:.2f}s",
                flush=True,
            )

            result = {
                "version": (
                    "v0.17.2-word-sentence-timestamps"
                ),
                "uri": output_uri,
                "size_bytes": size_bytes,
                "sample_rate": sample_rate,
                "duration": round(duration, 3),
                "timestamps": word_timestamps,
                "sentences": sentence_timestamps,
                (
                    "max_concurrent_requests_per_worker"
                ): (
                    MAX_CONCURRENT_REQUESTS_PER_WORKER
                ),
            }

            if return_download_url:
                signed_url_started_at = time.perf_counter()

                result["download_url"] = (
                    storage_service.generate_signed_url(
                        output_uri,
                        expiration_seconds=(
                            DEFAULT_SIGNED_URL_EXPIRATION_SECONDS
                        ),
                    )
                )

                print(
                    f"[{job_id}] Signed URL generated in "
                    f"{time.perf_counter() - signed_url_started_at:.2f}s",
                    flush=True,
                )

            result = make_json_safe(result)

            result_json = json.dumps(
                result,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )

            result_size_bytes = len(
                result_json.encode("utf-8")
            )

            print(
                f"[{job_id}] Result JSON validated; "
                f"size={result_size_bytes} bytes",
                flush=True,
            )

            print(
                f"[{job_id}] SUCCESS total="
                f"{time.perf_counter() - request_started_at:.2f}s",
                flush=True,
            )

            return result

    except Exception as error:
        print(
            f"[{job_id}] ERROR: {error}",
            flush=True,
        )

        return {
            "error": str(error)
        }

    finally:
        for path in (
            reference_audio_path,
            output_path,
        ):
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError as error:
                    print(
                        f"[{job_id}] Failed to remove "
                        f"{path}: {error}",
                        flush=True,
                    )

        gc.collect()

        # Keep CUDA cache by default so later requests
        # on the same worker are faster.
        if (
            CLEAR_CUDA_CACHE_AFTER_REQUEST
            and torch.cuda.is_available()
        ):
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        print_gpu_debug(
            f"after cleanup job={job_id}"
        )

        print(
            f"[{job_id}] END total="
            f"{time.perf_counter() - request_started_at:.2f}s",
            flush=True,
        )


runpod.serverless.start(
    {
        "handler": handler,
        "concurrency_modifier": (
            adjust_concurrency
        ),
    }
)