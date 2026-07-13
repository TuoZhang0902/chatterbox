import os
import subprocess
import threading
import time
import gc

import torch
import runpod

from config import (
    DEFAULT_SIGNED_URL_EXPIRATION_SECONDS,
    setup_google_credentials,
)
from gcs_utils import GCSStorage
from tts_service import ChatterboxService


def print_gpu_debug(prefix):
    print(f"===== GPU DEBUG: {prefix} =====", flush=True)

    if torch.cuda.is_available():
        print("CUDA available: True", flush=True)
        print("GPU name:", torch.cuda.get_device_name(0), flush=True)
        print(
            "torch allocated GB:",
            round(torch.cuda.memory_allocated(0) / 1024**3, 2),
            flush=True,
        )
        print(
            "torch reserved GB:",
            round(torch.cuda.memory_reserved(0) / 1024**3, 2),
            flush=True,
        )
    else:
        print("CUDA available: False", flush=True)

    try:
        result = subprocess.run(
            ["nvidia-smi"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        print(result.stdout, flush=True)
        if result.stderr:
            print("nvidia-smi stderr:", result.stderr, flush=True)
    except Exception as e:
        print("nvidia-smi failed:", str(e), flush=True)


setup_google_credentials()

storage_service = GCSStorage()

print_gpu_debug("before ChatterboxService")
tts_service = ChatterboxService()
print_gpu_debug("after ChatterboxService")


# Max number of requests allowed to run inside ONE worker at the same time.
#
# Start from 1. Then slowly test:
# MAX_CONCURRENT_REQUESTS_PER_WORKER=2
# MAX_CONCURRENT_REQUESTS_PER_WORKER=3
#
# Do not jump directly to 5 for GPU TTS.
MAX_CONCURRENT_REQUESTS_PER_WORKER = int(
    os.getenv("MAX_CONCURRENT_REQUESTS_PER_WORKER", "1")
)

gpu_semaphore = threading.Semaphore(MAX_CONCURRENT_REQUESTS_PER_WORKER)

print(
    f"MAX_CONCURRENT_REQUESTS_PER_WORKER={MAX_CONCURRENT_REQUESTS_PER_WORKER}",
    flush=True,
)


def adjust_concurrency(current_concurrency):
    """
    Tell RunPod how many jobs this worker is allowed to receive concurrently.

    Example:
    MAX_CONCURRENT_REQUESTS_PER_WORKER=1 -> one job at a time per worker
    MAX_CONCURRENT_REQUESTS_PER_WORKER=2 -> up to two jobs at the same time per worker
    """
    print(
        f"adjust_concurrency called: "
        f"current_concurrency={current_concurrency}, "
        f"target={MAX_CONCURRENT_REQUESTS_PER_WORKER}",
        flush=True,
    )
    return MAX_CONCURRENT_REQUESTS_PER_WORKER


def handler(job):
    job_id = job.get("id", "unknown")
    job_input = job.get("input", {})

    text = job_input.get("text")
    voice_url = job_input.get("voice_url")
    output_uri = job_input.get("output_uri")

    language = job_input.get("language")
    exaggeration = job_input.get("exaggeration", 0.6)
    cfg_weight = job_input.get("cfg_weight", 0.4)

    return_download_url = job_input.get("return_download_url", True)
    signed_url_expiration_seconds = job_input.get(
        "signed_url_expiration_seconds",
        DEFAULT_SIGNED_URL_EXPIRATION_SECONDS,
    )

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

    start_time = time.time()

    print(
        f"[{job_id}] START "
        f"thread={threading.get_ident()} "
        f"time={start_time}",
        flush=True,
    )

    print(
        f"[{job_id}] waiting for GPU slot "
        f"max_concurrency={MAX_CONCURRENT_REQUESTS_PER_WORKER} "
        f"thread={threading.get_ident()} "
        f"time={time.time()}",
        flush=True,
    )

    try:
        with gpu_semaphore:
            acquired_time = time.time()

            print(
                f"[{job_id}] acquired GPU slot "
                f"wait_seconds={round(acquired_time - start_time, 2)} "
                f"thread={threading.get_ident()} "
                f"time={acquired_time}",
                flush=True,
            )

            reference_audio_path = storage_service.download_reference_audio(voice_url)

            print_gpu_debug(f"before generate job={job_id}")

            with torch.inference_mode():
                output_path, sample_rate = tts_service.generate_to_file(
                    text=text,
                    reference_audio_path=reference_audio_path,
                    exaggeration=exaggeration,
                    cfg_weight=cfg_weight,
                    language=language,
                )

            print_gpu_debug(f"after generate job={job_id}")

            size_bytes = storage_service.upload_file(output_path, output_uri)

            result = {
                "version": "v0.13-concurrency-1",
                "uri": output_uri,
                "size_bytes": size_bytes,
                "sample_rate": sample_rate,
                "max_concurrent_requests_per_worker": MAX_CONCURRENT_REQUESTS_PER_WORKER,
            }

            if return_download_url:
                result["download_url"] = storage_service.generate_signed_url(
                    output_uri,
                    expiration_seconds=signed_url_expiration_seconds,
                )

            print(
                f"[{job_id}] released GPU slot "
                f"gpu_seconds={round(time.time() - acquired_time, 2)} "
                f"total_seconds={round(time.time() - start_time, 2)}",
                flush=True,
            )

            return result

    except Exception as e:
        print(
            f"[{job_id}] ERROR error={str(e)}",
            flush=True,
        )
        return {"error": str(e)}

    finally:
        if reference_audio_path and os.path.exists(reference_audio_path):
            try:
                os.remove(reference_audio_path)
            except Exception as e:
                print(
                    f"[{job_id}] Failed to remove reference_audio_path: {e}",
                    flush=True,
                )

        if output_path and os.path.exists(output_path):
            try:
                os.remove(output_path)
            except Exception as e:
                print(
                    f"[{job_id}] Failed to remove output_path: {e}",
                    flush=True,
                )

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        print_gpu_debug(f"after cleanup job={job_id}")

        print(
            f"[{job_id}] END "
            f"thread={threading.get_ident()} "
            f"total_seconds={round(time.time() - start_time, 2)} "
            f"time={time.time()}",
            flush=True,
        )


runpod.serverless.start(
    {
        "handler": handler,
        "concurrency_modifier": adjust_concurrency,
    }
)