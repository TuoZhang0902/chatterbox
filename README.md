# RunPod Serverless Chatterbox TTS

A GPU-backed text-to-speech service built with **Chatterbox Turbo**, **RunPod Serverless**, and **Google Cloud Storage**.

The worker:

1. Receives text, a reference voice file, and an output path.
2. Downloads the reference audio from GCS or an HTTP URL.
3. Generates speech with Chatterbox Turbo.
4. Uploads the generated WAV file to GCS.
5. Optionally returns a temporary signed download URL.

## Project Structure

```text
.
├── config.py
├── Dockerfile
├── gcs_utils.py
├── handler.py
├── requirements.txt
├── test_input.json
└── tts_service.py
```

## Requirements

Before deployment, prepare:

- A RunPod account
- A Docker Hub or GitHub Container Registry account
- A Google Cloud project
- A Google Cloud Storage bucket
- A Google Cloud service account with access to the bucket
- Docker installed locally

## 1. Clone the Repository

```bash
git clone https://github.com/CoCoBun-AI/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

Replace `YOUR_REPOSITORY` with the actual repository name.

## 2. Check the Filenames

Make sure the files use these exact names:

```text
config.py
Dockerfile
gcs_utils.py
handler.py
requirements.txt
test_input.json
tts_service.py
```

Do not keep downloaded filenames such as:

```text
handler(17).py
Dockerfile(10)
requirements(12).txt
```

## 3. Configure Google Cloud Storage

Create a GCS bucket for reference voices and generated audio.

Example paths:

```text
gs://your-bucket/reference/voice.wav
gs://your-bucket/generated/output.wav
```

Create a Google Cloud service account with permission to:

- Read reference audio files
- Upload generated audio files
- Generate signed download URLs

Download the service account JSON key.

Do not upload this JSON file to GitHub.

The worker expects the full JSON content in the following environment variable:

```text
GOOGLE_APPLICATION_CREDENTIALS_JSON
```

## 4. Build the Docker Image

Build the image locally:

```bash
docker build -t YOUR_REGISTRY/runpod-chatterbox-tts:latest .
```

Example using Docker Hub:

```bash
docker build -t your-dockerhub-user/runpod-chatterbox-tts:latest .
```

## 5. Log In to the Registry

```bash
docker login
```

## 6. Push the Docker Image

```bash
docker push YOUR_REGISTRY/runpod-chatterbox-tts:latest
```

Example:

```bash
docker push your-dockerhub-user/runpod-chatterbox-tts:latest
```

## 7. Deploy on RunPod Serverless

Go to RunPod and create a new Serverless endpoint.

Use the Docker image:

```text
YOUR_REGISTRY/runpod-chatterbox-tts:latest
```

Select a CUDA-compatible GPU worker.

Add the following environment variable or secret:

```text
GOOGLE_APPLICATION_CREDENTIALS_JSON
```

Paste the complete service account JSON as the value.

Recommended environment variables:

| Variable | Default | Description |
|---|---:|---|
| `TTS_LANGUAGE` | `en` | TTS language |
| `TTS_EXAGGERATION` | `0.6` | Voice exaggeration setting |
| `TTS_CFG_WEIGHT` | `0.4` | CFG weight |
| `SIGNED_URL_EXPIRATION_SECONDS` | `3600` | Signed URL lifetime |
| `MAX_CONCURRENT_REQUESTS_PER_WORKER` | `1` | Requests processed by one worker |
| `ENABLE_GPU_DEBUG` | `false` | Enable CUDA debug output |
| `CLEAR_CUDA_CACHE_AFTER_REQUEST` | `false` | Clear CUDA cache after each request |

For the current implementation, use:

```text
MAX_CONCURRENT_REQUESTS_PER_WORKER=1
```

## 8. Request Format

The worker requires:

- `text`
- `voice_url`
- `output_uri`

Example request:

```json
{
  "input": {
    "text": "Hello, this is a bedtime story about a little rabbit who found a glowing star in the forest.",
    "voice_url": "gs://your-bucket/reference/voice.wav",
    "output_uri": "gs://your-bucket/generated/rabbit-story.wav",
    "return_download_url": true
  }
}
```

Supported `voice_url` formats:

```text
gs://...
http://...
https://...
```

The `output_uri` must use:

```text
gs://...
```

## 9. Test the RunPod Endpoint

Replace:

- `YOUR_ENDPOINT_ID`
- `YOUR_RUNPOD_API_KEY`
- GCS bucket paths

```bash
curl -X POST \
  "https://api.runpod.ai/v2/YOUR_ENDPOINT_ID/runsync" \
  -H "Authorization: Bearer YOUR_RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "input": {
      "text": "Hello from Chatterbox Turbo.",
      "voice_url": "gs://your-bucket/reference/voice.wav",
      "output_uri": "gs://your-bucket/generated/test-output.wav",
      "return_download_url": true
    }
  }'
```

## 10. Example Response

```json
{
  "uri": "gs://your-bucket/generated/test-output.wav",
  "size_bytes": 245812,
  "sample_rate": 24000,
  "download_url": "https://storage.googleapis.com/..."
}
```

The exact file size and sample rate may vary.

## Example Errors

Missing field:

```json
{
  "error": "Missing required field: voice_url"
}
```

Invalid output path:

```json
{
  "error": "output_uri must start with gs://"
}
```

Runtime error:

```json
{
  "error": "error message"
}
```

## Security

Never commit the following files:

```text
.env
service-account.json
credentials.json
API keys
RunPod secrets
```

Recommended `.gitignore`:

```gitignore
__pycache__/
*.py[cod]

.venv/
venv/

.env
.env.*

service-account*.json
credentials*.json

.DS_Store
.vscode/
.idea/
```

## Notes

- The Docker image downloads the model during the build process.
- The service generates WAV audio files.
- Temporary files are removed after each request.
- CUDA cache is preserved by default for better repeated-request performance.
- Signed URLs are returned when `return_download_url` is set to `true`.
