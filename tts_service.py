import tempfile

import numpy as np
import torch
import soundfile as sf

from chatterbox.tts_turbo import ChatterboxTurboTTS


class ChatterboxService:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Loading Chatterbox Turbo model on {self.device}...", flush=True)
        self.model = ChatterboxTurboTTS.from_pretrained(device=self.device)
        print("Chatterbox Turbo model loaded.", flush=True)

    def normalize_audio_array(self, wav):
        if isinstance(wav, torch.Tensor):
            wav = wav.detach().cpu().float().numpy()

        wav = np.asarray(wav, dtype=np.float32)
        wav = np.squeeze(wav)
        wav = np.nan_to_num(wav)
        wav = np.clip(wav, -1.0, 1.0)

        return wav

    def generate_to_file(
        self,
        text: str,
        reference_audio_path: str,
        exaggeration: float = 0.7,
        cfg_weight: float = 0.3,
        language: str | None = None,
    ):
        # Turbo is English-only for now, so we ignore language.
        # Keep exaggeration/cfg_weight in the function signature so handler.py does not need changes.

        wav = self.model.generate(
            text,
            audio_prompt_path=reference_audio_path,
        )

        sample_rate = getattr(self.model, "sr", 24000)
        wav_np = self.normalize_audio_array(wav)

        output_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        output_path = output_file.name
        output_file.close()

        sf.write(output_path, wav_np, sample_rate, format="WAV")

        return output_path, sample_rate