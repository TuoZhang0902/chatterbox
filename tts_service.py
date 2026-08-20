import re
import tempfile
import time

import numpy as np
import soundfile as sf
import torch
from chatterbox.tts_turbo import ChatterboxTurboTTS


class ChatterboxService:
    def __init__(self) -> None:
        started_at = time.perf_counter()

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print(
            f"[startup] Loading Chatterbox Turbo "
            f"on {self.device} from local cache...",
            flush=True,
        )

        self.model = ChatterboxTurboTTS.from_pretrained(
            device=self.device
        )

        if self.device == "cuda":
            torch.cuda.synchronize()

        print(
            f"[startup] Chatterbox Turbo loaded in "
            f"{time.perf_counter() - started_at:.2f}s",
            flush=True,
        )

    @staticmethod
    def normalize_audio_array(wav) -> np.ndarray:
        if isinstance(wav, torch.Tensor):
            wav = (
                wav.detach()
                .cpu()
                .float()
                .numpy()
            )

        wav = np.asarray(
            wav,
            dtype=np.float32,
        )

        wav = np.squeeze(wav)
        wav = np.nan_to_num(wav)

        return np.clip(
            wav,
            -1.0,
            1.0,
        )


    @staticmethod
    def split_text(
        text: str,
        max_chars: int = 250,
    ) -> list[str]:
        """
        Split long text into smaller chunks.
        Keep each chunk within Chatterbox stable generation range.
        """

        sentences = [
            s.strip()
            for s in re.split(
                r"(?<=[.!?])\s+",
                text.strip(),
            )
            if s.strip()
        ]

        chunks = []
        current = ""

        for sentence in sentences:
            candidate = (
                current + " " + sentence
            ).strip()

            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)

                current = sentence

        if current:
            chunks.append(current)

        return chunks


    @staticmethod
    def estimate_word_timestamps(
        text: str,
        duration: float,
        offset: float = 0.0,
    ) -> list[dict]:

        words = re.findall(
            r"\b[\w’'-]+\b",
            text,
            flags=re.UNICODE,
        )

        if not words or duration <= 0:
            return []

        weights = [
            max(1.0, len(word) ** 0.65)
            for word in words
        ]

        total_weight = sum(weights)

        timestamps = []

        current_time = 0.0

        for index, (word, weight) in enumerate(
            zip(words, weights)
        ):
            word_duration = (
                duration * weight / total_weight
            )

            end_time = (
                duration
                if index == len(words) - 1
                else current_time + word_duration
            )

            timestamps.append(
                {
                    "word": word,
                    "start": round(
                        current_time + offset,
                        3,
                    ),
                    "end": round(
                        end_time + offset,
                        3,
                    ),
                }
            )

            current_time = end_time

        return timestamps


    @staticmethod
    def estimate_sentence_timestamps(
        text: str,
        duration: float,
        offset: float = 0.0,
    ) -> list[dict]:

        sentences = [
            sentence.strip()
            for sentence in re.split(
                r"(?<=[.!?。！？])\s+",
                text.strip(),
            )
            if sentence.strip()
        ]

        if not sentences or duration <= 0:
            return []

        weights = []

        for sentence in sentences:
            words = re.findall(
                r"\b[\w’'-]+\b",
                sentence,
                flags=re.UNICODE,
            )

            weight = sum(
                max(1.0, len(word) ** 0.65)
                for word in words
            )

            weights.append(
                max(1.0, weight)
            )

        total_weight = sum(weights)

        timestamps = []

        current_time = 0.0

        for index, (
            sentence,
            weight,
        ) in enumerate(zip(sentences, weights)):

            sentence_duration = (
                duration * weight / total_weight
            )

            end_time = (
                duration
                if index == len(sentences)-1
                else current_time + sentence_duration
            )

            timestamps.append(
                {
                    "sentence": sentence,
                    "start": round(
                        current_time + offset,
                        3,
                    ),
                    "end": round(
                        end_time + offset,
                        3,
                    ),
                }
            )

            current_time = end_time

        return timestamps


    def generate_to_file(
        self,
        text: str,
        reference_audio_path: str,
        exaggeration: float = 0.6,
        cfg_weight: float = 0.4,
        language: str | None = None,
    ) -> tuple[str, int, float, list[dict], list[dict]]:

        _ = exaggeration, cfg_weight, language


        chunks = self.split_text(
            text,
            max_chars=250,
        )

        print(
            f"[tts] split into {len(chunks)} chunks",
            flush=True,
        )


        sample_rate = int(
            getattr(
                self.model,
                "sr",
                24000,
            )
        )


        all_audio = []

        all_word_timestamps = []
        all_sentence_timestamps = []

        offset = 0.0


        for index, chunk in enumerate(chunks):

            print(
                f"[tts] generating chunk "
                f"{index + 1}/{len(chunks)}",
                flush=True,
            )


            wav = self.model.generate(
                chunk,
                audio_prompt_path=reference_audio_path,
            )


            wav_np = self.normalize_audio_array(
                wav
            )


            chunk_duration = (
                len(wav_np) / sample_rate
            )


            all_audio.append(
                wav_np
            )


            all_word_timestamps.extend(
                self.estimate_word_timestamps(
                    chunk,
                    chunk_duration,
                    offset,
                )
            )


            all_sentence_timestamps.extend(
                self.estimate_sentence_timestamps(
                    chunk,
                    chunk_duration,
                    offset,
                )
            )


            offset += chunk_duration


        # merge chunks
        final_audio = np.concatenate(
            all_audio
        )


        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".wav",
        ) as output_file:

            output_path = output_file.name


        sf.write(
            output_path,
            final_audio,
            sample_rate,
            format="WAV",
        )


        duration = (
            len(final_audio)
            / sample_rate
        )


        return (
            output_path,
            sample_rate,
            duration,
            all_word_timestamps,
            all_sentence_timestamps,
        )
    