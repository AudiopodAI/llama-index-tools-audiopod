"""AudioPod tool spec for LlamaIndex."""

from typing import Dict, Literal, Optional, Union

from audiopod import Client
from llama_index.core.tools.tool_spec.base import BaseToolSpec

# The voice the AudioPod CLI and quickstart use when none is given.
DEFAULT_VOICE_ID = 368


def _source(source: str, file_param: str) -> Dict[str, str]:
    if source.startswith(("http://", "https://")):
        return {"url": source}
    return {file_param: source}


class AudioPodToolSpec(BaseToolSpec):
    """AudioPod tools: transcription, stem separation, noise removal,
    speaker separation and text to speech.

    Each tool waits for its AudioPod job and returns transcript text or
    download URLs.
    """

    spec_functions = [
        "transcribe_audio",
        "separate_stems",
        "remove_noise",
        "separate_speakers",
        "text_to_speech",
    ]

    def __init__(
        self,
        api_key: Optional[str] = None,
        client: Optional[Client] = None,
        timeout: int = 1800,
    ) -> None:
        """Use ``api_key``, or the AUDIOPOD_API_KEY environment variable when it is unset.

        ``timeout`` is how many seconds each tool waits for its job.
        """
        self.client = client or Client(api_key=api_key)
        self.timeout = timeout

    def transcribe_audio(
        self,
        source: str,
        language: Optional[str] = None,
        speaker_labels: bool = False,
    ) -> str:
        """Transcribe speech in an audio or video file to text with AudioPod AudioTranscribe.

        Returns the transcript as plain text.

        Args:
            source (str): Local file path, or an http(s) URL of an audio or video file (direct links, YouTube and SoundCloud work).
            language (Optional[str]): Language code such as 'en' or 'es'. Leave empty to detect it.
            speaker_labels (bool): Label who said what in the transcript.
        """
        job = self.client.transcription.transcribe(
            **_source(source, "audio_file"),
            language=language,
            speaker_diarization=speaker_labels,
            wait_for_completion=True,
            timeout=self.timeout,
        )
        return self.client.transcription.get_transcript(job["id"], format="txt")

    def separate_stems(
        self,
        source: str,
        mode: Literal["single", "two", "four", "six", "producer", "studio", "mastering"] = "four",
        stem: Optional[
            Literal["vocals", "drums", "bass", "guitar", "piano", "other", "instrumental"]
        ] = None,
    ) -> Dict[str, str]:
        """Split a song into separate stems (vocals, drums, bass, other and more) with AudioPod.

        Use it to remove vocals, make a karaoke track or isolate an instrument.
        Returns a download URL for each stem.

        Args:
            source (str): Local file path, or an http(s) URL of an audio or video file (direct links, YouTube and SoundCloud work).
            mode (str): 'two': vocals and instrumental. 'four': vocals, drums, bass, other. 'six': adds guitar and piano. 'producer' (8 stems), 'studio' (12) and 'mastering' (16) split further. 'single': one stem, set `stem`.
            stem (Optional[str]): The stem to extract when mode is 'single'.
        """
        job = self.client.stem_extraction.separate(
            **_source(source, "file"),
            mode=mode,
            stem=stem,
            wait_for_completion=True,
            timeout=self.timeout,
        )
        return job.get("download_urls") or {}

    def remove_noise(
        self,
        source: str,
        quality: Optional[Literal["balanced", "studio", "ultra"]] = None,
    ) -> Dict[str, str]:
        """Remove background noise, hum and hiss from speech or other audio with AudioPod.

        Returns a download URL for the cleaned audio.

        Args:
            source (str): Local file path, or an http(s) URL of an audio or video file (direct links, YouTube and SoundCloud work).
            quality (Optional[str]): 'balanced' is fastest, 'studio' suits podcasts and broadcast, 'ultra' keeps the most detail. Leave empty for 'studio'.
        """
        job = self.client.denoiser.denoise(
            **_source(source, "file"),
            mode=quality,
            wait_for_completion=True,
            timeout=self.timeout,
        )
        return {"audio_url": job["output_url"]}

    def separate_speakers(
        self,
        source: str,
        num_speakers: Optional[int] = None,
    ) -> Dict[str, str]:
        """Split a conversation, interview or podcast into one audio file per speaker with AudioPod.

        Returns a download URL for each speaker.

        Args:
            source (str): Local file path, or an http(s) URL of an audio or video file (direct links, YouTube and SoundCloud work).
            num_speakers (Optional[int]): How many people speak, if known. Leave empty to detect it.
        """
        job = self.client.speaker.extract(
            **_source(source, "audio_file"),
            num_speakers=num_speakers,
            wait_for_completion=True,
            timeout=self.timeout,
        )
        return {s["label"]: s["download_url"] for s in job["result"]["speakers"]}

    def text_to_speech(
        self,
        text: str,
        voice_id: Union[int, str] = DEFAULT_VOICE_ID,
        language: Optional[str] = "en",
        speed: float = 1.0,
    ) -> Dict[str, str]:
        """Turn text into natural speech with an AudioPod voice.

        Returns a download URL for the MP3.

        Args:
            text (str): The text to read aloud.
            voice_id (Union[int, str]): AudioPod voice id. Keep the default unless the user names a voice id.
            language (Optional[str]): Language code of the text, such as 'en' or 'fr'.
            speed (float): Speaking speed from 0.25 to 4.0.
        """
        job = self.client.voice.generate_speech(
            voice_id=voice_id,
            text=text,
            language=language,
            speed=speed,
            wait_for_completion=True,
            timeout=self.timeout,
        )
        return {"audio_url": job["output_url"]}
