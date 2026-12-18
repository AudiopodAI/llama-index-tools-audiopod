from unittest.mock import MagicMock

import pytest
from audiopod.exceptions import AuthenticationError
from llama_index.core.tools.tool_spec.base import BaseToolSpec

from llama_index.tools.audiopod import AudioPodToolSpec


@pytest.fixture
def client() -> MagicMock:
    return MagicMock()


def test_class() -> None:
    names_of_base_classes = [b.__name__ for b in AudioPodToolSpec.__mro__]
    assert BaseToolSpec.__name__ in names_of_base_classes


def test_tool_list(client: MagicMock) -> None:
    tools = AudioPodToolSpec(client=client).to_tool_list()

    assert [t.metadata.name for t in tools] == [
        "transcribe_audio",
        "separate_stems",
        "remove_noise",
        "separate_speakers",
        "text_to_speech",
    ]
    stems = next(t for t in tools if t.metadata.name == "separate_stems")
    props = stems.metadata.get_parameters_dict()["properties"]
    assert props["mode"]["enum"] == ["single", "two", "four", "six", "producer", "studio", "mastering"]


def test_transcribe_from_url(client: MagicMock) -> None:
    client.transcription.transcribe.return_value = {"id": 7}
    client.transcription.get_transcript.return_value = "Hello there."

    out = AudioPodToolSpec(client=client).transcribe_audio(
        "https://example.com/a.mp3", speaker_labels=True
    )

    assert out == "Hello there."
    client.transcription.transcribe.assert_called_once_with(
        url="https://example.com/a.mp3",
        language=None,
        speaker_diarization=True,
        wait_for_completion=True,
        timeout=1800,
    )
    client.transcription.get_transcript.assert_called_once_with(7, format="txt")


def test_transcribe_from_local_file_via_tool(client: MagicMock) -> None:
    client.transcription.transcribe.return_value = {"id": 1}
    client.transcription.get_transcript.return_value = "Hola."
    tool = AudioPodToolSpec(client=client).to_tool_list(spec_functions=["transcribe_audio"])[0]

    out = tool.call(source="talk.m4a", language="es")

    assert out.content == "Hola."
    kwargs = client.transcription.transcribe.call_args.kwargs
    assert kwargs["audio_file"] == "talk.m4a"
    assert "url" not in kwargs


def test_separate_stems(client: MagicMock) -> None:
    urls = {"vocals": "https://cdn/v.wav", "instrumental": "https://cdn/i.wav"}
    client.stem_extraction.separate.return_value = {"download_urls": urls}

    out = AudioPodToolSpec(client=client, timeout=60).separate_stems("song.mp3", mode="two")

    assert out == urls
    client.stem_extraction.separate.assert_called_once_with(
        file="song.mp3", mode="two", stem=None, wait_for_completion=True, timeout=60
    )


def test_remove_noise(client: MagicMock) -> None:
    client.denoiser.denoise.return_value = {"output_url": "https://cdn/clean.wav"}

    out = AudioPodToolSpec(client=client).remove_noise("http://example.com/n.wav", quality="ultra")

    assert out == {"audio_url": "https://cdn/clean.wav"}
    client.denoiser.denoise.assert_called_once_with(
        url="http://example.com/n.wav", mode="ultra", wait_for_completion=True, timeout=1800
    )


def test_separate_speakers(client: MagicMock) -> None:
    client.speaker.extract.return_value = {
        "result": {
            "speakers": [
                {"label": "SPEAKER_00", "download_url": "https://cdn/0.wav"},
                {"label": "SPEAKER_01", "download_url": "https://cdn/1.wav"},
            ]
        }
    }

    out = AudioPodToolSpec(client=client).separate_speakers("interview.mp3", num_speakers=2)

    assert out == {"SPEAKER_00": "https://cdn/0.wav", "SPEAKER_01": "https://cdn/1.wav"}
    client.speaker.extract.assert_called_once_with(
        audio_file="interview.mp3", num_speakers=2, wait_for_completion=True, timeout=1800
    )


def test_text_to_speech_default_voice(client: MagicMock) -> None:
    client.voice.generate_speech.return_value = {"output_url": "https://cdn/s.mp3"}

    out = AudioPodToolSpec(client=client).text_to_speech("Hi.")

    assert out == {"audio_url": "https://cdn/s.mp3"}
    client.voice.generate_speech.assert_called_once_with(
        voice_id=368, text="Hi.", language="en", speed=1.0, wait_for_completion=True, timeout=1800
    )


def test_job_failure_propagates(client: MagicMock) -> None:
    client.denoiser.denoise.side_effect = Exception("Denoising failed: bad audio")
    with pytest.raises(Exception, match="bad audio"):
        AudioPodToolSpec(client=client).remove_noise("a.wav")


def test_client_built_from_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUDIOPOD_API_KEY", raising=False)
    assert AudioPodToolSpec(api_key="ap_test_key").client.api_key == "ap_test_key"


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUDIOPOD_API_KEY", raising=False)
    with pytest.raises(AuthenticationError):
        AudioPodToolSpec()
