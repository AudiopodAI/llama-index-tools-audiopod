# AudioPod Tools for LlamaIndex

LlamaIndex tools for [AudioPod](https://go2.gg/ap-gh-home), the online audio studio and API. `AudioPodToolSpec` gives your agent five audio skills:

| Tool | What it does | Returns |
|---|---|---|
| `transcribe_audio` | Speech to text with AudioTranscribe, optional speaker labels | Transcript text |
| `separate_stems` | Split a song into vocals, drums, bass and more | A download URL per stem |
| `remove_noise` | Remove background noise, hum and hiss | A download URL |
| `separate_speakers` | One audio file per speaker | A download URL per speaker |
| `text_to_speech` | Read text aloud with an AudioPod voice | A download URL |

Every tool that reads audio takes a local file path or a URL (direct links, YouTube and SoundCloud), waits for the job to finish and returns a short result an LLM can use.

## Install

```bash
pip install llama-index-tools-audiopod
```

## Set your API key

Create a key in your [AudioPod dashboard](https://go2.gg/ap-gh-keys), then:

```bash
export AUDIOPOD_API_KEY="ap_..."
```

Or pass it in code: `AudioPodToolSpec(api_key="ap_...")`.

## Quick start

```python
from llama_index.tools.audiopod import AudioPodToolSpec

audiopod = AudioPodToolSpec()
print(audiopod.transcribe_audio("https://example.com/interview.mp3", speaker_labels=True))

tools = audiopod.to_tool_list()
```

## Use it in an agent

```python
import asyncio

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.tools.audiopod import AudioPodToolSpec

agent = FunctionAgent(
    tools=AudioPodToolSpec().to_tool_list(),
    llm=llm,  # any LlamaIndex LLM that supports function calling
)


async def main() -> None:
    response = await agent.run("Remove the vocals from ./song.mp3 and give me the links.")
    print(response)


asyncio.run(main())
```

## Options

- `timeout`: seconds each tool waits for its job (default 1800): `AudioPodToolSpec(timeout=3600)`.
- `client`: pass your own `audiopod.Client` to reuse its settings.
- `text_to_speech` uses voice `368` unless the agent passes another `voice_id`. Browse voices in the [text to speech guide](https://go2.gg/ap-li-voices).

## Pricing

The free plan includes 1,000 credits a month with no card. Paid plans start at $20 a month, or pay as you go from $5 with no subscription. See [pricing](https://go2.gg/ap-gh-pricing).

## Links

- [AudioPod docs](https://go2.gg/ap-gh-docs)
- [Python SDK](https://go2.gg/ap-gh-py-docs), which these tools are built on

## License

MIT
