"""One client for every LLM provider.

Ollama, OpenAI, vLLM, LM Studio, Groq, Together and most gateways expose the same
"OpenAI-compatible" chat API. By talking to that API we can switch from a free local
model to a hosted one by changing two environment variables, not code.
"""

import base64
from collections.abc import Iterator
from typing import Protocol

from openai import OpenAI

from rag.config import Settings

IMAGE_PROMPT = (
    "You are indexing this image for a search engine. Describe it so that someone could find it "
    "by asking a question. Transcribe ALL visible text, labels, numbers and table values exactly. "
    "If it is a chart, state the chart type, axes, series and the key values and trends. "
    "If it is a diagram or flowchart, list every step in order. Do not invent details."
)


class ChatModel(Protocol):
    def chat(self, messages: list[dict]) -> str: ...

    def stream(self, messages: list[dict]) -> Iterator[str]: ...


class LLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.llm_timeout_s,
            max_retries=2,  # retries with backoff on timeouts, 429 and 5xx
        )

    def chat(self, messages: list[dict]) -> str:
        resp = self.client.chat.completions.create(
            model=self.settings.llm_model,
            messages=messages,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
        )
        return resp.choices[0].message.content or ""

    def stream(self, messages: list[dict]) -> Iterator[str]:
        stream = self.client.chat.completions.create(
            model=self.settings.llm_model,
            messages=messages,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
            stream=True,
        )
        for event in stream:
            if event.choices and event.choices[0].delta.content:
                yield event.choices[0].delta.content

    def describe_image(self, image_bytes: bytes, mime: str) -> str:
        data_url = f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"
        resp = self.client.chat.completions.create(
            model=self.settings.vision_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": IMAGE_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            temperature=0.0,
            max_tokens=600,
        )
        return resp.choices[0].message.content or ""
