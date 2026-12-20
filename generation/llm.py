from dataclasses import dataclass
import os
from typing import Protocol

import requests


class LLMClient(Protocol):
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        ...


class LLMError(RuntimeError):
    """Raised when an LLM request fails."""


@dataclass
class OllamaLLM:
    model_name: str = "llama3"
    base_url: str = "http://localhost:11434"
    timeout_seconds: int = 180

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model_name,
                    "system": system_prompt,
                    "prompt": user_prompt,
                    "stream": False,
                    "keep_alive": "10m",
                    "options": {
                        "temperature": 0.0,
                        "num_predict": 512,
                    },
                },
                timeout=self.timeout_seconds,
            )
        except requests.RequestException as error:
            raise LLMError(
                "Could not connect to Ollama at "
                f"{self.base_url}. Make sure Ollama is running."
            ) from error

        if not response.ok:
            raise LLMError(
                f"Ollama request failed with status "
                f"{response.status_code}: {response.text[:500]}"
            )

        result = response.json()
        answer = result.get("response", "").strip()

        if not answer:
            raise LLMError("Ollama returned an empty response")

        return answer


@dataclass
class OpenAICompatibleLLM:
    model_name: str
    api_key: str
    base_url: str = "https://api.openai.com/v1/chat/completions"
    timeout_seconds: int = 180

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        try:
            response = requests.post(
                self.base_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model_name,
                    "temperature": 0.0,
                    "messages": [
                        {
                            "role": "system",
                            "content": system_prompt,
                        },
                        {
                            "role": "user",
                            "content": user_prompt,
                        },
                    ],
                },
                timeout=self.timeout_seconds,
            )
        except requests.RequestException as error:
            raise LLMError(
                "Could not connect to the hosted language model."
            ) from error

        if not response.ok:
            raise LLMError(
                f"Hosted LLM request failed with status "
                f"{response.status_code}: {response.text[:500]}"
            )

        result = response.json()

        try:
            answer = result["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, AttributeError) as error:
            raise LLMError(
                "Hosted LLM returned an unexpected response format"
            ) from error

        if not answer:
            raise LLMError("Hosted LLM returned an empty response")

        return answer


def build_llm(provider: str = "ollama") -> LLMClient:
    """Create an LLM client without changing answer-generation code."""

    if provider == "ollama":
        return OllamaLLM(
            model_name=os.getenv("OLLAMA_MODEL", "llama3")
        )

    if provider == "hosted":
        api_key = os.getenv("LLM_API_KEY")

        if not api_key:
            raise LLMError(
                "Set the LLM_API_KEY environment variable "
                "before using the hosted provider"
            )

        return OpenAICompatibleLLM(
            model_name=os.getenv("LLM_MODEL", "hosted-model"),
            api_key=api_key,
            base_url=os.getenv(
                "LLM_BASE_URL",
                "https://api.openai.com/v1/chat/completions",
            ),
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")
