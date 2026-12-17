"""
Claude/Anthropic LLM provider implementation.
"""

import os
from typing import Optional
from llm_log_analyzer.environment import PROVIDER_API_KEYS
from .base import LLMProvider, MAX_OUTPUT_TOKENS
from .types import LLMProviderType

class ClaudeProvider(LLMProvider):
    """Claude/Anthropic LLM provider implementation."""
    
    def __init__(self, api_key: Optional[str] = None, **kwargs):
        super().__init__(api_key or PROVIDER_API_KEYS[LLMProviderType.CLAUDE.value], **kwargs)
        # A gateway in front of the API (ANTHROPIC_BASE_URL) may take only a Bearer token. The SDK
        # ignores ANTHROPIC_AUTH_TOKEN once it is handed an api_key, so pass the token explicitly.
        auth_token = os.getenv("ANTHROPIC_AUTH_TOKEN")
        try:
            from anthropic import Anthropic
            if auth_token:
                self.client = Anthropic(auth_token=auth_token)
            elif self.api_key:
                self.client = Anthropic(api_key=self.api_key)
            else:
                raise Exception("Claude API key (ANTHROPIC_API_KEY) or auth token (ANTHROPIC_AUTH_TOKEN) is required")
        except ImportError:
            raise ImportError("anthropic package is required for Claude provider. Install requirements with: pip install -r requirements.txt")
    
    def get_default_chunk_model(self) -> str:
        return "claude-haiku-4-5"
    
    def get_default_aggregation_model(self) -> str:
        return "claude-sonnet-5"
    
    def get_default_tokenizer_encoding_name(self) -> str:
        return "cl100k_base"
    
    def _make_api_request(self, model: str, prompt: str) -> str:
        """Make request to Claude API."""
        messages = [
            {"role": "user", "content": prompt}
        ]
        
        response = self.client.messages.create(
            model=model,
            max_tokens=MAX_OUTPUT_TOKENS,
            # No temperature: the SDK (>= 1.0) and Claude 5 models reject sampling parameters.
            messages=messages
        )
        usage = getattr(response, "usage", None)
        if usage is not None:
            self._record_usage(model, input_tokens=getattr(usage, "input_tokens", 0),
                               output_tokens=getattr(usage, "output_tokens", 0),
                               cache_read_input_tokens=getattr(usage, "cache_read_input_tokens", 0),
                               cache_creation_input_tokens=getattr(usage, "cache_creation_input_tokens", 0))
        # Models may put a thinking block before the answer; the answer is the text blocks.
        return "".join(block.text for block in response.content if block.type == "text")
