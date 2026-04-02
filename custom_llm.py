# this one is needed due to conflicts in interaction of the standard LlamaIndex API vs. available engine requests format

from typing import Any

from llama_index.core.llms import (
    CustomLLM,
    CompletionResponse,
    CompletionResponseGen,
    LLMMetadata
)
from llama_index.core.llms.callbacks import llm_completion_callback

from openai_helper import chat_request

class CorporateMiniLLM(CustomLLM):
    context_window: int = 128000
    num_output: int = 512
    model_name: str = "openai.gpt-5-mini"

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=self.context_window,
            num_output=self.num_output,
            model_name=self.model_name,
        )
    
    @llm_completion_callback()
    def complete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        system_prompt = """
You are a helpful assistant that can use tools when needed.
Return text exactly in the format expected by a ReAct-style agent.
Do not add extra commentary outside the expected reasoning/action/final answer format.
""".strip()
        
        text = chat_request(system_prompt, prompt)
        return CompletionResponse(text=text)
    
    @llm_completion_callback()
    def stream_complete(self, prompt: str, **kwargs: Any) -> CompletionResponseGen:
        response_text = self.complete(prompt, **kwargs).text
        acc = ""

        for ch in response_text:
            acc += ch
            yield CompletionResponse(text=acc, delta=ch)