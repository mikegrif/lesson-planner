"""Custom LCEL Runnables for Agent Pipelines.

Provides reusable runnable components for handling:
- JSON parsing and Pydantic model conversion
- File caching and persistence
- Progress/status updates
- Output extraction from agent responses
"""

from langchain_core.runnables import (
    Runnable,
    RunnableConfig,
    RunnableBranch,
    RunnablePassthrough,
)
from langchain_core.output_parsers import BaseOutputParser
from shared.parser import extract_json_from_text
from shared.formatter import pydantic2md
from shared.util import save_to_file
import os
import logging
from typing import Any, Callable, Dict, Optional, Type, TypeVar
from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class PydanticJsonParser(BaseOutputParser[T]):
    """Parse JSON strings and convert to Pydantic models.

    Handles both direct Pydantic objects and JSON strings embedded in responses.
    """

    pydantic_object: Type[T]

    def parse(self, text: str) -> T:
        """Parse text to Pydantic model."""
        if isinstance(text, self.pydantic_object):
            return text

        try:
            # Try to extract JSON from text (handles agent responses)
            json_data = extract_json_from_text(text)
            return self.pydantic_object(**json_data)
        except Exception as e:
            logger.error(f"Failed to parse {self.pydantic_object.__name__}: {e}")
            raise


class ExtractAndFormatOutput(Runnable):
    """Extract structured output and convert to markdown.

    Converts Pydantic models to markdown format while preserving the model
    in the output for further processing.
    """

    def __init__(self, output_key: str, converter: Optional[Callable] = None):
        """Initialize with the key to extract from response dict.

        Args:
            output_key: Key in response dict containing structured output
                       (e.g., 'structured_response')
            converter: Optional callable applied to the structured object to
                       produce a markdown string.  When omitted, ``pydantic2md``
                       is used as the default formatter.
        """
        self.output_key = output_key
        self.converter = converter

    def invoke(
        self, input: Dict[str, Any], config: Optional[RunnableConfig] = None
    ) -> Dict[str, Any]:
        """Extract and format output.

        Handles multiple shapes of agent responses:
        - Pydantic BaseModel returned directly
        - dict containing structured output under several possible keys
        - response wrapped under 'structured_response' or 'output'
        """
        logger.info(f"ExtractAndFormatOutput: Input keys = {list(input.keys())}")

        # Try to read the agent response from several locations.
        # Priority: explicit "response" key → "structured_response" key →
        # last message in "messages" list (agents that return {"messages": [...]}).
        if "response" in input:
            response = input["response"]
        elif "structured_response" in input:
            response = input["structured_response"]
        elif "messages" in input:
            msgs = input["messages"]
            response = msgs[-1] if msgs else None
        else:
            response = None

        # Determine structured payload robustly
        structured = None

        from pydantic import BaseModel as _BaseModel
        from langchain_core.messages import BaseMessage as _BaseMessage

        if isinstance(response, _BaseModel):
            # If the Pydantic model itself contains the named field, use it; else use the whole model
            if hasattr(response, self.output_key):
                structured = getattr(response, self.output_key)
            else:
                structured = response

        elif isinstance(response, _BaseMessage):
            # Unstructured agent (output_format=None) returned an AIMessage directly.
            structured = response

        elif isinstance(response, dict):
            structured = (
                response.get(self.output_key)
                or response.get("structured_response")
                or response.get("output")
                # No fallback to `response` — avoids serialising the entire input dict.
            )

        else:
            # Fallback to any direct key on the input dict
            structured = input.get(self.output_key)

        if structured is None:
            logger.warning(
                f"No {self.output_key} found in response. Available keys: {list(input.keys())}"
            )
            logger.debug(f"Full input: {input}")
            return input

        # Convert to markdown -------------------------------------------------
        # BaseMessage (AIMessage from unstructured agents): extract text only.
        if isinstance(structured, _BaseMessage):
            content = structured.content
            if isinstance(content, list):
                # Anthropic-style multi-block content (text + tool_use/tool_result).
                # Keep only 'text' blocks; discard web-search calls and result blobs.
                text_parts = []
                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            text_parts.append(block.get("text", ""))
                    elif getattr(block, "type", "") == "text":
                        text_parts.append(getattr(block, "text", ""))
                markdown = "\n".join(filter(None, text_parts))
            else:
                markdown = str(content) if content else ""
        elif isinstance(structured, str):
            markdown = structured
        elif self.converter:
            markdown = self.converter(structured)
        else:
            markdown = pydantic2md(structured)

        # Return enriched dict - PRESERVE all original keys including _pipeline
        result = {
            **input,
            f"{self.output_key}_instance": structured,
            f"{self.output_key}_markdown": markdown,
        }
        logger.info(f"ExtractAndFormatOutput: Output keys = {list(result.keys())}")
        return result

    async def ainvoke(
        self, input: Dict[str, Any], config: Optional[RunnableConfig] = None
    ) -> Dict[str, Any]:
        """Async version."""
        return self.invoke(input, config)


class SaveAndYieldOutput(Runnable):
    """Save outputs to files and prepare for streaming.

    Persists outputs to disk and yields them for progress tracking.
    """

    def __init__(
        self, file_mappings: Dict[str, str], default_model: Optional[str] = "openai"
    ):
        """Initialize with file mappings.

        Args:
            file_mappings: Dict mapping output_key to file_path pattern
                          e.g., {'analysis_notes': 'output/notes/analysis_notes-{model}.md'}
            default_model: Model name to use if not present in input dict.
        """
        self.file_mappings = file_mappings
        # fallback value when 'model' is absent from chain input
        self.default_model = default_model

    def invoke(
        self, input: Dict[str, Any], config: Optional[RunnableConfig] = None
    ) -> Dict[str, Any]:
        """Save files and update input."""
        logger.info(f"SaveAndYieldOutput: Input keys = {list(input.keys())}")

        model = input.get("model")
        if not model:
            model = self.default_model

        for key, file_pattern in self.file_mappings.items():
            markdown_key = f"{key}_markdown"
            if markdown_key in input:
                file_path = file_pattern.format(model=model)
                # Ensure directory exists
                os.makedirs(os.path.dirname(file_path), exist_ok=True)
                save_to_file(file_path, input[markdown_key])
                logger.info(f"Saved {key} to {file_path}")

        return input

    async def ainvoke(
        self, input: Dict[str, Any], config: Optional[RunnableConfig] = None
    ) -> Dict[str, Any]:
        """Async version."""
        return self.invoke(input, config)


class CacheChecker(Runnable):
    """Check cache before processing.

    Skips expensive agent calls if results already exist.
    """

    def __init__(self, cache_keys: Dict[str, str]):
        """Initialize with cache key mappings.

        Args:
            cache_keys: Dict mapping output_key to attribute name in pipeline
                       e.g., {'analysis_notes': 'analysis_notes'}
        """
        self.cache_keys = cache_keys

    def invoke(
        self, input: Dict[str, Any], config: Optional[RunnableConfig] = None
    ) -> Dict[str, Any]:
        """Check for cached results."""
        pipeline = input.get("_pipeline")
        use_cache = input.get("use_cache", True)

        if not pipeline or not use_cache:
            return input

        # Check each cache key
        for output_key, attr_name in self.cache_keys.items():
            cached_value = getattr(pipeline, attr_name, None)
            if cached_value:
                input[f"{output_key}_cached"] = True
                input[f"{output_key}_markdown"] = cached_value
                logger.info(f"Using cached {attr_name}")
            else:
                input[f"{output_key}_cached"] = False

        return input

    async def ainvoke(
        self, input: Dict[str, Any], config: Optional[RunnableConfig] = None
    ) -> Dict[str, Any]:
        """Async version."""
        return self.invoke(input, config)


class ContextPreservingChain(Runnable):
    """Wraps a runnable and merges its output back with the original input."""

    def __init__(self, inner: Runnable):
        self.inner = inner

    def invoke(
        self, input: Dict[str, Any], config: Optional[RunnableConfig] = None
    ) -> Dict[str, Any]:
        from langchain_core.messages import BaseMessage

        result = self.inner.invoke(input, config)
        if isinstance(result, dict):
            return {**input, **result}
        # Unstructured agents (output_format=None) return an AIMessage directly.
        # Place it under "response" so ExtractAndFormatOutput can locate it.
        if isinstance(result, BaseMessage):
            return {**input, "response": result}
        return input

    async def ainvoke(
        self, input: Dict[str, Any], config: Optional[RunnableConfig] = None
    ) -> Dict[str, Any]:
        from langchain_core.messages import BaseMessage

        result = await self.inner.ainvoke(input, config)
        if isinstance(result, dict):
            return {**input, **result}
        if isinstance(result, BaseMessage):
            return {**input, "response": result}
        return input


class UpdatePipelineState(Runnable):
    """Update pipeline state with processed outputs.

    Syncs runnable outputs back to the CareerPipeline object.
    """

    def __init__(self, state_mappings: Dict[str, str]):
        """Initialize with state mappings.

        Args:
            state_mappings: Dict mapping output_key to pipeline attribute name
                           e.g., {'analysis_notes': 'analysis_notes'}
        """
        self.state_mappings = state_mappings

    def invoke(
        self, input: Dict[str, Any], config: Optional[RunnableConfig] = None
    ) -> Dict[str, Any]:
        """Update pipeline state."""
        pipeline = input.get("_pipeline")
        if not pipeline:
            return input

        for output_key, attr_name in self.state_mappings.items():
            markdown_key = f"{output_key}_markdown"
            instance_key = f"{output_key}_instance"

            if markdown_key in input:
                setattr(pipeline, attr_name, input[markdown_key])

            # Store raw instance for nested access
            if instance_key in input:
                setattr(pipeline, f"{attr_name}_instance", input[instance_key])

        return input

    async def ainvoke(
        self, input: Dict[str, Any], config: Optional[RunnableConfig] = None
    ) -> Dict[str, Any]:
        """Async version."""
        return self.invoke(input, config)


class AgentChainBuilder:
    """Build complete agent processing chains with LCEL.

    Encapsulates the common pattern used across pipeline projects:
    CacheChecker -> [cached|agent] -> ExtractAndFormat -> Save -> UpdateState.
    """

    @staticmethod
    def build_agent_chain(
        attr_name: str,
        prompt: Runnable,
        agent: Runnable,
        output_key: str,
        file_pattern: str,
        default_model: str = "openai",
        converter: Optional[Callable] = None,
    ) -> Runnable:
        """Build a standardized agent chain with integrated caching.

        Constructs the canonical pipeline pattern:
        ``CacheChecker | RunnableBranch(cached → passthrough, miss → agent) |
        SaveAndYieldOutput | UpdatePipelineState``

        Args:
            attr_name: Pipeline attribute name checked for a cached value
                       (e.g. ``'analysis_notes'``).
            prompt: Prompt template runnable.
            agent: LLM agent runnable.
            output_key: Key used to carry the output through the chain
                        (e.g. ``'analysis_notes'``).
            file_pattern: File-path template to persist results,
                          must contain ``{model}`` placeholder
                          (e.g. ``'output/notes/analysis_notes-{model}.md'``).
            default_model: Fallback model name when ``'model'`` is absent from
                           the chain input dict.

        Returns:
            A complete runnable chain ready to be invoked with a dict
            containing at least ``{'_pipeline': ..., 'use_cache': ..., 'model': ...}``.
        """
        return (
            CacheChecker({output_key: attr_name})
            | RunnableBranch(
                (lambda x: x.get(f"{output_key}_cached"), RunnablePassthrough()),
                (
                    ContextPreservingChain(prompt | agent)
                    | ExtractAndFormatOutput(output_key, converter=converter)
                ),
            )
            | SaveAndYieldOutput(
                {output_key: file_pattern}, default_model=default_model
            )
            | UpdatePipelineState({output_key: attr_name})
        )
