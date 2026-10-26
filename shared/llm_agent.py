"""LLM model initialization and agent creation helpers."""

import logging
import os
import re
from enum import Enum
from typing import List, Optional

from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from langchain.messages import SystemMessage
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_openrouter import ChatOpenRouter
from langchain_core.tools import BaseTool
from pydantic import BaseModel

# Load API keys from environment variables
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

logger = logging.getLogger(__name__)


def _load_model_names() -> dict[str, str]:
    """Load provider/model mappings from the project property files."""
    models: dict[str, str] = {}
    property_paths = [
        os.path.join(os.path.dirname(__file__), "models.properties"),
    ]

    for properties_file in property_paths:
        if not os.path.exists(properties_file):
            continue

        try:
            with open(properties_file, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" in line:
                        key, value = line.split("=", 1)
                        models[key.strip()] = value.strip()
            logger.info("Loaded %s model entries from %s", len(models), properties_file)
            return models
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.error(
                "Error loading model properties from %s: %s", properties_file, exc
            )

    logger.warning(
        "No model.properties file found in %s; using built-in defaults.",
        os.path.dirname(__file__),
    )
    return {}


MODEL_NAMES: dict[str, str] = _load_model_names()


# Configuration constants for LLM initialization
MAX_TOKENS = 20480
MAX_RESULTS = 10
MAX_RETRIES = 3
TIMEOUT = 180
OPENROUTER_TIMEOUT = 120
DEFAULT_MODEL = MODEL_NAMES.get("openai", "gpt-5-mini")


class MODEL(str, Enum):
    """Enumeration of supported language model providers.

    Attributes:
        GEMINI: Google's Generative AI model identifier.
        ANTHROPIC: Anthropic's Claude model identifier.
        OPENAI: OpenAI's GPT model identifier.
    """

    GEMINI = "gemini"
    ANTHROPIC = "claude"
    OPENAI = "gpt"
    GEMMA = "gemma"
    QWEN = "qwen"
    NVIDIA = "nemotron"
    META = "llama"
    DEEPSEEK = "deepseek"
    MISTRAL = "mistral"


def get_model_type(model_name: str) -> MODEL | None:
    """Identify provider family from a model identifier."""
    lowered = (model_name or "").lower()
    for model in MODEL:
        if model.value in lowered:
            return model
    return None


def _provider_key_from_model_name(model_name: str) -> Optional[str]:
    """Infer model.properties provider key from model identifier."""
    provider = get_model_type(model_name)
    provider_key_map = {
        MODEL.GEMINI: "gemini",
        MODEL.ANTHROPIC: "anthropic",
        MODEL.OPENAI: "openai",
        MODEL.GEMMA: "google",
        MODEL.QWEN: "qwen",
        MODEL.NVIDIA: "nvidia",
        MODEL.META: "meta-llama",
        MODEL.DEEPSEEK: "deepseek",
        MODEL.MISTRAL: "mistralai",
    }
    return provider_key_map.get(provider)


def resolve_model_name(model_name: str, agent_key: Optional[str] = None) -> str:
    """Resolve model with optional per-agent override from model.properties."""
    if not model_name:
        return model_name

    provider_key = _provider_key_from_model_name(model_name)
    candidate_keys: list[str] = []

    if agent_key and provider_key:
        candidate_keys.extend(
            [f"{provider_key}.{agent_key}", f"{provider_key}:{agent_key}"]
        )

    if model_name in MODEL_NAMES:
        candidate_keys.append(model_name)

    seen: set[str] = set()
    for key in candidate_keys:
        if key in seen:
            continue
        seen.add(key)
        resolved = MODEL_NAMES.get(key, "").strip()
        if resolved:
            logger.info(
                "Resolved model override: requested='%s', agent='%s', key='%s', model='%s'",
                model_name,
                agent_key,
                key,
                resolved,
            )
            return resolved

    return model_name


def init_model(provider_name: str, tool_list: Optional[List[BaseTool]] = None):
    """Initialize a language model instance based on the model name.

    Creates and configures an LLM client from the appropriate provider
    (Gemini, Anthropic, or OpenAI) with consistent timeout and retry settings.
    Defaults to OpenAI if the model type cannot be determined.

    Args:
        provider_name: Name of the provider to initialize (must contain provider identifier).

    Returns:
        Initialized language model instance (ChatGoogleGenerativeAI, ChatAnthropic,
        ChatOpenAI, or default ChatOpenAI).
    """
    logger.debug(f"initializing {provider_name} model...")
    model_type = get_model_type(provider_name)
    llm = None
    tools = load_tools(["google-serper"])

    if model_type == MODEL.GEMINI:
        llm = ChatGoogleGenerativeAI(
            model=provider_name,
            api_key=GEMINI_API_KEY,
            timeout=TIMEOUT,
            max_retries=MAX_RETRIES,
            temperature=0.1,
        )

    elif model_type == MODEL.ANTHROPIC:
        llm = ChatAnthropic(
            model=provider_name,
            # thinking={"type": "between_tools"},
            timeout=TIMEOUT,
            max_tokens=MAX_TOKENS,
            max_retries=MAX_RETRIES,
            betas=["structured-outputs-2025-11-13", "web-search-2025-03-05"],
        )
        tools = [{"type": "web_search_20250305", "name": "web_search"}]

    elif model_type == MODEL.OPENAI:
        llm = ChatOpenAI(
            model=provider_name,
            use_responses_api=True,
            reasoning_effort="medium",
            tools={"type": "web_search"},
            timeout=TIMEOUT,
            max_retries=MAX_RETRIES,
            temperature=0.1,
        )
        # reset external tools for OpenAI model
        tools = None
    elif model_type in (
        MODEL.GEMMA,
        MODEL.QWEN,
        MODEL.NVIDIA,
        MODEL.META,
        MODEL.DEEPSEEK,
        MODEL.MISTRAL,
    ):
        if not OPENROUTER_API_KEY:
            raise ValueError(
                "OPENROUTER_API_KEY is required for models served via OpenRouter."
            )

        openrouter_prefix_map = {
            MODEL.GEMMA: "google",
            MODEL.QWEN: "qwen",
            MODEL.NVIDIA: "nvidia",
            MODEL.META: "meta-llama",
            MODEL.DEEPSEEK: "deepseek",
            MODEL.MISTRAL: "mistralai",
        }
        provider_prefix = openrouter_prefix_map[model_type]
        llm = ChatOpenRouter(
            model=f"{provider_prefix}/{provider_name}",
            timeout=OPENROUTER_TIMEOUT,
            max_retries=MAX_RETRIES,
            temperature=0.1,
        )

    else:
        # Fallback to default OpenAI model if type cannot be determined
        logger.warning(
            "Could not determine model type from name '%s'. Defaulting to OpenAI model '%s'.",
            provider_name,
            DEFAULT_MODEL,
        )
        llm = ChatOpenAI(
            model=DEFAULT_MODEL,
            timeout=TIMEOUT,
            max_retries=MAX_RETRIES,
            temperature=0.1,
        )
    if tool_list is None:
        final_tools = tools
    elif len(tool_list) == 0:
        final_tools = []
    else:
        final_tools = tools + tool_list
    return llm, final_tools


def create_llm_agent(
    provider_name: str,
    sys_msg: SystemMessage,
    agent_name: Optional[str] = None,
    tools: Optional[List[BaseTool]] = None,
    output_format: Optional[BaseModel] = None,
):
    model, tools = init_model(
        provider_name, tools
    )  # Initialize the model and load any necessary tools

    # OpenAI (and other providers) require the agent name to match ^[^\s<|\\/>]+$
    safe_name = (
        re.sub(r"[\s<|\\/>]+", "_", agent_name).strip("_") if agent_name else None
    )

    agent = create_agent(
        model,
        name=safe_name,
        tools=tools,
        system_prompt=sys_msg,
        response_format=(
            ProviderStrategy(output_format) if output_format is not None else None
        ),
    )
    return agent
