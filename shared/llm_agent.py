"""LLM Agent initialization and configuration module.

This module provides utilities for initializing and managing language model
instances from multiple providers (OpenAI, Anthropic, Google Gemini) with
consistent timeout and retry configurations.
"""

import re

from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
from langchain.agents import create_agent
from langchain.messages import SystemMessage
from langchain.agents.structured_output import ProviderStrategy
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import BaseTool
from typing import List, Optional
from enum import Enum

import os
import logging


# Load API keys from environment variables
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

logger = logging.getLogger(__name__)


# Configuration constants for LLM initialization
MAX_RESULTS = 10
MAX_RETRIES = 3
TIMEOUT = 180
DEFAULT_MODEL = "gpt-5-mini"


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
            thinking={"type": "disabled"},
            timeout=TIMEOUT,
            max_retries=MAX_RETRIES,
            temperature=0.1,
            betas=["structured-outputs-2025-11-13", "web-search-2025-03-05"],
        )
        tools = [{"type": "web_search_20250305", "name": "web_search"}]

    elif model_type == MODEL.OPENAI:
        llm = ChatOpenAI(
            model=provider_name,
            timeout=TIMEOUT,
            max_retries=MAX_RETRIES,
            temperature=0.1,
        )
    else:
        # Fallback to default OpenAI model if type cannot be determined
        logger.warning(
            f"Could not determine model type from name '{provider_name}'. Defaulting to OpenAI."
        )
        llm = ChatOpenAI(
            model=DEFAULT_MODEL,
            timeout=TIMEOUT,
            max_retries=MAX_RETRIES,
            temperature=0.1,
        )

    tools = tools + tool_list if tool_list else tools
    return llm, tools


def get_model_type(provider_name: str) -> MODEL | None:
    """Determine the provider model type from a model name string.

    Identifies which provider a model belongs to by checking if the model name
    contains one of the provider identifiers (gemini, claude, gpt).

    Args:
        llm_name: Name of the model to classify (e.g. gpt-5-mini).

    Returns:
        MODEL enum value indicating the provider (GEMINI, ANTHROPIC, OPENAI, or UNKNOWN).
    """
    result = MODEL.OPENAI  # Default to OPENAI if no match found
    for model in MODEL:
        if model.value in provider_name:
            result = model
            break
    return result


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
