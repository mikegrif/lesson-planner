"""Base class for multi-agent LCEL pipelines.

Provides shared infrastructure reused across pipeline projects
(job-seeker, stock-picker, etc.):

- Standard async agent runner with progress tracking and error handling
- Model-provider name resolution (gemini / anthropic / openai)
- init_data hook for loading cached files from disk

Typical subclass usage::

    class MyPipeline(BasePipeline):
        def __init__(self, llm: str, use_cache: bool = True):
            super().__init__(use_cache=use_cache, results_count=2)
            self.model = self._resolve_model_name(llm)
            ...
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Union

from langchain_core.runnables import Runnable

from shared.llm_agent import MODEL, get_model_type
from shared.util import timestamp

logger = logging.getLogger(__name__)


class BasePipeline:
    """Abstract base for multi-agent LCEL pipelines.

    Provides the ``_run_agent`` async generator, model-name resolution, and a
    ``results`` list used by Gradio UI consumers.

    Subclasses must call ``super().__init__()`` and are expected to implement
    ``init_data()`` and ``_build_agent_chains()``.
    """

    def __init__(self, use_cache: bool = True, results_count: int = 2):
        """Initialize shared pipeline state.

        Args:
            use_cache: When True, chains skip agent calls if outputs are
                       already present on the pipeline instance.
            results_count: Length of the ``results`` tuple yielded to the UI.
                           Index 0 is the primary output; index -1 is the log.
        """
        self.use_cache = use_cache
        self.results: list = [""] * results_count
        self.config: Dict = {"recursion_limit": 15}

    # ------------------------------------------------------------------
    # Model name resolution
    # ------------------------------------------------------------------

    @staticmethod
    def resolve_model_name(llm: str) -> str:
        """Return a short provider label for a given model string.

        Maps the full LLM identifier to the provider bucket name used for
        output directories.

        Args:
            llm: Full model identifier string passed to ``create_llm_agent``.

        Returns:
            Short provider name used as a filename suffix and chain input key.
        """
        model_type = get_model_type(llm)
        provider_map = {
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
        return provider_map.get(model_type, "openai")

    # ------------------------------------------------------------------
    # Agent runner
    # ------------------------------------------------------------------

    async def _run_agent(
        self,
        chain: Runnable,
        progress_text: str,
        completion_text: str,
        chain_input: Dict,
        agent_name: str,
        validate_input: Optional[Callable[[], Optional[str]]] = None,
        post_process: Optional[Callable[[Any], None]] = None,
        reset_next_attr: Optional[Union[str, List[str]]] = None,
        result_index: int = 0,
        results_attr: str = "results",
    ):
        """Run an LCEL chain with standard progress tracking and error handling.

        An async generator that yields the active results tuple after each state
        change so Gradio consumers can stream UI updates.

        Args:
            chain: The LCEL chain to execute.
            progress_text: UI message shown while the agent is running.
            completion_text: UI message shown on successful completion.
            chain_input: Input dict forwarded to ``chain.ainvoke``.  Must
                         contain a ``'_result_attr'`` key with the pipeline
                         attribute name to read back after the chain completes.
            agent_name: Human-readable name used in error log messages.
            validate_input: Optional zero-arg callable that returns an error
                            string when inputs are invalid, or ``None`` when
                            inputs are acceptable.
            post_process: Optional callable receiving the raw chain response,
                          executed after ``chain.ainvoke`` completes
                          (e.g. converting a Pydantic model to markdown and
                          storing it on ``self``).
            reset_next_attr: Optional attribute name (or list of names) on
                             ``self`` to set to ``None`` after a non-cached
                             run, forcing dependent agents to re-execute.
            result_index: Index in the results list to write progress and
                          output into (default ``0``).
            results_attr: Name of the ``list`` attribute on ``self`` that
                          holds result slots (default ``"results"``).
        """
        results_list = getattr(self, results_attr)

        if validate_input:
            error_msg = validate_input()
            if error_msg:
                results_list[-1] = timestamp() + " - " + error_msg
                yield tuple(results_list)
                return

        results_list[result_index] = progress_text
        results_list[-1] += timestamp() + " - " + progress_text + "\n"
        yield tuple(results_list)

        try:
            response = await chain.ainvoke(chain_input, config=self.config)

            if post_process:
                post_process(response)

            result_attr = chain_input.get("_result_attr")
            results_list[result_index] = (
                getattr(self, result_attr, "") or "" if result_attr else ""
            )
            results_list[-1] += timestamp() + " - " + completion_text + "\n"
            yield tuple(results_list)

            if reset_next_attr and not self.use_cache:
                attrs = (
                    [reset_next_attr]
                    if isinstance(reset_next_attr, str)
                    else reset_next_attr
                )
                for attr in attrs:
                    setattr(self, attr, None)

        except Exception as e:
            logger.error(f"{agent_name} failed: {e}")
            error_msg = f"Error in {agent_name}: {str(e)}"
            results_list[result_index] = error_msg
            results_list[-1] += timestamp() + f" - {error_msg}\n"
            yield tuple(results_list)
            raise
