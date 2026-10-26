"""Lesson planner pipeline.

Orchestrates a multi-agent workflow that takes a Bible passage and target
audience as input and produces research notes, adapted notes, a lesson plan,
and a student-facing summary.  Each stage is implemented as an LCEL chain
built via ``AgentChainBuilder`` and driven by the ``BasePipeline._run_agent``
async generator so that Gradio can stream progress updates to the UI.
"""

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from config.agent import AgentFactory
import config.instructions as cin
import shared.logger as log
import asyncio
import logging
import os
import config.data_model as dm
from shared.util import (
    load_files_to_attrs,
    timestamp,
    passage_to_slug,
    migrate_legacy_file,
)
from shared.pipeline_base import BasePipeline
from shared.runnables import AgentChainBuilder

# initialize logger
logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv(override=True)

# Verify credentials are set
if not os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
    logger.warning("GOOGLE_APPLICATION_CREDENTIALS not set in environment")
if not os.getenv("GOOGLE_CLOUD_PROJECT"):
    logger.warning("GOOGLE_CLOUD_PROJECT not set in environment")

class LessonPipeline(BasePipeline):
    """End-to-end lesson planning pipeline for a Bible passage.

    Builds and runs four sequential AI agents:

    1. **Researcher** – gathers historical/cultural context for the passage.
    2. **Editor** – adapts the research for the target audience.
    3. **Planner** – structures adapted content into a timed lesson plan.
    4. **Summarizer** – distils the plan into a student-facing summary.

    Each agent's output is extracted, formatted as markdown, and persisted under
    ``output/<model>/``.  When ``use_cache=True`` the
    pipeline loads previously saved files on construction and skips any agent
    whose attribute is already populated.
    """

    def __init__(
        self,
        llm: str,
        passage: str,
        audience: str,
        duration: int = 45,
        use_cache: bool = False,
        focus: str = "",
    ):
        """Initialise the pipeline and build all LCEL agent chains.

        Args:
            llm: Full model identifier string (e.g. ``'claude-haiku-4-5-20251001'``).
            passage: Bible passage reference (e.g. ``'Ruth 3'``).
            audience: Description of the target audience (e.g. ``'middle school boys'``).
            duration: Target lesson duration in minutes.
            use_cache: When ``True``, pre-load existing outputs from disk and
                       skip agents whose output attribute is already populated.
        """
        super().__init__(use_cache=use_cache, results_count=5)
        self.llm = llm
        self.passage = passage
        self.passage_prefix = passage_to_slug(passage)
        self.focus = (focus or "").strip()
        self.focus_instruction = (
            f"Focus emphasis: {self.focus}. Keep this emphasis explicit in the lesson plan, discussion prompts, and practical applications while staying grounded in the provided passage and notes."
            if self.focus
            else "No additional focus emphasis provided. Keep balanced coverage of the passage and audience needs."
        )
        self.audience = audience
        self.duration = min(int(duration), 45)
        self.research_notes = None
        self.adapted_notes = None
        self.lesson_plan = None
        self.summary_notes = None

        # define prompts
        self.research_prompt = ChatPromptTemplate.from_template(cin.research_task)
        self.edit_prompt = ChatPromptTemplate.from_template(cin.edit_task)
        self.plan_prompt = ChatPromptTemplate.from_template(cin.plan_task)
        self.summarize_prompt = ChatPromptTemplate.from_template(cin.summarize_task)

        # Create agents
        af = AgentFactory()
        self.researcher_agent = af.create_researcher_agent(self.llm)
        self.editor_agent = af.create_editor_agent(self.llm)
        self.planner_agent = af.create_planner_agent(self.llm)
        self.summarizer_agent = af.create_summarizer_agent(self.llm)

        # resolve model label and output directory using base-class helper
        self.model = self.resolve_model_name(llm)
        self.output_dir = f"output/{self.model}"
        self.knowledge_dir = f"{self.output_dir}/knowledge"
        self.summary_dir = f"{self.output_dir}/summary"

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.knowledge_dir, exist_ok=True)
        os.makedirs(self.summary_dir, exist_ok=True)

        # Build LCEL chains (prompt | agent | extract | save | update-state)
        self.researcher_chain = AgentChainBuilder.build_agent_chain(
            attr_name="research_notes",
            prompt=self.research_prompt,
            agent=self.researcher_agent,
            output_key="research_notes",
            file_pattern=f"output/{{model}}/{self.passage_prefix}-research_notes.md",
            default_model=self.model,
            converter=dm.research_notes_2_markdown,
        )
        self.editor_chain = AgentChainBuilder.build_agent_chain(
            attr_name="adapted_notes",
            prompt=self.edit_prompt,
            agent=self.editor_agent,
            output_key="adapted_notes",
            file_pattern=f"output/{{model}}/{self.passage_prefix}-adapted_notes.md",
            default_model=self.model,
            converter=dm.adapted_notes_2_markdown,
        )
        self.planner_chain = AgentChainBuilder.build_agent_chain(
            attr_name="lesson_plan",
            prompt=self.plan_prompt,
            agent=self.planner_agent,
            output_key="lesson_plan",
            file_pattern=f"output/{{model}}/knowledge/{self.passage_prefix}-lesson_plan.md",
            default_model=self.model,
            converter=dm.lesson_plan_2_markdown,
        )
        self.summarizer_chain = AgentChainBuilder.build_agent_chain(
            attr_name="summary_notes",
            prompt=self.summarize_prompt,
            agent=self.summarizer_agent,
            output_key="summary_notes",
            file_pattern=f"output/{{model}}/summary/{self.passage_prefix}-summary_notes.md",
            default_model=self.model,
            converter=dm.summary_2_markdown,
        )

        if self.use_cache:
            self.init_data()

        logger.info(f"Initialize pipeline for model: {self.llm}")

    def init_data(self):
        """Load previously saved agent outputs from disk into pipeline attributes.

        Called automatically in ``__init__`` when ``use_cache=True``.  Any
        attribute populated here will cause the corresponding agent to be
        skipped during the workflow run.
        """
        logger.info(f"Loading existing data ({self.model})...")

        self._migrate_legacy_outputs()

        directories = {
            "research": self.output_dir,
            "adapted": self.output_dir,
            "lesson": self.knowledge_dir,
            "summary": self.summary_dir,
        }

        # Define the keyword -> attribute mapping
        mappings = {
            "research": (f"{self.passage_prefix}-research_notes.md", "research_notes"),
            "adapted": (f"{self.passage_prefix}-adapted_notes.md", "adapted_notes"),
            "lesson": (f"{self.passage_prefix}-lesson_plan.md", "lesson_plan"),
            "summary": (f"{self.passage_prefix}-summary_notes.md", "summary_notes"),
        }

        load_files_to_attrs(self, directories, mappings, self.model)

    def _migrate_legacy_outputs(self):
        """Migrate old output paths/names to passage-prefixed output structure."""
        targets = {
            "research": os.path.join(
                self.output_dir, f"{self.passage_prefix}-research_notes.md"
            ),
            "adapted": os.path.join(
                self.output_dir, f"{self.passage_prefix}-adapted_notes.md"
            ),
            "lesson": os.path.join(
                self.knowledge_dir, f"{self.passage_prefix}-lesson_plan.md"
            ),
            "summary": os.path.join(
                self.summary_dir, f"{self.passage_prefix}-summary_notes.md"
            ),
        }

        legacy_candidates = {
            "research": [
                os.path.join(self.output_dir, "research_notes.md"),
            ],
            "adapted": [
                os.path.join(self.output_dir, "adapted_notes.md"),
            ],
            "lesson": [
                os.path.join("knowledge", "plan", f"lesson_plan-{self.model}.md"),
                os.path.join(self.output_dir, f"lesson_plan-{self.model}.md"),
            ],
            "summary": [
                os.path.join(
                    "knowledge", "summary", f"summary_notes-{self.model}.md"
                ),
                os.path.join(self.output_dir, f"summary_notes-{self.model}.md"),
            ],
        }

        for key, target_path in targets.items():
            migrate_legacy_file(target_path, legacy_candidates[key])

    async def run_researcher_agent(self):
        """Run the researcher agent and yield streamed result tuples.

        Yields the five-element results tuple after each state change so the
        Gradio UI can stream progress.  Skips the agent and uses the cached
        value when ``use_cache=True`` and ``research_notes`` is already set.
        """
        if self.use_cache and self.research_notes:
            logger.info(
                f"Skipping researcher agent ({self.llm}); using existing research notes."
            )
            self.results[0] = self.research_notes
            self.results[-1] += timestamp() + " - Using previous research notes...\n"
            yield tuple(self.results)
            return

        logger.info(f"Starting researcher agent ({self.llm})...")
        async for result in self._run_agent(
            chain=self.researcher_chain,
            progress_text=f"⏳ Generating researcher notes ({self.llm})...please wait.",
            completion_text="Complete research notes.",
            chain_input={
                "passage": self.passage,
                "focus_instruction": self.focus_instruction,
                "_result_attr": "research_notes",
                "_pipeline": self,
                "model": self.model,
                "use_cache": self.use_cache,
            },
            agent_name=f"researcher agent ({self.llm})",
            result_index=0,
            reset_next_attr="adapted_notes",
        ):
            yield result

    async def run_editor_agent(self):
        """Run the editor agent and yield streamed result tuples.

        Adapts the researcher output for the target audience.  Resets
        ``lesson_plan``, ``summary_notes``, and ``discussion_notes`` on a
        fresh run to force downstream agents to regenerate their outputs.
        Yields the results tuple after each state change.
        """
        if self.use_cache and self.adapted_notes:
            logger.info(
                f"Skipping editor agent ({self.llm}); using existing adapted notes."
            )
            self.results[1] = self.adapted_notes
            self.results[-1] += timestamp() + " - Using previous adapted notes...\n"
            yield tuple(self.results)
            return

        logger.info(f"Starting editor agent ({self.llm})...")
        async for result in self._run_agent(
            chain=self.editor_chain,
            progress_text=f"⏳ Generating adapted notes ({self.llm})...please wait.",
            completion_text="Complete adapted notes.",
            chain_input={
                "audience": self.audience,
                "research_notes": self.research_notes,
                "focus_instruction": self.focus_instruction,
                "_result_attr": "adapted_notes",
                "_pipeline": self,
                "model": self.model,
                "use_cache": self.use_cache,
            },
            agent_name=f"editor agent ({self.llm})",
            result_index=1,
            reset_next_attr=["lesson_plan", "summary_notes", "discussion_notes"],
        ):
            yield result

    async def run_planner_agent(self):
        """Run the lesson planner agent and yield streamed result tuples.

        Builds a structured, timed lesson plan from the adapted notes.
        Resets ``evaluation_notes`` on a fresh run so the evaluator
        re-evaluates the new plan.  Yields the results tuple after each
        state change.
        """
        if self.use_cache and self.lesson_plan:
            logger.info(
                f"Skipping planner agent ({self.llm}); using existing lesson plan."
            )
            self.results[2] = self.lesson_plan
            self.results[-1] += timestamp() + " - Using previous lesson plan...\n"
            yield tuple(self.results)
            return

        logger.info(f"Starting lesson planner agent ({self.llm})...")
        async for result in self._run_agent(
            chain=self.planner_chain,
            progress_text=f"⏳ Generating planner notes ({self.llm})...please wait.",
            completion_text="Complete lesson plan.",
            chain_input={
                "duration": self.duration,
                "adapted_notes": self.adapted_notes,
                "audience": self.audience,
                "focus_instruction": self.focus_instruction,
                "_result_attr": "lesson_plan",
                "_pipeline": self,
                "model": self.model,
                "use_cache": self.use_cache,
            },
            agent_name=f"planner agent ({self.llm})",
            result_index=2,
            reset_next_attr="evaluation_notes",
        ):
            yield result

    async def run_summarizer_agent(self):
        """Run the summarizer agent and yield streamed result tuples.

        Produces a student-facing written summary from the lesson plan and
        adapted notes.  Yields the results tuple after each state change.
        """
        if self.use_cache and self.summary_notes:
            logger.info(
                f"Skipping summarizer agent ({self.llm}); using existing summary notes."
            )
            self.results[3] = self.summary_notes
            self.results[-1] += timestamp() + " - Using previous summary notes...\n"
            yield tuple(self.results)
            return

        logger.info(f"Starting summarizer agent ({self.llm})...")
        async for result in self._run_agent(
            chain=self.summarizer_chain,
            progress_text=f"⏳ Generating summary notes ({self.llm})...please wait.",
            completion_text="Complete summary notes.",
            chain_input={
                "lesson_plan": self.lesson_plan,
                "adapted_notes": self.adapted_notes,
                "audience": self.audience,
                "focus_instruction": self.focus_instruction,
                "_result_attr": "summary_notes",
                "_pipeline": self,
                "model": self.model,
                "use_cache": self.use_cache,
            },
            agent_name=f"summarizer agent ({self.llm})",
            result_index=3,
        ):
            yield result

    async def run_all_agents(self):
        """Execute the full four-stage workflow sequentially.

        Runs researcher → editor → planner → summarizer in order.  Intended
        for non-UI batch use; individual ``run_*_agent`` methods should be
        used directly by the Gradio streaming handlers.
        """
        # Step 1: Researcher
        async for _ in self.run_researcher_agent():
            pass

        # Step 2: Editor
        async for _ in self.run_editor_agent():
            pass

        # Step 3: Planner
        async for _ in self.run_planner_agent():
            pass

        # step 4: Summarizer
        async for _ in self.run_summarizer_agent():
            pass


if __name__ == "__main__":
    llm = "claude-haiku-4-5-20251001"
    # llm = "openai:gpt-5-mini"
    # llm = "gemini-3.1-pro-preview"
    passage = "Ruth 3"
    duration = 60
    audience = "middle school"

    try:
        q_listener = log.setup_queue_logging()
        q_listener.start()
        pipeline = LessonPipeline(llm, passage, audience, duration, use_cache=True)
        asyncio.run(pipeline.run_agent())
    finally:
        if q_listener:
            q_listener.stop()
