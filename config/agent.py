"""Agent factory module.

Provides ``AgentFactory``, a convenience class for constructing each of the
specialised AI agents used in the lesson-planning pipeline.  Each factory
method initialises the appropriate LLM backend, attaches a role-specific
system prompt, and configures structured output parsing via
``ProviderStrategy``.
"""

from langchain.agents import create_agent
from langchain.messages import SystemMessage
from langchain.agents.structured_output import ProviderStrategy
from shared.llm_agent import init_model
from langchain.messages import SystemMessage
import config.data_model as dm
import config.instructions as cin
import logging
from langchain_community.agent_toolkits.load_tools import load_tools

logger = logging.getLogger(__name__)


class AgentFactory:
    """Create pre-configured agents for the lesson-planning pipeline.

    Each ``create_*_agent`` method returns a runnable agent bound to a role
    system prompt and a typed ``ProviderStrategy`` output schema so that
    responses are automatically validated and parsed into the corresponding
    Pydantic model defined in ``config.data_model``.
    """

    def __init__(self):
        # Load default Google Serper tools; replaced per-agent via init_model
        self.tools = load_tools(["google-serper"])

    def create_basic_agent(self, llm_name: str):
        """Create a minimal tool-equipped agent with no structured output schema.

        Args:
            llm_name: Model identifier string (e.g. ``'gpt-5-mini'``).

        Returns:
            A runnable agent using the specified model and default search tools.
        """
        model, self.tools = init_model(llm_name)
        agent = create_agent(model, self.tools)
        return agent

    def create_researcher_agent(self, llm: str):
        """Create the biblical researcher agent.

        The researcher gathers historical/cultural context, cross-references,
        and commentary insights for a given passage.  Web search tools are
        enabled so the agent can retrieve authoritative sources.

        Args:
            llm: Model identifier string.

        Returns:
            A runnable agent that outputs a ``ResearcherOutput`` instance.
        """
        model, self.tools = init_model(llm)

        system_msg = SystemMessage(cin.RESEARCHER_AGENT)
        agent = create_agent(
            model,
            tools=self.tools,
            system_prompt=system_msg,
            response_format=ProviderStrategy(dm.ResearcherOutput),
        )

        return agent

    def create_editor_agent(self, llm: str):
        """Create the content editor agent.

        The editor adapts raw research notes for the target audience,
        simplifying language and highlighting practical applications.

        Args:
            llm: Model identifier string.

        Returns:
            A runnable agent that outputs an ``EditorOutput`` instance.
        """
        agent = None
        system_msg = SystemMessage(cin.EDITOR_AGENT)

        model, self.tools = init_model(llm)
        agent = create_agent(
            model,
            system_prompt=system_msg,
            response_format=ProviderStrategy(dm.EditorOutput),
        )
        return agent

    def create_planner_agent(self, llm: str):
        """Create the lesson planner agent.

        The planner structures adapted content into a complete, timed lesson
        plan including teaching points, discussion questions, and application
        scenarios.

        Args:
            llm: Model identifier string.

        Returns:
            A runnable agent that outputs a ``PlannerOutput`` instance.
        """
        agent = None
        system_msg = SystemMessage(cin.PLANNER_AGENT)

        model, self.tools = init_model(llm)
        agent = create_agent(
            model,
            system_prompt=system_msg,
            response_format=ProviderStrategy(dm.PlannerOutput),
        )
        return agent

    def create_summarizer_agent(self, llm: str):
        """Create the summarizer agent.

        The summarizer distils the lesson plan and adapted notes into
        student-facing theological paragraphs suitable for a handout.

        Args:
            llm: Model identifier string.

        Returns:
            A runnable agent that outputs a ``SummarizerOutput`` instance.
        """
        agent = None
        system_msg = SystemMessage(cin.SUMMARIZER_AGENT)

        model, self.tools = init_model(llm)
        agent = create_agent(
            model,
            system_prompt=system_msg,
            response_format=ProviderStrategy(dm.SummarizerOutput),
        )
        return agent

    def create_evaluator_agent(self, llm: str):
        """Create the lesson evaluator agent.

        The evaluator scores and ranks multiple lesson plan versions against
        theological accuracy, age-appropriateness, pedagogical design, and
        engagement criteria.

        Args:
            llm: Model identifier string.

        Returns:
            A runnable agent that outputs an ``EvaluatorOutput`` instance.
        """
        agent = None
        system_msg = SystemMessage(cin.EVALUATOR_AGENT)

        model, self.tools = init_model(llm)
        agent = create_agent(
            model,
            system_prompt=system_msg,
            response_format=ProviderStrategy(dm.EvaluatorOutput),
        )
        return agent

    def create_communicator_agent(self, llm: str):
        """Create the communicator agent.

        The communicator converts the highest-ranked lesson plan into concise
        talking-point notes formatted for a teacher/facilitator.

        Args:
            llm: Model identifier string.

        Returns:
            A runnable agent that outputs a ``CommunicatorOutput`` instance.
        """
        agent = None
        system_msg = SystemMessage(cin.COMMUNICATOR_AGENT)

        model, self.tools = init_model(llm)
        agent = create_agent(
            model,
            system_prompt=system_msg,
            response_format=ProviderStrategy(dm.CommunicatorOutput),
        )
        return agent

    def create_consolidator_agent(self, llm: str):
        """Create the consolidator agent.

        The consolidator merges evaluator feedback into an improved, final
        lesson plan incorporating the strongest elements of all versions.

        Args:
            llm: Model identifier string.

        Returns:
            A runnable agent that outputs a ``PlannerOutput`` instance.
        """
        agent = None
        system_msg = SystemMessage(cin.CONSOLIDATOR_AGENT)

        model, self.tools = init_model(llm)
        agent = create_agent(
            model,
            system_prompt=system_msg,
            response_format=ProviderStrategy(dm.PlannerOutput),
        )
        return agent
