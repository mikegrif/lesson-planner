from .agent_lite_llm import Agent
from tools.schema import TOOL_SCHEMA
import config.instructions as ins
import config.data_model as dm


class AgentFactory:
    """Factory for creating agents with consistent configuration"""

    # def __init__(self):
    #     pass

    @staticmethod
    def create_researcher_agent(model: str, passage: str) -> Agent:
        system_prompt = ins.RESEARCHER_AGENT.format(passage=passage)
        # user_prompt = ins.research_task.format(passage)

        return Agent(
            name="Researcher Agent",
            model=model,
            instructions=system_prompt,
            tools=TOOL_SCHEMA,
            output_type=dm.ResearcherOutput,
        )

    @staticmethod
    def create_editor_agent(model: str, audience: str) -> Agent:
        system_prompt = ins.EDITOR_AGENT.format(audience=audience)
        # user_prompt = ins.research_task.format(passage)

        return Agent(
            name="Editor Agent",
            model=model,
            instructions=system_prompt,
            # tools=TOOL_SCHEMA,
            output_type=dm.EditorOutput,
        )

    @staticmethod
    def create_planner_agent(model: str, duration: int) -> Agent:
        system_prompt = ins.PLANNER_AGENT.format(duration=duration)
        # user_prompt = ins.research_task.format(passage)

        return Agent(
            name="Planner Agent",
            model=model,
            instructions=system_prompt,
            # tools=TOOL_SCHEMA,
            output_type=dm.PlannerOutput,
        )

    @staticmethod
    def create_evaluator_agent(model: str) -> Agent:
        system_prompt = ins.EVALUATOR_AGENT
        # user_prompt = ins.research_task.format(passage)

        return Agent(
            name="Evaluator Agent",
            model=model,
            instructions=system_prompt,
            # tools=TOOL_SCHEMA,
            output_type=str,
        )

    @staticmethod
    def create_summarizer_agent(model: str, level: str) -> Agent:
        system_prompt = ins.SUMMARIZER_AGENT.format(level=level)
        # user_prompt = ins.research_task.format(passage)

        return Agent(
            name="Summarizer Agent",
            model=model,
            instructions=system_prompt,
            # tools=TOOL_SCHEMA,
            output_type=dm.SummarizerOutput,
        )

    @staticmethod
    def create_writer_agent(model: str) -> Agent:
        system_prompt = ins.WRITER_AGENT
        # user_prompt = ins.research_task.format(passage)

        return Agent(
            name="Writer Agent",
            model=model,
            instructions=system_prompt,
            # tools=TOOL_SCHEMA,
            output_type=str,
        )
