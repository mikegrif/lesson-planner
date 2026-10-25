"""Agent factory module.

Creates only the agents used by the active lesson-planning workflow.
"""

from langchain.agents import create_agent
from langchain.messages import SystemMessage
from langchain.agents.structured_output import ProviderStrategy

from shared.llm_agent import init_model, resolve_model_name
import config.data_model as dm
import config.instructions as cin


class AgentFactory:
    """Create the four agents used in the production lesson-planning workflow."""

    def create_researcher_agent(self, llm: str):
        model_name = resolve_model_name(llm, agent_key="researcher")
        model, tools = init_model(model_name)
        system_msg = SystemMessage(cin.RESEARCHER_AGENT)
        return create_agent(
            model,
            tools=tools,
            system_prompt=system_msg,
            response_format=ProviderStrategy(dm.ResearcherOutput),
        )

    def create_editor_agent(self, llm: str):
        model_name = resolve_model_name(llm, agent_key="editor")
        model, _ = init_model(model_name)
        system_msg = SystemMessage(cin.EDITOR_AGENT)
        return create_agent(
            model,
            system_prompt=system_msg,
            response_format=ProviderStrategy(dm.EditorOutput),
        )

    def create_planner_agent(self, llm: str):
        model_name = resolve_model_name(llm, agent_key="planner")
        model, _ = init_model(model_name)
        system_msg = SystemMessage(cin.PLANNER_AGENT)
        return create_agent(
            model,
            system_prompt=system_msg,
            response_format=ProviderStrategy(dm.PlannerOutput),
        )

    def create_summarizer_agent(self, llm: str):
        model_name = resolve_model_name(llm, agent_key="summarizer")
        model, _ = init_model(model_name)
        system_msg = SystemMessage(cin.SUMMARIZER_AGENT)
        return create_agent(
            model,
            system_prompt=system_msg,
            response_format=ProviderStrategy(dm.SummarizerOutput),
        )
