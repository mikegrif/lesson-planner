import logging
import litellm
import json
import asyncio
from tools.search import search_web, WebSearchTool
from tools.schema import TOOL_SCHEMA
from pydantic import BaseModel
from typing import List, Dict, Any, Optional, AsyncGenerator

# Configure logging once for the module
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)



class Agent:
    """
    A simple Agent class that stores its configuration.
    It does NOT contain the LLM calling logic.
    """
    def __init__(
            self,
            name: str,
            model: str,
            instructions: str,
            output_type: Optional[BaseModel | str] = None,
            tools: Optional[List[Any]] = None):
        self.name = name
        self.model = model
        self.instructions = instructions
        self.output_type = output_type
        self.tools = tools or []


class RunResult:
    """A simple container for the runner's output."""
    def __init__(self, response: object):
        self.final_output = response


class Runner:
    """
    Handles the execution of an Agent, routing the request via LiteLLM.
    Supports OpenAI, Anthropic/Claude, and Gemini models with proper handling
    of their unique behaviors.
    """

    @staticmethod
    def _is_anthropic_model(model: str) -> bool:
        """Check if the model is an Anthropic/Claude model"""
        return "anthropic" in model.lower() or "claude" in model.lower()

    @staticmethod
    def _is_gemini_model(model: str) -> bool:
        """Check if the model is a Gemini model"""
        return "gemini" in model.lower()

    @staticmethod
    def _should_use_structured_output(agent: Agent) -> bool:
        """
        Determine if we should use structured output for this agent.

        Gemini doesn't support both tools AND structured output simultaneously.
        """
        # If it's Gemini and has tools, disable structured output
        if Runner._is_gemini_model(agent.model) and agent.tools:
            return False
        return agent.output_type is not None and agent.output_type != str

    @staticmethod
    async def handle_tool_calls(tool_calls):
        results = []
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            print(f"Tool called: {tool_name}", flush=True)

            # Find the tool function in the global namespace
            tool = globals().get(tool_name)

            if tool:
                # FIX: Check if the tool is an async function and await it
                if asyncio.iscoroutinefunction(tool):
                    result = await tool(**arguments)
                else:
                    result = tool(**arguments)
            else:
                result = {"error": f"Tool '{tool_name}' not found"}

            # FIX: Ensure content is a string for the Tool message.
            # search_web returns a string already; others might return dicts.
            content = result if isinstance(result, str) else json.dumps(result)

            results.append({
                "role": "tool",
                "content": content,
                "tool_call_id": tool_call.id
            })
        return results

    @staticmethod
    def _parse_structured_output(content: str, output_type: type[BaseModel]) -> BaseModel:
        """
        Parse unstructured text output into Pydantic model.
        Used when the model doesn't support structured output natively.

        Args:
            content: Raw text from LLM
            output_type: Target Pydantic model

        Returns:
            Parsed Pydantic model instance
        """
        try:
            # Try to extract JSON from markdown code blocks
            if "```json" in content:
                json_start = content.find("```json") + 7
                json_end = content.find("```", json_start)
                json_str = content[json_start:json_end].strip()
            elif "```" in content:
                json_start = content.find("```") + 3
                json_end = content.find("```", json_start)
                json_str = content[json_start:json_end].strip()
            else:
                json_str = content.strip()

            # Parse and validate
            data = json.loads(json_str)
            return output_type(**data)
        except Exception as e:
            logging.error(f"Failed to parse structured output: {e}")
            logging.debug(f"Content: {content[:500]}...")
            raise ValueError(f"Could not parse response into {output_type.__name__}: {e}")

    """
    Handles the execution of an Agent, routing the request via LiteLLM.
    """
    @staticmethod
    async def run(agent: Agent, input: str) -> RunResult:
        """
        Executes the agent's task using the configured LLM.
        The LLM provider is determined by the agent.model string.

        Handles provider-specific behaviors:
        - OpenAI: Standard tool calling with structured output
        - Anthropic/Claude: Handles reasoning text + tool calls in same response
        - Gemini: Manual JSON parsing when using tools + structured output

        Args:
            agent: Agent instance with configuration
            input: User input/prompt

        Returns:
            RunResult with final output
        """
        logging.info(f"Runner: Executing task for '{agent.name}' using {agent.model}...")

        is_gemini = Runner._is_gemini_model(agent.model)
        is_anthropic = Runner._is_anthropic_model(agent.model)
        use_structured_output = Runner._should_use_structured_output(agent)

        # CRITICAL FIX: For Gemini with tools, we need to handle structured output manually
        if is_gemini and agent.tools and agent.output_type and agent.output_type != str:
            logging.info("⚠️  Gemini detected with tools + structured output")
            logging.info("   → Using manual JSON parsing instead of response_format")

            # Add instruction to return JSON
            enhanced_instructions = f"""{agent.instructions}

                CRITICAL: You MUST return your response as valid JSON that
                matches this exact schema:
                {json.dumps(agent.output_type.model_json_schema(), indent=2)}

                Return ONLY the JSON object, with no markdown formatting or
                code blocks."""

            # Temporarily override instructions
            original_instructions = agent.instructions
            agent.instructions = enhanced_instructions

        # 1. Construct the System/User messages
        messages = [
            {"role": "system", "content": agent.instructions},
            {"role": "user", "content": input}
        ]

        # 2. Call LiteLLM API
        try:
            # LiteLLM automatically handles routing based on the model name.
            response = await litellm.acompletion(
                model=agent.model,
                messages=messages,
                stream=False,
                response_format=agent.output_type if use_structured_output else None,
                tools = agent.tools,
                tool_choice="auto" if agent.tools else None
            )

            response_message = response.choices[0].message
            finish_reason = response.choices[0].finish_reason

            # ANTHROPIC/CLAUDE FIX: Debug logging for Claude's unique behavior
            if is_anthropic:
                logging.info(f"📋 Finish reason: {finish_reason}")
                logging.info(f"📋 Response has content: {bool(response_message.content)}")
                logging.info(f"📋 Response has tool_calls: {hasattr(response_message, 'tool_calls') and bool(response_message.tool_calls)}")
                if response_message.content:
                    logging.info(f"📝 Content preview: {response_message.content[:150]}...")

            # Check if agent wants to call tools
            # Claude may include content AND tool_calls in the same message
            has_tool_calls = hasattr(response_message, 'tool_calls') and response_message.tool_calls

            # ANTHROPIC/CLAUDE FIX: If finish_reason is "tool_calls", we MUST continue
            # even if tool_calls list appears empty (edge case in LiteLLM)
            if finish_reason == "tool_calls" and not has_tool_calls:
                logging.warning("⚠️ finish_reason='tool_calls' but no tool_calls found - this may be a LiteLLM parsing issue")
                logging.info("Continuing iteration to handle potential tool calls...")

            # check if agent wants to call tool
            tool_calls = response_message.get("tool_calls")
            if tool_calls:
                # ANTHROPIC/CLAUDE FIX: Log any thinking/reasoning text
                # Claude often provides reasoning before/during tool calls
                if response_message.content:
                    logging.info(f"💭 Claude reasoning: {response_message.content}")

                logging.info(f"🔧 Agent requested {len(response_message.tool_calls)} tool call(s)")

                # List all tool calls
                for i, tc in enumerate(response_message.tool_calls, 1):
                    logging.info(f"   {i}. {tc.function.name}")

                tool_calls_dict = [
                  {
                      "id": tc.id,
                      "type": "function",
                      "function": {
                          "name": tc.function.name,
                          "arguments": tc.function.arguments
                      }
                  }
                  for tc in response_message.tool_calls
                ]

                messages.append({
                    "role": "assistant",
                    "content": response_message.content or "",
                    "tool_calls": tool_calls_dict
                })

                # execute tool
                tool_results = await Runner.handle_tool_calls(tool_calls)
                messages.extend(tool_results)

                # 3. Second call: Feed the search results back to LLM
                final_response = await litellm.acompletion(
                    model=agent.model,
                    messages=messages,
                    tools=agent.tools,
                    tool_choice="auto" if agent.tools else None
                )
                return RunResult(final_response.choices[0].message.content)

            else:
                # No tool calls - return final response
                logging.info("✨ Final response generated")
                final_content = response_message.content

                if is_gemini and agent.tools and agent.output_type and agent.output_type != str:
                    logging.info("📝 Parsing Gemini output into structured format...")
                    try:
                        parsed_output = Runner._parse_structured_output(
                            final_content,
                            agent.output_type
                        )
                        # Restore original instructions
                        agent.instructions = original_instructions
                        return RunResult(parsed_output.model_dump_json(indent=2))
                    except Exception as e:
                        logging.error(f"Failed to parse Gemini output: {e}")
                        # Restore original instructions
                        agent.instructions = original_instructions
                        # Return raw content as fallback
                        return RunResult(final_content)
                # if no tool call, return response
                return RunResult(response.choices[0].message.content)

        except Exception as e:
            logging.error(f"Error running agent {agent.name} with model {agent.model}: {e}")
            response = f"ERROR: Could not complete task. {e}"
            return RunResult(response)


    @staticmethod
    async def run_streamed(agent: Agent, input: str) -> AsyncGenerator[str, None]:
        """
        Executes the agent's task using the configured LLM.
        The LLM provider is determined by the agent.model string.
        """
        logging.info(f"Runner: Executing task for '{agent.name}' using {agent.model}...")

        # 1. Construct the System/User messages
        system_prompt = f"You are the agent {agent.name}. {agent.instructions}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": input}
        ]

        # 2. Call LiteLLM Completion API
        try:
            # LiteLLM automatically handles routing based on the model name.
            response = await litellm.acompletion(
                model=agent.model,
                messages=messages,
                stream=True,
                response_format=agent.output_type  # Assuming output_format is a valid parameter for LiteLLM
                #temperature=0.7,
                # Note: Tools can be added here if supported by both models
            )

            # 3. Asynchronously iterate over the response chunks and yield
            async for chunk in response:
                content = chunk.choices[0].delta.content or ""
                if content:
                    yield content # Pass the chunk content directly to the caller

        except Exception as e:
            logging.error(f"Error running agent {agent.name} with model {agent.model}: {e}")
            err_msg = f"ERROR: Could not complete task. {e}"
            yield err_msg

