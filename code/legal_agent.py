from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Union

from .generator import ApertusGenerator
from .config import GENERATION_MODEL
from .legal_prompts import get_system_prompt
from .legal_tools import LegalRAGTool
from .rag_pipeline import detect_lang_code, lang_code_to_name


MessageInput = Union[str, List[dict]]


@dataclass
class Tool:
    name: str
    description: str
    function: Callable


@dataclass
class Agent:
    model: str
    name: str
    instructions: str
    tools: List[Tool]
    generator: Optional[ApertusGenerator] = None

    def __post_init__(self):
        if self.generator is None:
            self.generator = ApertusGenerator(self.model)


class Runner:
    @staticmethod
    def run(agent: Agent, input: MessageInput, k: int = 5) -> dict:
        user_message = _latest_user_message(input)
        agent_prompt = _build_agent_prompt(agent, user_message)
        # Apertus is an instruct model: route the ReAct prompt through the chat
        # template (system = instructions, user = tools + message) for consistency
        # with the RAG / baseline / FT paths.
        raw_output = agent.generator.chat(
            _build_agent_user(agent, user_message),
            system=agent.instructions,
            max_new_tokens=256,
        )
        action, tool_input, final_answer = _parse_agent_output(raw_output, user_message)

        if action != "final":
            tool = _find_tool(agent, action)
            if tool is not None:
                result = tool.function(tool_input, k=k)
                result["agent_name"] = agent.name
                result["agent_action"] = tool.name
                result["agent_prompt"] = agent_prompt
                result["agent_raw_output"] = raw_output
                return result

        lang_code = detect_lang_code(user_message)
        return {
            "question": user_message,
            "detected_language": lang_code_to_name(lang_code),
            "agent_name": agent.name,
            "agent_action": "final",
            "tool_called": None,
            "retrieved_articles": [],
            "prompt": None,
            "answer": final_answer,
            "agent_prompt": agent_prompt,
            "agent_raw_output": raw_output,
        }


def _latest_user_message(input: MessageInput) -> str:
    if isinstance(input, str):
        return input

    for message in reversed(input):
        role = message.get("role") or message.get("type")
        if role == "user":
            return message.get("content", "")

    if input:
        return input[-1].get("content", "")
    return ""


def _tool_descriptions(agent: Agent) -> str:
    lines = []
    for tool in agent.tools:
        lines.append(f"- {tool.name}: {tool.description}")
    return "\n".join(lines)


def _build_agent_user(agent: Agent, user_message: str) -> str:
    return f"""Available tools:
{_tool_descriptions(agent)}

User: {user_message}
"""


def _build_agent_prompt(agent: Agent, user_message: str) -> str:
    # Combined text kept for logging/debugging (the `agent_prompt` result field).
    return f"{agent.instructions}\n\n{_build_agent_user(agent, user_message)}"


def _parse_agent_output(output: str, original_message: str):
    normalized = output.strip()
    lower = normalized.lower()

    if "action:" in lower:
        action_line = ""
        tool_input = original_message
        for line in normalized.splitlines():
            if line.lower().startswith("action:"):
                action_line = line.split(":", 1)[1].strip()
            elif line.lower().startswith("tool input:"):
                tool_input = line.split(":", 1)[1].strip() or original_message

        if action_line.lower() != "final":
            return action_line, tool_input, None

    if "answer:" in lower:
        answer_index = lower.find("answer:")
        answer = normalized[answer_index + len("answer:"):].strip()
        return "final", None, answer or normalized

    return "final", None, normalized


def _find_tool(agent: Agent, action: str):
    for tool in agent.tools:
        if tool.name.lower() == action.lower():
            return tool
    return None


LegalRAGToolSpec = Tool(
    name="LegalRAGTool",
    description=(
        "Retrieve relevant Swiss Code of Obligations articles and generate a grounded "
        "answer with citations."
    ),
    function=LegalRAGTool,
)


def create_legal_agent(generator: Optional[ApertusGenerator] = None) -> Agent:
    return Agent(
        model=GENERATION_MODEL,
        name="Swiss Legal Agent",
        instructions=get_system_prompt(),
        tools=[LegalRAGToolSpec],
        generator=generator,
    )


class LegalAgent:
    """Convenience wrapper around the Agent/Runner pattern."""

    def __init__(self, agent: Optional[Agent] = None):
        self.agent = agent or create_legal_agent()

    def chat(self, message: MessageInput, k: int = 5) -> dict:
        return Runner.run(self.agent, input=message, k=k)

    def answer(self, message: MessageInput, k: int = 5) -> dict:
        return self.chat(message, k=k)


def chatbot_response(conversation_history: MessageInput, k: int = 5) -> dict:
    agent = create_legal_agent()
    return Runner.run(agent, input=conversation_history, k=k)
