from langfuse import observe
from smolagents import DuckDuckGoSearchTool, OpenAIServerModel, ToolCallingAgent

from brain.llm import get_llm_config


@observe()
def run_web_only(question: str) -> str:
    cfg = get_llm_config()
    model = OpenAIServerModel(
        model_id=cfg.model,
        api_base=cfg.base_url,
        api_key=cfg.api_key,
    )
    agent = ToolCallingAgent(
        tools=[DuckDuckGoSearchTool()],
        model=model,
    )
    return agent.run(question)
