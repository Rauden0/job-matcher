import argparse

from jobmatcher.budget.guard import Purpose
from jobmatcher.config import get_settings
from jobmatcher.llm import AnthropicClient, LLMClient, OpenAICompatClient, chat_target
from jobmatcher.observability import UsageMeter


def eval_llm(
    args: argparse.Namespace,
    *,
    purpose: Purpose = "extraction",
    meter: UsageMeter | None = None,
    structured_output: bool = True,
) -> tuple[str, LLMClient]:
    settings = get_settings()
    if args.chat_model:
        provider, base_url, api_key, model = chat_target(settings)
    else:
        provider, base_url, api_key, model = "openai_compat", args.base_url, "", args.model
    if provider == "anthropic":
        if not api_key:
            raise SystemExit("the chat model is on Anthropic but no API key is configured")
        effort = settings.chat_effort() if purpose == "chat" else settings.llm_effort
        client = AnthropicClient(api_key, model, purpose=purpose, effort=effort, meter=meter)
        return model, client
    return model, OpenAICompatClient(
        base_url,
        model,
        api_key,
        args.timeout,
        purpose=purpose,
        structured_output=structured_output,
        reasoning_effort=args.reasoning_effort,
        meter=meter,
    )
