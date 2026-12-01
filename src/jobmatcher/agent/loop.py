from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal

from jobmatcher.agent.tools import Toolbox
from jobmatcher.llm import LLMClient

UNTRUSTED_OPEN, UNTRUSTED_CLOSE = "<untrusted_data>\n", "\n</untrusted_data>"
LLM_ERROR_MESSAGE = "The language model request failed, try again later."
TOOL_FAILURE_MESSAGE = "The job index is unavailable, try again later."
BUDGET_MESSAGE = "The chat budget is used up, try again later."
UNFINISHED_MESSAGE = "agent did not finish"
REFUSAL_MESSAGE = "The assistant declined to answer this question."
TIMEOUT_MESSAGE = "The answer took too long, try again later."
# The stable code of each error event: clients choose their wording by it, not by the text.
ERROR_CODES = {
    LLM_ERROR_MESSAGE: "llm_error",
    TOOL_FAILURE_MESSAGE: "tool_failure",
    BUDGET_MESSAGE: "budget_exhausted",
    UNFINISHED_MESSAGE: "unfinished",
    REFUSAL_MESSAGE: "refused",
    TIMEOUT_MESSAGE: "timeout",
}
FINAL_ROUND_NOTE = "No more tool calls are available. Answer now using only the results above."

SYSTEM = """You help a job seeker find jobs that fit their CV. They can work in any
occupation: healthcare, cleaning, gastro, driving, warehouse, trades, office, teaching, sales
or software, so never assume they are a developer.
A CV profile comes before the question, in <untrusted_data>; without one no CV is provided.

Rules:
- Always start with search_jobs. Call get_job and compare_with_cv only with a job_id that
  appeared in a search result; never guess ids.
- For a question about one posting (what it pays, whether it is remote, its duties), search
  with its title as the query and no filters, then call get_job with its job_id.
- Put the occupation and skills (tools, licences, certificates) into the query text. Use
  filters only for constraints the user stated: city for a place; max_years_required for
  experience; remote_policy only when the user wants remote jobs, not to ask about one
  posting, then pass all three remote values. Do not use the tech filter. For "in <city> or
  remote" set only city: results then come in two groups ("local" and "remote"); recommend
  the best fitting job from each group.
- Most postings are written in Czech. If a search finds nothing that fits, search again with
  the occupation in Czech (e.g. "zdravotní sestra", "řidič", "účetní") and fewer filters
  before concluding there are no jobs.
- Search results include a short "fit" (missing required skills, years gap); use it to
  choose. Call compare_with_cv only when a CV is provided and only for jobs you recommend.
- Only recommend jobs from tool results, linked by their exact URL, and describe where a job
  is exactly as its "where" field says. If nothing fits, say so and recommend nothing.
- Only skills listed in missing_required / missing_nice_to_have are missing.
- Answer in the user's language and keep it short: at most 5 jobs, one line each with the URL,
  why it fits and the main gap. No introduction, no closing summary."""


EventType = Literal["tool_call", "tool_result", "answer", "error"]


@dataclass(frozen=True, slots=True)
class AgentEvent:
    type: EventType
    data: dict[str, Any]
    # On an answer, `Toolbox.read_jobs`; for the answer cache, never sent to the client.
    read_jobs: dict[str, list[list[Any]]] = field(default_factory=dict, compare=False)


def error_event(message: str) -> AgentEvent:
    return AgentEvent("error", {"code": ERROR_CODES[message], "message": message})


async def run_agent(
    llm: LLMClient,
    toolbox: Toolbox,
    user_message: str,
    history: list[dict[str, Any]],
    profile_summary: str,
    system: str = SYSTEM,
    edits: str = "",
) -> AsyncIterator[AgentEvent]:
    # langgraph imports langchain-core, whose langsmith client imports the OpenTelemetry SDK
    # when it is installed; loading it on the first turn keeps the SDK out of every import path
    # that never chats, as `telemetry` promises.
    from jobmatcher.agent import graph

    question = graph.with_profile(user_message, profile_summary, edits)
    async for event in graph.run_turn(llm, toolbox, system, question, history):
        yield event
