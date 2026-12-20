from langchain_core.output_parsers import StrOutputParser

from rag_app.rag.prompts import CLARIFY_PROMPT, SELECT_STRATEGY_PROMPT, get_router_prompt
from rag_app.schemas.rag import RouteQuery, SelectStrategy

ALL_STRATEGIES = ["rag_fusion", "decomposition", "step_back", "hyde", "direct"]


class QueryRouter:
    """Handles intent routing, clarification, and strategy selection."""

    def __init__(self, router_model, corpus_description: str):
        self._route_chain = get_router_prompt(corpus_description) | router_model.with_structured_output(RouteQuery)
        self._clarify_chain = CLARIFY_PROMPT | router_model | StrOutputParser()
        self._select_chain = SELECT_STRATEGY_PROMPT | router_model.with_structured_output(SelectStrategy)

    def route(self, question: str) -> str:
        return self._route_chain.invoke({"question": question}).route

    def clarify(self, question: str) -> str:
        return self._clarify_chain.invoke({"question": question})

    def select_strategy(self, question: str, tried: list[str]) -> str:
        chosen = self._select_chain.invoke({
            "question": question,
            "tried": ", ".join(tried) if tried else "none",
        }).strategy

        if chosen in tried:
            remaining = [s for s in ALL_STRATEGIES if s not in tried]
            if remaining:
                return remaining[0]
        return chosen