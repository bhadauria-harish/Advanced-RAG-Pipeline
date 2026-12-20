from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser

from rag_app.rag.prompts import (
    GEN_PROMPT,
    GRADE_RETRIEVAL_PROMPT,
    HALLUCINATION_PROMPT,
    STRICT_GEN_PROMPT,
    SUFFICIENCY_PROMPT,
)
from rag_app.schemas.rag import GradeHallucination, GradeRetrieval, GradeSufficiency


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(d.page_content for d in docs)


class AnswerGenerator:
    """Handles answer synthesis, strict grounding retry, and self-correction graders."""

    def __init__(self, gen_model, router_model):
        self._answer_chain = GEN_PROMPT | gen_model | StrOutputParser()
        self._strict_answer_chain = STRICT_GEN_PROMPT | gen_model | StrOutputParser()

        self._retrieval_grader = GRADE_RETRIEVAL_PROMPT | router_model.with_structured_output(GradeRetrieval)
        self._hallucination_grader = HALLUCINATION_PROMPT | router_model.with_structured_output(GradeHallucination)
        self._sufficiency_grader = SUFFICIENCY_PROMPT | router_model.with_structured_output(GradeSufficiency)

    def generate(self, question: str, docs: list[Document], strict: bool = False) -> str:
        chain = self._strict_answer_chain if strict else self._answer_chain
        return chain.invoke({"context": format_docs(docs), "question": question})

    def is_relevant(self, question: str, docs: list[Document]) -> bool:
        if not docs:
            return False
        return self._retrieval_grader.invoke(
            {"question": question, "documents": format_docs(docs)}
        ).is_relevant

    def is_grounded(self, docs: list[Document], generation: str) -> bool:
        return self._hallucination_grader.invoke(
            {"documents": format_docs(docs), "generation": generation}
        ).is_grounded

    def is_sufficient(self, question: str, generation: str) -> bool:
        return self._sufficiency_grader.invoke(
            {"question": question, "generation": generation}
        ).is_sufficient