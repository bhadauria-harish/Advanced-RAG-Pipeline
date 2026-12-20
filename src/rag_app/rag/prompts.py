from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate


def get_router_prompt(corpus_description: str) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert at routing a user question.\n"
            f"Indexed documents cover: {corpus_description}\n"
            "Classify the question as needs_clarification, index_lookup, or web_search.",
        ),
        ("human", "{question}"),
    ])


CLARIFY_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "The user's question is ambiguous or missing context. "
        "Ask a short, specific follow-up question to clarify what they mean.",
    ),
    ("human", "{question}"),
])

RAG_FUSION_PROMPT = ChatPromptTemplate.from_template(
    "Generate 4 diverse search queries that capture different angles of the following question.\n"
    "Question: {question}"
)

DECOMPOSITION_PROMPT = ChatPromptTemplate.from_template(
    "Break the following complex question into 3 standalone sub-questions "
    "that can be retrieved and answered independently.\n"
    "Question: {question}"
)

_STEP_BACK_EXAMPLES = [
    {
        "input": "Could the members of The Police perform lawful arrests?",
        "output": "what can the members of The Police do?",
    },
    {
        "input": "Jan Sindel was born in what country?",
        "output": "what is Jan Sindel's personal history?",
    },
]

STEP_BACK_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Paraphrase a specific question into a broader, more generic step-back question "
        "to retrieve foundational context. Examples:",
    ),
    FewShotChatMessagePromptTemplate(
        example_prompt=ChatPromptTemplate.from_messages([("human", "{input}"), ("ai", "{output}")]),
        examples=_STEP_BACK_EXAMPLES,
    ),
    ("user", "{question}"),
])

HYDE_PROMPT = ChatPromptTemplate.from_template(
    "Write a concise, technical passage that directly answers the question.\n"
    "Question: {question}\nPassage:"
)

SELECT_STRATEGY_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Choose the single best query-transformation strategy for this question. "
        "Do NOT choose any of these already-tried strategies: {tried}",
    ),
    ("human", "{question}"),
])

GRADE_RETRIEVAL_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a grader checking whether retrieved documents are relevant to a question."),
    ("human", "Question: {question}\n\nRetrieved documents:\n{documents}"),
])

WEB_QUERY_PROMPT = ChatPromptTemplate.from_template(
    "Rewrite this question as a concise keyword web search query (not a full sentence).\n"
    "Avoid repeating any previously failed queries: {tried_queries}\n"
    "Question: {question}\nSearch query:"
)

GEN_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer the question using only the provided context. "
        "If the context doesn't contain the answer, say so clearly -- do not guess.",
    ),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

STRICT_GEN_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer the question using ONLY facts explicitly stated in the context. "
        "Do not add, infer, or generalize beyond what is written. "
        "If the context doesn't contain the answer, say so clearly.",
    ),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

HALLUCINATION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a strict grader checking whether an answer is fully grounded in the documents. "
        "Flag anything the answer states that the documents do not explicitly support.",
    ),
    ("human", "Documents:\n{documents}\n\nAnswer:\n{generation}"),
])

SUFFICIENCY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a grader checking whether an answer meaningfully addresses the question."),
    ("human", "Question: {question}\n\nAnswer:\n{generation}"),
])

RAPTOR_SUMMARY_PROMPT = ChatPromptTemplate.from_template(
    "Summarize the following passages into a single coherent paragraph.\n"
    "Preserve the specific facts and terms -- do not generalize them away.\n\n"
    "Passages:\n{text}\n\nSummary:"
)

MULTI_QUERY_PROMPT = ChatPromptTemplate.from_template(
    "Write {n} short, differently-worded questions that the following passage "
    "would be a good answer to.\n\nPassage:\n{text}"
)