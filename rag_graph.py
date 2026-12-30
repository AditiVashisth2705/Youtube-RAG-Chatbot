"""
LangGraph workflow for the YouTube RAG Assistant.

    START -> rewrite --(overview question)--> overview -> END
                 |
                 +--(detail question)--> retrieve -> grade --(relevant)------> generate -> END
                                            ^          |
                                            |          +--(not relevant)----> rephrase
                                            |          |                         |
                                            +----------|-------------------------+
                                                       +--(still not relevant)-> not_found -> END
"""
from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AnyMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

MAX_RETRIES = 1  # how many times a weak search is rephrased before giving up
NOT_FOUND_ANSWER = "I couldn't find that in this video. Try asking it in a different way."


class GraphState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]  # chat history: new messages are appended
    question: str          # what the user typed
    search_query: str      # standalone version used for routing and retrieval
    route: str             # "overview" or "detail"
    docs: list[Document]   # retrieved transcript chunks
    relevant: bool         # did the chunks pass grading?
    retries: int           # rephrase attempts used for this question
    answer: str


def build_graph(llm, retriever, summary, notes):
    """Create the nodes, connect them and compile the graph with chat memory."""

    def ask_llm(prompt):
        return llm.invoke(prompt).content.strip()

    def reply(answer):
        """State update shared by every node that ends the graph."""
        return {"answer": answer, "messages": [AIMessage(content=answer)]}

    # ---- Nodes: each one reads the state and returns only what it changes ----
    def rewrite(state):
        question = state["question"]
        history = state["messages"][:-1][-4:]  # last few messages before this question

        search_query = question
        if history:
            convo = "\n".join(f"{m.type}: {m.content}" for m in history)
            search_query = ask_llm(
                "Rewrite the last question as a standalone question using the conversation for context. "
                "Return only the rewritten question.\n\n"
                f"Conversation:\n{convo}\n\nLast question: {question}"
            )

        route = ask_llm(
            "Classify this question about a video. Reply with one word only.\n"
            "overview - asks about the video as a whole (summary, main points, what it is about)\n"
            "detail - asks about something specific\n\n"
            f"Question: {search_query}"
        ).lower()

        return {
            "search_query": search_query,
            "route": "overview" if "overview" in route else "detail",
        }

    def retrieve(state):
        return {"docs": retriever.invoke(state["search_query"])}

    def grade(state):
        context = "\n\n".join(d.page_content for d in state["docs"])
        verdict = ask_llm(
            "Does the context contain information that helps answer the question, even partly? "
            "Reply with only yes or no.\n\n"
            f"Context:\n{context}\n\nQuestion: {state['search_query']}"
        ).lower()
        return {"relevant": "yes" in verdict}

    def rephrase(state):
        new_query = ask_llm(
            "A search over a video transcript found nothing useful. Rephrase the question with "
            "different words that the speaker might have used. Return only the new question.\n\n"
            f"Question: {state['search_query']}"
        )
        return {"search_query": new_query, "retries": state["retries"] + 1}

    def generate(state):
        context = "\n\n".join(d.page_content for d in state["docs"])
        return reply(ask_llm(
            "You are a helpful assistant. Answer only from the provided transcript context.\n"
            "If the context is insufficient, just say you do not know the answer.\n"
            f"{context}\n"
            f"Question: {state['search_query']}"
        ))

    def overview(state):
        return reply(ask_llm(
            "Answer the question using only this summary and these notes of a video.\n\n"
            f"Summary:\n{summary}\n\nNotes:\n{notes}\n\nQuestion: {state['search_query']}"
        ))

    def not_found(state):
        return {**reply(NOT_FOUND_ANSWER), "docs": []}  # no sources for a non-answer

    # ---- Conditional edges: return the name of the next node ----
    def pick_route(state):
        return "overview" if state["route"] == "overview" else "retrieve"

    def after_grade(state):
        if state["relevant"]:
            return "generate"
        if state["retries"] < MAX_RETRIES:
            return "rephrase"
        return "not_found"

    # ---- Wiring ----
    builder = StateGraph(GraphState)
    builder.add_node("rewrite", rewrite)
    builder.add_node("retrieve", retrieve)
    builder.add_node("grade", grade)
    builder.add_node("rephrase", rephrase)
    builder.add_node("generate", generate)
    builder.add_node("overview", overview)
    builder.add_node("not_found", not_found)

    builder.add_edge(START, "rewrite")
    builder.add_conditional_edges("rewrite", pick_route, ["overview", "retrieve"])
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges("grade", after_grade, ["generate", "rephrase", "not_found"])
    builder.add_edge("rephrase", "retrieve")  # the retry loop
    builder.add_edge("generate", END)
    builder.add_edge("overview", END)
    builder.add_edge("not_found", END)

    # The checkpointer saves the state per thread_id, which gives the bot its memory
    return builder.compile(checkpointer=MemorySaver())