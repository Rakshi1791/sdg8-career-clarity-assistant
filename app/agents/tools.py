from langchain_core.tools import tool
from ddgs import DDGS

from app.retrieval.retriever import get_retriever


@tool
def search_knowledge_base(question: str) -> str:
    """
    Search the internal career and job-market knowledge base for
    uploaded job descriptions, role-responsibility breakdowns,
    skill frameworks, and alumni or employee reports.

    Use this tool first when a graduate asks about a specific job title,
    daily responsibilities, or core vs. preferred skills.
    """

    retriever = get_retriever()

    documents = retriever.invoke(question)

    if not documents:
        return (
            "No relevant job role or skill information was found "
            "in the internal knowledge base."
        )

    results = []

    for document in documents:

        source = document.metadata.get(
            "source",
            "Unknown source"
        )

        page = document.metadata.get(
            "page",
            "Unknown page"
        )

        results.append(
            f"""
Source: {source}
Page: {page}

Content:
{document.page_content}
"""
        )

    return "\n\n".join(results)


@tool
def web_search(query: str) -> str:
    """
    Search the public web using DuckDuckGo for current job market trends,
    real-world day-in-the-life role expectations, and industry skill
    comparisons not available in the internal knowledge base.

    Use this tool for live hiring expectations, emerging tools, or
    comparing how different companies define the same job title.
    """

    try:
        results = DDGS().text(
            query,
            max_results=5
        )

        if not results:
            return "No relevant web search results were found."

        formatted_results = []

        for result in results:

            title = result.get(
                "title",
                "No title"
            )

            body = result.get(
                "body",
                "No description"
            )

            url = result.get(
                "href",
                ""
            )

            formatted_results.append(
                f"""
Title: {title}

Description:
{body}

URL:
{url}
"""
            )

        return "\n\n".join(formatted_results)

    except Exception as e:
        return f"Web search failed: {str(e)}"