"""Optional live news lookup via Tavily API (kept strictly separate from GR citations)."""

import os
from typing import Any, Dict, List

from dotenv import load_dotenv

load_dotenv()


def fetch_recent_news(query: str, max_results: int = 3) -> List[Dict[str, Any]]:
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return [{"error": "TAVILY_API_KEY is not set in .env"}]

    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=api_key)
        scoped_query = f"Maharashtra {query}" if "maharashtra" not in query.lower() else query
        resp = client.search(
            query=scoped_query,
            topic="news",
            time_range="month",
            search_depth="basic",
            max_results=max_results,
        )
        items = []
        for r in resp.get("results", []):
            items.append(
                {
                    "title": r.get("title", "Untitled"),
                    "url": r.get("url", ""),
                    "published_date": r.get("published_date") or "Recent",
                    "snippet": (r.get("content") or "")[:280],
                }
            )
        return items
    except Exception as exc:
        return [{"error": f"Tavily news lookup failed: {exc}"}]
