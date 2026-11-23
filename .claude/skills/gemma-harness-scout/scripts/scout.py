"""Search public discussions for leads on Gemma and agent harnesses."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html import unescape
from http.client import HTTPException
import json
import re
import sys
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


FORUMS = {
    "hf": "https://discuss.huggingface.co",
    "vllm": "https://discuss.vllm.ai",
    "pytorch": "https://discuss.pytorch.org",
    "python": "https://discuss.python.org",
}
SOURCES = ("github", "hn", "stackoverflow", *FORUMS)


def get_json(endpoint, **params):
    url = endpoint + "?" + urlencode(params)
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "gemma-harness-scout/1"})
    with urlopen(request, timeout=12) as response:
        return json.load(response)


def plain(value):
    # Preserve model delimiters such as <tool_call> in parser bug reports.
    markup = r"</?(?:p|br|a|pre|code|em|strong|b|i|span|mark|blockquote|ul|ol|li)(?:\s[^>]*)?/?>"
    return " ".join(unescape(re.sub(markup, " ", value or "", flags=re.I)).split())


def hit(title, url, date, excerpt=""):
    return {"title": plain(title), "url": url, "date": date[:10], "excerpt": plain(excerpt)[:320]}


def github(query, limit):
    data = get_json("https://api.github.com/search/issues", q=query, per_page=limit)
    results = [hit(row["title"], row["html_url"], row["created_at"], row.get("body"))
               for row in data["items"]]
    note = "GitHub flagged this search as incomplete." if data.get("incomplete_results") else None
    return results, note


def hacker_news(query, limit):
    data = get_json("https://hn.algolia.com/api/v1/search", query=query,
                    tags="(story,comment)", hitsPerPage=limit)
    results = []
    for row in data["hits"]:
        title = row.get("title") or row.get("story_title") or "Hacker News comment"
        discussion = "https://news.ycombinator.com/item?id=" + row["objectID"]
        item = hit(title, discussion, row["created_at"], row.get("comment_text") or row.get("story_text"))
        if row.get("url"):
            item["linked_url"] = row["url"]
        results.append(item)
    return results, None


def stack_overflow(query, limit):
    data = get_json("https://api.stackexchange.com/2.3/search/advanced", site="stackoverflow",
                    q=query, pagesize=limit, sort="relevance")
    results = []
    for row in data["items"]:
        date = datetime.fromtimestamp(row["creation_date"], timezone.utc).date().isoformat()
        results.append(hit(row["title"], row["link"], date))
    return results, None


def discourse(host, query, limit):
    data = get_json(host + "/search.json", q=query)
    error = data.get("grouped_search_result", {}).get("error")
    if error:
        raise ValueError(str(error))
    # Discourse omits topics on a successful search with no matching posts.
    topics = {t["id"]: t for t in data.get("topics", [])}
    results = []
    used = set()
    for post in data["posts"]:
        topic_id = post["topic_id"]
        if topic_id in used:
            continue
        topic = topics.get(topic_id, {})
        url = f"{host}/t/{topic_id}/{post['post_number']}"
        results.append(hit(topic.get("title", f"Topic {topic_id}"), url, post["created_at"], post.get("blurb")))
        used.add(topic_id)
    for topic_id, topic in topics.items():
        if topic_id not in used:
            results.append(hit(topic["title"], f"{host}/t/{topic_id}", topic["created_at"]))
    return results[:limit], None


def search(source, query, limit):
    try:
        if source in FORUMS:
            results, note = discourse(FORUMS[source], query, limit)
        else:
            fetch = {"github": github, "hn": hacker_news, "stackoverflow": stack_overflow}
            results, note = fetch[source](query, limit)
    except HTTPError as exc:
        return {"source": source, "status": "unavailable", "error": f"HTTP {exc.code}: {exc.reason}"}
    except (OSError, HTTPException, ValueError, KeyError, TypeError) as exc:
        return {"source": source, "status": "unavailable", "error": str(exc)}
    report = {"source": source, "status": "ok" if results else "empty", "results": results}
    if note:
        report["note"] = note
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="public search terms")
    parser.add_argument("--source", choices=SOURCES, action="append",
                        help="repeat to select several sources (default: all)")
    parser.add_argument("--limit", type=int, default=5, metavar="1..20", help="maximum results per source")
    args = parser.parse_args()
    query = args.query.strip()
    if not query or not 1 <= args.limit <= 20:
        parser.error("supply a nonempty query and a limit between 1 and 20")
    sources = list(dict.fromkeys(args.source or SOURCES))
    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        futures = [pool.submit(search, source, query, args.limit) for source in sources]
        reports = [future.result() for future in futures]
    print(json.dumps({"query": query, "sources": reports}, indent=2, ensure_ascii=False))
    return 1 if all(r["status"] == "unavailable" for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
