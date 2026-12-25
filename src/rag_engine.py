import re
from datetime import datetime
import ollama
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
from config import LLM_MODEL, TAVILY_API_KEY


def _is_casual_chat(prompt: str) -> bool:
    """Detect simple greetings and conversational messages to skip RAG and web search."""
    cleaned = re.sub(r"[^a-zA-Z\s]", "", prompt).strip().lower()
    greetings = {
        "hi", "hii", "hiii", "hello", "hey", "heyy", "yo", "hola",
        "good morning", "good afternoon", "good evening", "good night",
        "how are you", "whats up", "what is up", "sup",
        "thanks", "thank you", "ok", "okay", "bye", "goodbye", "cool", "nice"
    }
    return cleaned in greetings or (
        len(cleaned.split()) <= 2
        and cleaned.startswith(("hi", "hey", "hello", "thank", "bye"))
    )


def _clean_query(query: str) -> str:
    """Clean conversational filler while keeping entities and key terms intact."""
    q = re.sub(r"\b[a-zA-Z]\b\.?", " ", query)  # Remove single-letter initials like "C."
    q = re.sub(
        r"(?i)\b(who|what|where|when|is|are|was|were|he|she|it|whos|tell|me|about|please|the)\b",
        " ",
        q,
    )
    q = re.sub(r"\s+", " ", q).strip()
    if not q:
        q = query.strip()

    q = re.sub(r"(?i)\bcm\b", "Chief Minister", q)
    q = re.sub(r"(?i)\bpm\b", "Prime Minister", q)
    return q


def _search_tavily(clean_q: str) -> str:
    """Search the web reliably using the Tavily API with advanced depth and current year hint."""
    if not TAVILY_API_KEY or "YOUR_API_KEY_HERE" in TAVILY_API_KEY:
        print("⚠️ [RAG DEBUG] Tavily API key not set in config.py")
        return ""
    try:
        current_year = datetime.now().year
        search_query = clean_q if str(current_year) in clean_q else f"{clean_q} {current_year}"
        client = TavilyClient(api_key=TAVILY_API_KEY)
        res = client.search(
            query=search_query,
            search_depth="advanced",
            max_results=5,
        )
        snippets = [
            f"• {r.get('title', 'Result')}: {r.get('content', '')}"
            for r in res.get("results", [])
            if r.get("content")
        ]
        return "\n".join(snippets).strip()
    except Exception as e:
        print(f"⚠️ [RAG DEBUG] Tavily Search failed: {e}")
        return ""


def _search_wikipedia(query: str) -> str:
    """Fetch concise summary from Wikipedia REST API for entity/factual queries."""
    headers = {"User-Agent": "NexusStrictRAG/1.0 (local-rag-app)"}
    try:
        search_url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "opensearch",
            "search": query,
            "limit": 2,
            "namespace": 0,
            "format": "json",
        }
        res = requests.get(search_url, params=params, headers=headers, timeout=5)
        if res.status_code != 200:
            return ""
        data = res.json()
        titles = data[1] if len(data) > 1 else []
        if not titles:
            return ""

        summaries = []
        for title in titles[:2]:
            slug = requests.utils.quote(title.replace(" ", "_"))
            sum_res = requests.get(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
                headers=headers,
                timeout=5,
            )
            if sum_res.status_code == 200:
                extract = (sum_res.json().get("extract") or "").strip()
                if extract:
                    summaries.append(f"• [{title}] {extract}")
        return "\n".join(summaries).strip()
    except Exception as e:
        print(f"⚠️ [RAG DEBUG] Wikipedia lookup failed: {e}")
        return ""


def _search_bing(clean_q: str) -> str:
    """Scrape Bing organic result blocks (li.b_algo) as a last-resort fallback."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        url = f"https://www.bing.com/search?q={requests.utils.quote(clean_q)}"
        res = requests.get(url, headers=headers, timeout=6)
        if res.status_code != 200:
            return ""
        soup = BeautifulSoup(res.text, "html.parser")
        blocks = soup.select("li.b_algo")
        snippets = []
        for block in blocks[:5]:
            title_el = block.select_one("h2")
            cap_el = block.select_one(".b_caption p, p")
            title = title_el.get_text(" ", strip=True) if title_el else "Result"
            body = cap_el.get_text(" ", strip=True) if cap_el else ""
            if len(body) > 25:
                snippets.append(f"• {title}: {body}")
        return "\n".join(snippets).strip()
    except Exception as e:
        print(f"❌ [RAG DEBUG] Bing Search failed: {e}")
        return ""


def search_google_and_web(query: str) -> tuple[str, str]:
    """Run web fallbacks in order: Tavily -> Wikipedia -> Bing."""
    clean_q = _clean_query(query)
    print(f"\n🔍 [RAG DEBUG] Cleaned search query: '{clean_q}'")

    tavily_text = _search_tavily(clean_q)
    if len(tavily_text) > 25:
        return "Tavily Live Search", tavily_text

    wiki_text = _search_wikipedia(clean_q)
    if len(wiki_text) > 25:
        return "Wikipedia (Fallback)", wiki_text

    bing_text = _search_bing(clean_q)
    if len(bing_text) > 25:
        return "Bing Search (Fallback)", bing_text

    return "", ""


def generate_rag_response(prompt, context, chat_history):
    """Route casual chat directly to LLM; otherwise run Strict RAG -> Web Search fallback."""
    # CASE 0: Normal Greetings & Small Talk -> Direct LLM Reply
    if _is_casual_chat(prompt):
        system_instruction = (
            "You are Nexus, a friendly and helpful local AI assistant. "
            "Reply warmly and briefly to the user's greeting or casual message. "
            "Mention that they can upload a PDF/image for strict document QA or ask any general question."
        )
        api_messages = [{"role": "system", "content": system_instruction}]
        for msg in chat_history[-6:]:
            api_messages.append({"role": msg["role"], "content": msg["content"]})
        api_messages.append({"role": "user", "content": prompt})

        try:
            response = ollama.chat(
                model=LLM_MODEL,
                messages=api_messages,
                options={"temperature": 0.4},
            )
            return response["message"]["content"].strip()
        except Exception:
            return "Hello! I'm Nexus, your Strict RAG Assistant. Upload a document to ask questions from it, or ask me anything general!"

    has_doc_context = bool(context and len(context.strip()) > 15)

    # CASE 1: Uploaded Document Context Available
    if has_doc_context:
        system_instruction = """You are a Rigid Document QA Reader.
CRITICAL RULES:
1. Answer strictly using ONLY the provided DOCUMENT CONTEXT below.
2. Do NOT use outside knowledge or make assumptions.
3. If the answer is not in the document context, reply ONLY with: DOC_NOT_FOUND"""
        user_payload = f"DOCUMENT CONTEXT:\n{context}\n\nUSER QUESTION: {prompt}"

        api_messages = [{"role": "system", "content": system_instruction}]
        for msg in chat_history:
            api_messages.append({"role": msg["role"], "content": msg["content"]})
        api_messages.append({"role": "user", "content": user_payload})

        try:
            response = ollama.chat(
                model=LLM_MODEL,
                messages=api_messages,
                options={"temperature": 0.0},
            )
            answer = response["message"]["content"].strip()
            if answer and "DOC_NOT_FOUND" not in answer:
                return f"📄 **From Uploaded Document:**\n\n{answer}"
        except Exception as e:
            return f"Error communicating with Ollama: {str(e)}"

    # CASE 2: Missing in docs (or no docs indexed) -> explicitly inform + live search
    doc_notice = (
        "ℹ️ **Not in Uploaded Document:** This information was not found in your uploaded documents."
        if has_doc_context
        else "ℹ️ **No Document Context Indexed:** No matching information was found in the vector database."
    )

    source_name, web_context = search_google_and_web(prompt)
    if not web_context:
        return (
            f"{doc_notice}\n\n"
            "⚠️ **Info Not Found:** Live search also returned no usable results. "
            "Response blocked to prevent hallucination."
        )

    system_instruction = """You are a Search-Grounded Assistant.
CRITICAL RULES:
1. Summarize and answer strictly using ONLY the SEARCH CONTEXT below.
2. Do NOT invent or extrapolate facts outside the search context.
3. If the exact answer is missing from the search context, state clearly what is missing."""
    user_payload = f"SEARCH CONTEXT:\n{web_context}\n\nUSER QUESTION: {prompt}"

    api_messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_payload},
    ]

    try:
        response = ollama.chat(
            model=LLM_MODEL,
            messages=api_messages,
            options={"temperature": 0.0},
        )
        llm_reply = response["message"]["content"].strip()
        return f"{doc_notice}\n\n🌐 **{source_name}:**\n\n{llm_reply}"
    except Exception:
        return f"{doc_notice}\n\n🌐 **{source_name} (Raw Snippets - Ollama Offline):**\n\n{web_context}"
