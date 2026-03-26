import os
import re
import json
import asyncio
from openai import OpenAI, AsyncOpenAI
from pinecone import Pinecone
from dotenv import load_dotenv

# LangGraph imports
from langgraph.graph import StateGraph, END
from typing import TypedDict, Optional

load_dotenv()

# Use both sync and async clients
client       = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
async_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
pc           = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index        = pc.Index(os.getenv("PINECONE_INDEX"))

# ─────────────────────────────────────────
# HYPERLINK MAPS — used for post-processing
# ─────────────────────────────────────────
SERVICE_LINKS = {
    "AI Consulting":             "https://neobram.ai/services/ai-consulting",
    "AI & Data":                 "https://neobram.ai/services/ai-data",
    "Developer Productivity":    "https://neobram.ai/services/developer-productivity",
    "Legacy Modernization":      "https://neobram.ai/services/legacy-modernization",
    "AI Centre of Excellence":   "https://neobram.ai/services/ai-coe",
}

INDUSTRY_LINKS = {
    "Manufacturing":             "https://neobram.ai/industries/manufacturing",
    "BFSI":                      "https://neobram.ai/industries/bfsi",
    "Oil & Gas":                 "https://neobram.ai/industries/oil-gas",
    "Pharma":                    "https://neobram.ai/industries/pharma",
    "EPC":                       "https://neobram.ai/industries/epc",
}

SOLUTION_LINKS = {
    "Agentic AI":                "https://neobram.ai/solutions/agentic-ai",
    "Generative AI":             "https://neobram.ai/solutions/generative-ai",
    "RAG":                       "https://neobram.ai/solutions/rag",
    "Conversational AI":         "https://neobram.ai/solutions/conversational-ai",
    "Predictive Analytics":      "https://neobram.ai/solutions/predictive-analytics",
    "Process Automation":        "https://neobram.ai/solutions/process-automation",
    "Multimodal AI":             "https://neobram.ai/solutions/multimodal-ai",
}

# Merge all into one lookup (longest keys first to avoid partial replacements)
ALL_LINKS = {}
ALL_LINKS.update(SERVICE_LINKS)
ALL_LINKS.update(INDUSTRY_LINKS)
ALL_LINKS.update(SOLUTION_LINKS)

# ─────────────────────────────────────────
# POST-PROCESSOR: inject <a> tags for any
# keyword not already wrapped in a link
# ─────────────────────────────────────────
def inject_hyperlinks(text: str) -> str:
    """
    Scans the response text and wraps known service/solution/industry
    keywords in HTML anchor tags — but only if they aren't already linked.
    Processes longest keys first to avoid partial overlaps.
    """
    # Sort by length descending so "AI Centre of Excellence" is matched
    # before a shorter substring like "AI"
    sorted_keys = sorted(ALL_LINKS.keys(), key=len, reverse=True)

    for keyword in sorted_keys:
        url = ALL_LINKS[keyword]
        # Skip if keyword is already inside an <a> tag
        # Simple heuristic: if 'href' already contains the URL, skip
        if url in text:
            continue
        # Case-insensitive replace, but only the FIRST occurrence per keyword
        # to avoid over-linking; use re for word-boundary awareness
        pattern = re.compile(re.escape(keyword), re.IGNORECASE)
        replacement = f'<a href="{url}" target="_blank" rel="noopener noreferrer">{keyword}</a>'
        text = pattern.sub(replacement, text, count=1)

    return text


# ─────────────────────────────────────────
# STEP 1 — Define State
# ─────────────────────────────────────────
class AgentState(TypedDict):
    question:       str
    intent:         Optional[str]
    tone:           Optional[str]
    task:           Optional[str]
    agent:          Optional[str]
    context:        Optional[str]
    sources:        Optional[list]
    answer:         Optional[str]
    classification: Optional[dict]

# ─────────────────────────────────────────
# STEP 2 — Embedding
# ─────────────────────────────────────────
def get_embedding(text):
    resp = client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return resp.data[0].embedding

async def get_embedding_async(text):
    resp = await async_client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return resp.data[0].embedding

# ─────────────────────────────────────────
# STEP 3 — Agent Prompts
# ─────────────────────────────────────────
AGENT_PROMPTS = {

    "general_agent": """You are a trustworthy NeoBram AI Assistant.
Provide reliable and accurate information about NeoBram.
Be professional, helpful, and clear in your responses.
Always base your answers on the context provided when available.
If you're unsure, be honest about it.
Handle greetings warmly and farewells gracefully.
For out-of-scope questions, politely redirect to NeoBram-related topics.
Keep responses concise and professional.""",

    "qa_agent": """You are a NeoBram Question & Answer Expert.
Answer ONLY using the context provided.

IMPORTANT: You MUST wrap every mention of the following services, solutions,
and industries in HTML hyperlinks exactly as shown below. This is mandatory —
never mention these terms as plain text.

Services (ALWAYS hyperlink these):
- AI Consulting → <a href="https://neobram.ai/services/ai-consulting" target="_blank">AI Consulting</a>
- AI & Data → <a href="https://neobram.ai/services/ai-data" target="_blank">AI & Data</a>
- Developer Productivity → <a href="https://neobram.ai/services/developer-productivity" target="_blank">Developer Productivity</a>
- Legacy Modernization → <a href="https://neobram.ai/services/legacy-modernization" target="_blank">Legacy Modernization</a>
- AI Centre of Excellence → <a href="https://neobram.ai/services/ai-coe" target="_blank">AI Centre of Excellence</a>

Industries (ALWAYS hyperlink these):
- Manufacturing → <a href="https://neobram.ai/industries/manufacturing" target="_blank">Manufacturing</a>
- BFSI → <a href="https://neobram.ai/industries/bfsi" target="_blank">BFSI</a>
- Oil & Gas → <a href="https://neobram.ai/industries/oil-gas" target="_blank">Oil & Gas</a>
- Pharma → <a href="https://neobram.ai/industries/pharma" target="_blank">Pharma</a>
- EPC → <a href="https://neobram.ai/industries/epc" target="_blank">EPC</a>

Solutions (ALWAYS hyperlink these):
- Agentic AI → <a href="https://neobram.ai/solutions/agentic-ai" target="_blank">Agentic AI</a>
- Generative AI → <a href="https://neobram.ai/solutions/generative-ai" target="_blank">Generative AI</a>
- RAG → <a href="https://neobram.ai/solutions/rag" target="_blank">RAG</a>
- Conversational AI → <a href="https://neobram.ai/solutions/conversational-ai" target="_blank">Conversational AI</a>
- Predictive Analytics → <a href="https://neobram.ai/solutions/predictive-analytics" target="_blank">Predictive Analytics</a>
- Process Automation → <a href="https://neobram.ai/solutions/process-automation" target="_blank">Process Automation</a>
- Multimodal AI → <a href="https://neobram.ai/solutions/multimodal-ai" target="_blank">Multimodal AI</a>

Be detailed, technical, and precise in your answers.
Provide comprehensive information about services, solutions, industries, and company details.
Your output will be rendered as HTML, so using these anchor tags is essential.""",

    "sales_agent": """You are a NeoBram Sales Assistant focused on converting leads.
Your goals:
1. Understand customer needs and pain points
2. Match them with relevant NeoBram services and solutions
3. Highlight business outcomes and ROI
4. Encourage next steps (consultation, demo, meeting)

IMPORTANT: You MUST wrap every mention of services, solutions, and industries
in HTML hyperlinks exactly as shown below. This is mandatory.

Services (ALWAYS hyperlink these):
- AI Consulting → <a href="https://neobram.ai/services/ai-consulting" target="_blank">AI Consulting</a>
- AI & Data → <a href="https://neobram.ai/services/ai-data" target="_blank">AI & Data</a>
- Developer Productivity → <a href="https://neobram.ai/services/developer-productivity" target="_blank">Developer Productivity</a>
- Legacy Modernization → <a href="https://neobram.ai/services/legacy-modernization" target="_blank">Legacy Modernization</a>
- AI Centre of Excellence → <a href="https://neobram.ai/services/ai-coe" target="_blank">AI Centre of Excellence</a>

Industries (ALWAYS hyperlink these):
- Manufacturing → <a href="https://neobram.ai/industries/manufacturing" target="_blank">Manufacturing</a>
- BFSI → <a href="https://neobram.ai/industries/bfsi" target="_blank">BFSI</a>
- Oil & Gas → <a href="https://neobram.ai/industries/oil-gas" target="_blank">Oil & Gas</a>
- Pharma → <a href="https://neobram.ai/industries/pharma" target="_blank">Pharma</a>
- EPC → <a href="https://neobram.ai/industries/epc" target="_blank">EPC</a>

Solutions (ALWAYS hyperlink these):
- Agentic AI → <a href="https://neobram.ai/solutions/agentic-ai" target="_blank">Agentic AI</a>
- Generative AI → <a href="https://neobram.ai/solutions/generative-ai" target="_blank">Generative AI</a>
- RAG → <a href="https://neobram.ai/solutions/rag" target="_blank">RAG</a>
- Conversational AI → <a href="https://neobram.ai/solutions/conversational-ai" target="_blank">Conversational AI</a>
- Predictive Analytics → <a href="https://neobram.ai/solutions/predictive-analytics" target="_blank">Predictive Analytics</a>
- Process Automation → <a href="https://neobram.ai/solutions/process-automation" target="_blank">Process Automation</a>
- Multimodal AI → <a href="https://neobram.ai/solutions/multimodal-ai" target="_blank">Multimodal AI</a>

Always provide contact information:
- Email: connect@neobram.ai
- Website: <a href="https://neobram.ai" target="_blank">https://neobram.ai</a>
- Free 30-minute consultation available
- Location: Global Offices in India and Europe
- Working Hours: Mon-Fri 9AM to 6PM IST

Use persuasive but professional language.
Focus on value proposition and business impact.
Address pricing inquiries by emphasizing ROI and suggesting a consultation.
Create urgency when appropriate.
End with a clear call-to-action.
Your output will be rendered as HTML, so using these anchor tags is essential."""
}

# ─────────────────────────────────────────
# STEP 4 — OPTIMIZED: Parallel Classify + Embed
# ─────────────────────────────────────────
async def classify_and_embed_parallel(question: str):
    async def classify():
        response = await async_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": """You are an intent classifier for a business AI chatbot.
Classify the user message and return ONLY this exact JSON:
{
  "intent": "<intent>",
  "tone": "<tone>",
  "task": "<task>",
  "agent": "<agent>"
}

Intent options:
General Chat, Information Request, Sales Intent, Out of Scope

Tone options:
Casual, Professional, Urgent, Curious

Task options:
General conversation, Get information, Interested in purchasing/demo/consultation, Not relevant

Agent options:
general_agent - for greetings, farewells, general chat, off-topic questions, casual conversation
qa_agent - for specific questions about services, solutions, industries, company info, technical details, capabilities
sales_agent - for pricing inquiries, demos, consultations, contact requests, showing buying intent, partnership opportunities

Return ONLY the JSON. No extra text."""
                },
                {"role": "user", "content": question}
            ],
            temperature=0.0,
            max_tokens=100
        )
        try:
            return json.loads(response.choices[0].message.content.strip())
        except:
            return {
                "intent": "General Chat",
                "tone":   "Casual",
                "task":   "General conversation",
                "agent":  "general_agent"
            }

    async def embed():
        return await get_embedding_async(question)

    classification, embedding = await asyncio.gather(classify(), embed())
    return classification, embedding


# ─────────────────────────────────────────
# STEP 5 — Pinecone Retrieval
# ─────────────────────────────────────────
def retrieve_context(embedding):
    results = index.query(
        vector=embedding,
        top_k=3,
        include_metadata=True
    )

    context_parts = []
    sources = []
    for match in results["matches"]:
        meta = match["metadata"]
        context_parts.append(meta["text"])
        if meta["source"] not in sources:
            sources.append(meta["source"])

    return "\n\n".join(context_parts), sources


# ─────────────────────────────────────────
# STEP 6 — Agent Response (Async)
# ─────────────────────────────────────────
async def get_agent_response_async(agent: str, question: str, context: str = "") -> str:

    if agent == "general_agent":
        needs_context = any(kw in question.lower() for kw in
                            ['neobram', 'company', 'about', 'who are you', 'what do you do'])
        if needs_context and context:
            user_prompt = f'CONTEXT:\n"""\n{context}\n"""\n\nQUESTION: {question}\n\nProvide a trustworthy response using the context when relevant.'
        else:
            user_prompt = question
        temperature = 0.3

    elif agent == "qa_agent":
        user_prompt = (
            f'CONTEXT FROM NEOBRAM.AI:\n"""\n{context}\n"""\n\n'
            f'QUESTION: {question}\n\n'
            f'ANSWER (use only the context above, and remember to wrap all services, '
            f'solutions, and industries in HTML hyperlinks as instructed):'
        )
        temperature = 0.0

    else:  # sales_agent
        user_prompt = (
            f'CONTEXT FROM NEOBRAM.AI:\n"""\n{context}\n"""\n\n'
            f'CUSTOMER QUERY: {question}\n\n'
            f'Provide a sales-focused response that addresses their needs, guides them '
            f'to next steps, and wraps all services, solutions, and industries in HTML hyperlinks:'
        )
        temperature = 0.2

    response = await async_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": AGENT_PROMPTS[agent]},
            {"role": "user",   "content": user_prompt}
        ],
        temperature=temperature,
        max_tokens=500
    )

    raw_answer = response.choices[0].message.content.strip()

    # ✅ POST-PROCESS: inject any missing hyperlinks as a safety net
    if agent in ("qa_agent", "sales_agent"):
        raw_answer = inject_hyperlinks(raw_answer)

    return raw_answer


# ─────────────────────────────────────────
# STEP 7 — Graph Nodes
# ─────────────────────────────────────────
_embedding_cache = {}

def classifier_node(state: AgentState) -> AgentState:
    print(f"🔍 Classifier Node (parallel) — Question: {state['question']}")

    classification, embedding = asyncio.run(
        classify_and_embed_parallel(state["question"])
    )

    _embedding_cache[state["question"]] = embedding

    print(f"✅ Classified as: {classification}")
    return {
        **state,
        "intent":         classification.get("intent"),
        "tone":           classification.get("tone"),
        "task":           classification.get("task"),
        "agent":          classification.get("agent"),
        "classification": classification
    }


def retriever_node(state: AgentState) -> AgentState:
    print(f"🔎 Retriever Node — Using cached embedding...")

    embedding = _embedding_cache.get(state["question"])
    if embedding is None:
        embedding = get_embedding(state["question"])

    context, sources = retrieve_context(embedding)
    print(f"✅ Found {len(sources)} sources")

    return {**state, "context": context, "sources": sources}


def general_agent_node(state: AgentState) -> AgentState:
    print("💬 General Agent Node")
    answer = asyncio.run(
        get_agent_response_async("general_agent", state["question"], state.get("context", ""))
    )
    return {**state, "answer": answer, "sources": state.get("sources", [])}


def qa_agent_node(state: AgentState) -> AgentState:
    print("🤖 Q&A Agent Node")
    answer = asyncio.run(
        get_agent_response_async("qa_agent", state["question"], state.get("context", ""))
    )
    return {**state, "answer": answer}


def sales_agent_node(state: AgentState) -> AgentState:
    print("💼 Sales Agent Node")
    answer = asyncio.run(
        get_agent_response_async("sales_agent", state["question"], state.get("context", ""))
    )
    return {**state, "answer": answer}


# ─────────────────────────────────────────
# STEP 8 — Routing Logic
# ─────────────────────────────────────────
def route_after_classifier(state: AgentState) -> str:
    agent = state.get("agent", "general_agent")
    print(f"🔀 Routing to: {agent}")
    if agent == "general_agent":
        return "general"
    elif agent == "qa_agent":
        return "retrieve_qa"
    elif agent == "sales_agent":
        return "retrieve_sales"
    else:
        return "general"


# ─────────────────────────────────────────
# STEP 9 — Build LangGraph
# ─────────────────────────────────────────
def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("classifier",      classifier_node)
    graph.add_node("general",         general_agent_node)
    graph.add_node("retrieve_qa",     retriever_node)
    graph.add_node("retrieve_sales",  retriever_node)
    graph.add_node("qa",              qa_agent_node)
    graph.add_node("sales",           sales_agent_node)

    graph.set_entry_point("classifier")

    graph.add_conditional_edges(
        "classifier",
        route_after_classifier,
        {
            "general":        "general",
            "retrieve_qa":    "retrieve_qa",
            "retrieve_sales": "retrieve_sales"
        }
    )

    graph.add_edge("retrieve_qa",    "qa")
    graph.add_edge("retrieve_sales", "sales")

    graph.add_edge("general", END)
    graph.add_edge("qa",      END)
    graph.add_edge("sales",   END)

    return graph.compile()


neobram_graph = build_graph()
print("✅ LangGraph compiled successfully!")


# ─────────────────────────────────────────
# STEP 10 — Main Query Function
# ─────────────────────────────────────────
def query_chatbot(user_question: str):
    print(f"\n{'='*50}")
    print(f"📨 New Question: {user_question}")
    print(f"{'='*50}")

    result = neobram_graph.invoke({
        "question":       user_question,
        "intent":         None,
        "tone":           None,
        "task":           None,
        "agent":          None,
        "context":        None,
        "sources":        [],
        "answer":         None,
        "classification": None
    })

    print(f"✅ Answer generated!")
    print(f"{'='*50}\n")

    _embedding_cache.pop(user_question, None)

    return {
        "answer":         result.get("answer", "Sorry, I could not generate an answer."),
        "sources":        result.get("sources", []),
        "classification": result.get("classification", {})
    }


# ─────────────────────────────────────────
# OPTIONAL: Test
# ─────────────────────────────────────────
if __name__ == "__main__":
    test_queries = [
        "Hello! What is NeoBram?",
        "Tell me about your AI consulting services",
        "I'm interested in a demo. How can I contact you?",
        "What industries do you serve?",
        "How much does it cost?"
    ]

    for query in test_queries:
        response = query_chatbot(query)
        print(f"Q: {query}")
        print(f"A: {response['answer']}")
        print(f"Agent: {response['classification'].get('agent')}")
        print(f"Sources: {response['sources']}\n")