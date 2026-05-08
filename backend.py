from typing import List, TypedDict
import json
import re
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()

# Parse JSON from LLM response
def parse_json_from_response(response_text: str) -> dict:
    json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except:
            pass
    return {}

docs = PyPDFLoader("Alishbah_SOC_Project.pdf").load()

chunks = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150).split_documents(docs)

for d in chunks:
    d.page_content = d.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")

embeddings = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
)
vector_store = Chroma.from_documents(chunks, embeddings)
retriever = vector_store.as_retriever(
    search_type='mmr',
    search_kwargs={'k': 4, 'fetch_k': 20, 'lambda_mult': 0.5}
)

llm = ChatGroq(model="openai/gpt-oss-120b")

class State(TypedDict):
    question: str
    docs: List[Document]
    good_docs: List[Document]
    verdict: str
    reason: str
    web_docs: List[Document]
    web_query: str
    strips: List[str]
    kept_strips: List[str]
    refined_context: str
    answer: str

def retrieve(state):
    q = state["question"]
    return {"docs": retriever.invoke(q)}

# --------- NO MORE with_structured_output ---------

doc_eval_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict retrieval evaluator for RAG.\n"
     "You will be given ONE retrieved chunk and a question.\n"
     "Return ONLY a JSON object: {{\"score\": 0.5, \"reason\": \"explanation\"}}\n"
     "Score must be a NUMBER between 0.0 and 1.0 (not a string).\n"
     "- 1.0: chunk alone is sufficient to answer fully/mostly\n"
     "- 0.0: chunk is irrelevant\n"
     "Be conservative with high scores.\n"
     "Output ONLY the JSON, no other text."),
    ("human", "Question: {question}\n\nChunk:\n{chunk}"),
])

UP_TH = 0.7
LW_TH = 0.3

def eval_each_doc(state: State):
    docs = state['docs']
    scores: List[float] = []
    good_docs: List[Document] = []
    reasons: List[str] = []
    
    for d in docs:
        # USE llm.invoke DIRECTLY - NOT a chain with structured output
        response = llm.invoke(
            doc_eval_prompt.format_messages(
                question=state['question'],
                chunk=d.page_content[:2000]
            )
        )
        parsed = parse_json_from_response(response.content)
        score_val = float(parsed.get('score', 0.0))
        reason_val = str(parsed.get('reason', ''))
        
        scores.append(score_val)
        reasons.append(reason_val)
        
        if score_val > LW_TH:
            good_docs.append(d)
    
    if any(s > UP_TH for s in scores):
        return {
            "good_docs": good_docs,
            "verdict": "CORRECT",
            "reason": f"At least one retrieved chunk scored > {UP_TH}.",
        }
    if len(scores) > 0 and all(s < LW_TH for s in scores):
        return {
            "good_docs": [],
            "verdict": "INCORRECT",
            "reason": f"All retrieved chunks scored < {LW_TH}.",
        }
    return {
        "good_docs": good_docs,
        "verdict": "AMBIGUOUS",
        "reason": f"No chunk scored > {UP_TH}, but not all were < {LW_TH}.",
    }


rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user question into a web search query composed of keywords.\n"
     "Return ONLY a JSON object: {{\"query\": \"your search query\"}}\n"
     "Rules:\n"
     "- Keep it short (6-14 words).\n"
     "- Add something meaningful for better web search.\n"
     "- Do NOT answer the question.\n"
     "- Output ONLY the JSON, no other text."),
    ("human", "Question: {question}"),
])

def query_rewrite(state: State):
    query = state['question']
    # USE llm.invoke DIRECTLY
    response = llm.invoke(rewrite_prompt.format_messages(question=query))
    parsed = parse_json_from_response(response.content)
    return {'web_query': parsed.get('query', query)}

tool = TavilySearchResults(max_results=3)

def web_search(state: State):
    query = state.get("web_query") or state["question"]
    results = tool.invoke({'query': query})
    web_docs = []
    for r in results:
        content = r.get('content', "")
        title = r.get('title', "")
        url = r.get('url', "")
        text = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"
        web_docs.append(Document(page_content=text, metadata={"url": url, "title": title}))
    return {'web_docs': web_docs}

def decompose_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]

filter_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict relevance filter.\n"
     "Return ONLY a JSON object: {{\"keep\": true}} or {{\"keep\": false}}\n"
     "Use ONLY the sentence. The 'keep' value must be a boolean (true/false), not a string.\n"
     "Output ONLY the JSON, no other text."),
    ("human", "Question: {question}\n\nSentence:\n{sentence}"),
])


def refine(state: State) -> State:
    q = state["question"]

    if state.get("verdict") == "CORRECT":
        docs_to_use = state["good_docs"]
    elif state.get("verdict") == "INCORRECT":
        docs_to_use = state["web_docs"]
    else:
        docs_to_use = state["good_docs"] + state["web_docs"]

    context = "\n\n".join(d.page_content for d in docs_to_use).strip()
    
    # FOR INCORRECT: Skip sentence filtering, use raw context directly
    if state.get("verdict") == "INCORRECT":
        # Just use the raw web context, limit to avoid token issues
        refined_context = context
        return {
            "strips": [],
            "kept_strips": [],
            "refined_context": refined_context,
        }
    
    # Original logic for CORRECT and AMBIGUOUS
    strips = decompose_to_sentences(context)
    kept: List[str] = []
    for s in strips:
        response = llm.invoke(filter_prompt.format_messages(question=q, sentence=s))
        parsed = parse_json_from_response(response.content)
        keep_val = parsed.get('keep', False)
        if isinstance(keep_val, str):
            keep_val = keep_val.lower() == 'true'
        if keep_val:
            kept.append(s)

    refined_context = "\n".join(kept).strip()
    return {
        "strips": strips,
        "kept_strips": kept,
        "refined_context": refined_context,
    }

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer only from the context. If not in context, say you don't know."),
    ("human", "Question: {question}\n\nContext:\n{context}"),
])

def generate(state):
    out = (prompt | llm).invoke({
        "question": state["question"],
        "context": state['refined_context']
    })
    return {"answer": out.content}

def route_after_eval(state: State) -> str:
    if state["verdict"] == "CORRECT":
        return "refine"
    else:
        return "query_rewrite"

g = StateGraph(State)
g.add_node("retrieve", retrieve)
g.add_node("eval_each_doc", eval_each_doc)
g.add_node("refine", refine)
g.add_node("generate", generate)
g.add_node('query_rewrite', query_rewrite)
g.add_node("web_search", web_search)

g.add_edge(START, "retrieve")
g.add_edge("retrieve", "eval_each_doc")
g.add_conditional_edges(
    "eval_each_doc",
    route_after_eval,
    {"refine": "refine", "query_rewrite": "query_rewrite"}
)
g.add_edge("query_rewrite", "web_search")
g.add_edge("web_search", "refine")
g.add_edge("refine", "generate")
g.add_edge("generate", END)

app = g.compile()

if __name__ == "__main__":
    res = app.invoke({"question": "Social Media's impact on youth and most used social media app in 2025 and 2026"})
    print(res["answer"])
    print("\n\nVERDICT:", res["verdict"])
    print("REASON:", res["reason"])
    print("\nOUTPUT:\n", res["answer"])

    print(res['docs'][0].page_content)
    print('*'*100)
    print(res['docs'][1].page_content)
    print('*'*100)
    print(res['docs'][2].page_content)
    print('*'*100)
    print(res['docs'][3].page_content)

    print(res['web_docs'])
    print("\n\n", res['web_query'])
    print("\n\n", res['refined_context'])
    print("\n\n", res['answer'])