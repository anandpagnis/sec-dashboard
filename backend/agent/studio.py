"""The plan-execute-write graph for LangGraph Studio, which shows each step as it runs.

    pip install "langgraph-cli[inmem]"     # optional, not in requirements
    cd backend && langgraph dev            # opens Studio in the browser

Studio supplies its own conversation memory, so no checkpointer is set here.
"""

from db import Database
from db.database import EmbeddingStore
from rag import FilingRAG
from sec_client import SECClient

from .llm import AgentConfig, chat_model_from_env
from .planner import build_planner_graph
from .store import SECFilingStore, SQLiteFilingStore
from .toolkit import FilingToolkit


def make_graph():
    db = Database()
    toolkit = FilingToolkit(SQLiteFilingStore(SECFilingStore(), db), FilingRAG(SECClient(), EmbeddingStore(db)))
    return build_planner_graph(chat_model_from_env(), toolkit, AgentConfig.from_env())


graph = make_graph()
