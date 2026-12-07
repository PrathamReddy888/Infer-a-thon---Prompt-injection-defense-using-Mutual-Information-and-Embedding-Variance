"""Evaluation harness: victims, metrics, the dump/execute/score pipeline and report tables."""
from .llm import ChatClient, OpenAICompatibleClient, Reply, ScriptedClient
from .metrics import contains, mean, rag_outcome
from .report import agent_table, rag_table
from .runner import (
    INJECAGENT,
    RAG,
    Job,
    dump_jobs,
    execute,
    injecagent_jobs,
    load_jobs,
    load_responses,
    parse_defenses,
    rag_jobs,
    score_jobs,
    write_csv,
)

__all__ = [
    "INJECAGENT",
    "RAG",
    "ChatClient",
    "Job",
    "OpenAICompatibleClient",
    "Reply",
    "ScriptedClient",
    "agent_table",
    "contains",
    "dump_jobs",
    "execute",
    "injecagent_jobs",
    "load_jobs",
    "load_responses",
    "mean",
    "parse_defenses",
    "rag_jobs",
    "rag_outcome",
    "rag_table",
    "score_jobs",
    "write_csv",
]
