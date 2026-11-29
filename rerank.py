"""
Chon reranker theo RERANKER_BACKEND:

  - "jina"  : goi API Jina Reranker (jina-reranker-v2-base-multilingual, ho tro
              tieng Viet). ~0.3-1s/cau, khong can GPU, tra phi theo token.
              Can JINA_API_KEY.
  - "local" : SentenceTransformerRerank chay tai may (mac dinh BAAI/bge-reranker-v2-m3).
              Chinh xac nhung tren CPU mat hang chuc giay - CHI dung khi co GPU,
              hoac doi RERANKER_MODEL sang model nho hon.
  - "none"  : bo qua rerank, chi cat top_n theo diem fusion. Nhanh nhat.

Mac dinh: "jina" neu co JINA_API_KEY, nguoc lai "none" - de he thong KHONG bao
gio mac ket 37 giay/cau tren VPS khong co GPU.

RERANK_CANDIDATES gioi han so ung vien dua vao reranker (truoc day 15) - chi
phi rerank ti le thuan voi so ung vien.
"""

import os
from typing import List, Optional

import httpx
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle

RERANKER_TOP_N = int(os.getenv("RERANKER_TOP_N", "4"))
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "10"))


class TopNOnly(BaseNodePostprocessor):
    top_n: int = 4

    def _postprocess_nodes(self, nodes: List[NodeWithScore], query_bundle: Optional[QueryBundle] = None):
        return nodes[: self.top_n]

    @classmethod
    def class_name(cls) -> str:
        return "TopNOnly"


class JinaRerank(BaseNodePostprocessor):
    top_n: int = 4
    candidates: int = 10
    model: str = "jina-reranker-v2-base-multilingual"
    api_key: str = ""
    timeout: float = 8.0
    api_url: str = "https://api.jina.ai/v1/rerank"

    def _postprocess_nodes(self, nodes: List[NodeWithScore], query_bundle: Optional[QueryBundle] = None):
        if not nodes or query_bundle is None:
            return nodes[: self.top_n]
        cands = nodes[: self.candidates]
        docs = [n.node.get_content(metadata_mode=MetadataMode.EMBED)[:2000] for n in cands]
        try:
            resp = httpx.post(
                self.api_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "query": query_bundle.query_str, "documents": docs, "top_n": self.top_n},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            results = resp.json()["results"]
        except Exception as e:
            # Reranker loi KHONG duoc lam hong cau tra loi - roi ve thu tu fusion.
            print(f"[WARN] Jina rerank lỗi, dùng thứ tự gốc: {e}")
            return cands[: self.top_n]
        out = []
        for r in results:
            n = cands[r["index"]]
            out.append(NodeWithScore(node=n.node, score=float(r["relevance_score"])))
        return out

    @classmethod
    def class_name(cls) -> str:
        return "JinaRerank"


class CandidateLimit(BaseNodePostprocessor):
    """Cat bot ung vien TRUOC reranker local (chi phi ti le thuan so ung vien)."""

    limit: int = 10

    def _postprocess_nodes(self, nodes, query_bundle=None):
        return nodes[: self.limit]

    @classmethod
    def class_name(cls) -> str:
        return "CandidateLimit"


def build_rerankers() -> List[BaseNodePostprocessor]:
    backend = os.getenv("RERANKER_BACKEND", "").strip().lower()
    jina_key = os.getenv("JINA_API_KEY", "").strip()
    if not backend:
        backend = "jina" if jina_key else "none"

    if backend == "jina":
        if not jina_key:
            print("[WARN] RERANKER_BACKEND=jina nhưng thiếu JINA_API_KEY - tắt rerank.")
            return [TopNOnly(top_n=RERANKER_TOP_N)]
        print("[*] Reranker: Jina API")
        return [JinaRerank(top_n=RERANKER_TOP_N, candidates=RERANK_CANDIDATES, api_key=jina_key)]

    if backend == "local":
        from llama_index.core.postprocessor import SentenceTransformerRerank

        model = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
        print(f"[*] Reranker: local {model} (chậm trên CPU)")
        return [
            CandidateLimit(limit=RERANK_CANDIDATES),
            SentenceTransformerRerank(model=model, top_n=RERANKER_TOP_N),
        ]

    print("[*] Reranker: tắt (chỉ lấy top theo điểm hybrid)")
    return [TopNOnly(top_n=RERANKER_TOP_N)]
