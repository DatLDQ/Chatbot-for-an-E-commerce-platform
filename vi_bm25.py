"""
ViBM25Retriever - BM25Retriever rieng cho tieng Viet.

TAI SAO CAN CLASS RIENG (khong dung thang BM25Retriever.from_defaults(...))?

1. `language="vi"` -> CRASH luc khoi tao. bm25s (thu vien BM25Retriever dung
   ben duoi) chi ho tro stopword list san co cho english/german/dutch/french/
   spanish/portuguese/italian/russian/swedish/norwegian/chinese/turkish/korean.
   Truyen "vi" nem thang ValueError("vi not recognized..."). Day CHINH LA
   nguyen nhan nhieu kha nang BM25 tren he thong nay tu truoc den gio luon
   roi vao nhanh `except Exception` trong init_system() va am tham chay
   VECTOR-ONLY ma khong ai biet (kiem tra log server luc khoi dong se thay
   dong "[WARN] Không khởi tạo được BM25...").

2. `tokenizer=<callable>` -> KHONG CO TAC DUNG. Tham so nay trong
   BM25Retriever.from_defaults() da bi danh dau DEPRECATED va bi BO QUA HOAN
   TOAN trong ban llama-index-retrievers-bm25 dang dung (0.7.x) - code chi in
   1 dong warning roi khong lam gi voi no ca. Viec fix truoc do (neu chi truyen
   tokenizer=vi_bm25_tokenizer) se KHONG co hieu qua thuc te du khong bao loi.

=> Giai phap: tu viet lai phan khoi tao index (__init__) va truy van
   (_retrieve) de tien xu ly van ban tieng Viet (tach tu ghep bang
   vi_pretokenize_text, xem text_utils.py) TRUOC KHI dua vao bm25s.tokenize(),
   thay vi dua vao co che stemmer/language/tokenizer cua BM25Retriever goc.
   Van ban TRA VE cho nguoi dung/LLM (self.corpus) van la node GOC, khong bi
   tach tu/hoa thuong - chi phan token dung de CHAM DIEM la duoc tien xu ly.

RUI RO CAN LUU Y: class nay dung mot vai chi tiet noi bo cua bm25s (vd
`self.bm25.scores["num_docs"]`) va llama-index (`node_to_metadata_dict`,
`metadata_dict_to_node`) - neu nang cap len phien ban llama-index-retrievers-bm25
hoac bm25s khac xa ban hien tai (0.7.x), nen chay lai file test tuong tu
scratch test truoc khi deploy.
"""

from typing import List

import bm25s
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.schema import BaseNode, MetadataMode, NodeWithScore, QueryBundle
from llama_index.core.vector_stores.utils import metadata_dict_to_node, node_to_metadata_dict
from llama_index.retrievers.bm25 import BM25Retriever

from text_utils import vi_pretokenize_text


class ViBM25Retriever(BM25Retriever):
    def __init__(
        self,
        nodes: List[BaseNode],
        similarity_top_k: int = 10,
        verbose: bool = False,
    ) -> None:
        # Khong stemming (tieng Viet khong bien doi hinh thai tu kieu Latin,
        # stemmer Snowball/PyStemmer khong ap dung duoc) va khong dua vao
        # danh sach stopword cua bm25s (tieng Viet chua duoc ho tro) - stopword
        # tieng Viet da duoc loc san trong vi_pretokenize_text().
        self.stemmer = None
        self.skip_stemming = True
        self.token_pattern = r"(?u)\b\w\w+\b"
        self.similarity_top_k = similarity_top_k
        self.corpus_weight_mask = None

        if not nodes:
            raise ValueError("ViBM25Retriever cần ít nhất 1 node để khởi tạo.")

        # self.corpus giu NODE GOC (khong tach tu) - day la thu duoc TRA VE cho
        # nguoi dung/LLM sau khi retrieve, phai la van ban tu nhien de doc duoc.
        self.corpus = [
            node_to_metadata_dict(node) | {"node_id": node.node_id} for node in nodes
        ]

        # corpus_tokens moi la thu dung de SO KHOP - duoc tien xu ly tach tu
        # ghep tieng Viet truoc khi dua vao bm25s.tokenize().
        segmented_texts = [
            vi_pretokenize_text(node.get_content(metadata_mode=MetadataMode.EMBED))
            for node in nodes
        ]
        corpus_tokens = bm25s.tokenize(
            segmented_texts, stopwords=[], stemmer=None, show_progress=verbose
        )
        self.bm25 = bm25s.BM25()
        self.bm25.index(corpus_tokens, show_progress=verbose)

        num_docs = self.bm25.scores.get("num_docs")
        if num_docs and int(num_docs) < self.similarity_top_k:
            if int(num_docs) == 0:
                raise ValueError("Không có node nào được thêm vào ViBM25Retriever.")
            self.similarity_top_k = int(num_docs)

        # Goi thang BaseRetriever.__init__ - KHONG goi BM25Retriever.__init__
        # (lop cha) vi ham nay da tu lam het cong viec khoi tao voi logic rieng
        # cho tieng Viet o tren.
        BaseRetriever.__init__(self, verbose=verbose)

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        segmented_query = vi_pretokenize_text(query_bundle.query_str)
        tokenized_query = bm25s.tokenize(
            segmented_query, stopwords=[], stemmer=None, show_progress=False
        )
        indexes, scores = self.bm25.retrieve(
            tokenized_query,
            k=self.similarity_top_k,
            show_progress=False,
        )
        indexes = indexes[0]
        scores = scores[0]

        nodes: List[NodeWithScore] = []
        for idx, score in zip(indexes, scores):
            node_dict = self.corpus[int(idx)]
            node = metadata_dict_to_node(node_dict)
            nodes.append(NodeWithScore(node=node, score=float(score)))
        return nodes