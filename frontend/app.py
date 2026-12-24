"""
FINSEARCH — Intelligent Financial Information Retrieval & Ranking Dashboard.

Built with Gradio 6, Tailwind CSS (preflight disabled to preserve Gradio
widgets), custom black-and-orange styling, Plotly interactive charts, and a
state-driven frameless hand-drawn character storytelling system.

Connects directly to the existing Python backend modules without modifying
retrieval, preprocessing, or ranking algorithms.
"""

from __future__ import annotations

import base64
import html
import io
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import gradio as gr
import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image
from scipy.stats import ttest_rel

from data.data_loader import load_fiqa
from data.preprocessing import preprocess_queries
from ranking.feature_engineering import FeatureBuilder
from retrieval.boolean_retrieval import BooleanRetrieval

# ---------------------------------------------------------------------------
# Constants & Paths
# ---------------------------------------------------------------------------
CSS_PATH = Path(__file__).resolve().parent / "style.css"
MASCOT_DIR = Path(__file__).resolve().parent / "assets" / "mascot"
MODEL_PATH = ROOT / "models" / "trained" / "lambdamart.txt"
TEST_RESULTS_PATH = ROOT / "results" / "comparison" / "test_results.csv"
PER_QUERY_PATH = ROOT / "results" / "comparison" / "per_query_ndcg10.csv"
ERROR_CASES_PATH = ROOT / "results" / "evaluation" / "error_cases.csv"

HYBRID_WEIGHT = 5  # Matches src/evaluation/model_comparison.py
RRF_K = 60

# Tailwind CSS loaded with preflight:false so Gradio native controls stay intact.
# style.css includes offline fallback utilities for core layout classes.
TAILWIND_HEAD = """
<script src="https://cdn.tailwindcss.com"></script>
<script>
  tailwind.config = {
    corePlugins: { preflight: false },
    theme: {
      extend: {
        colors: {
          obsidian: '#0B0B0B',
          charcoal: '#171717',
          surface: '#202020',
          brand: '#FF8C00',
          brandLight: '#FFA726',
        }
      }
    }
  }
</script>
"""

SEARCH_METHODS = [
    "Boolean Retrieval",
    "TF-IDF",
    "BM25",
    "Semantic Retrieval",
    "Hybrid Retrieval",
    "Hybrid + LambdaMART",
]

CUSTOMER_MODE_LABEL = "Customer Mode"
RESEARCH_MODE_LABEL = "Research Mode"
SMART_SEARCH_LABEL = "Smart Search"
DEFAULT_SMART_METHOD = "Hybrid + LambdaMART"
DEFAULT_CUSTOMER_TOP_K = 5

TECHNIQUE_DESCRIPTIONS: Dict[str, str] = {
    "Boolean Retrieval": (
        "Exact keyword matching using logical AND (all terms required) or OR (any term matches). "
        "Returns unranked matching documents."
    ),
    "TF-IDF": (
        "Term Frequency–Inverse Document Frequency weights rare keywords higher and ranks documents "
        "by cosine similarity."
    ),
    "BM25": (
        "Probabilistic keyword ranking (Okapi BM25) that models term-frequency saturation and "
        "document length normalization."
    ),
    "Semantic Retrieval": (
        "Dense vector search powered by all-MiniLM-L6-v2 embeddings to find passages by meaning, "
        "even without exact keyword overlap."
    ),
    "Hybrid Retrieval": (
        "Fuses BM25 keyword rankings and Semantic similarity using Reciprocal Rank Fusion (RRF) "
        "for balanced recall and precision."
    ),
    "Hybrid + LambdaMART": (
        "Two-stage Learning-to-Rank pipeline: retrieves hybrid candidates and re-ranks them using "
        "a trained LightGBM LambdaMART model."
    ),
}

COMPARE_METHODS = [
    "Boolean",
    "TF-IDF",
    "BM25",
    "Semantic",
    "Hybrid",
    "Hybrid + LambdaMART",
]

METHOD_CANONICAL = {
    "Boolean Retrieval": "boolean",
    "Boolean": "boolean",
    "TF-IDF": "tfidf",
    "BM25": "bm25",
    "Semantic Retrieval": "semantic",
    "Semantic": "semantic",
    "Hybrid Retrieval": "hybrid",
    "Hybrid": "hybrid",
    "Hybrid + LambdaMART": "lambdamart",
}

SAMPLE_QUERIES = [
    "How does inflation affect stock market returns?",
    "Should I always hold short term bonds till maturity?",
    "Why do companies report EBITDA alongside net profit?",
    "Is it possible to transfer stock into a Roth IRA?",
]

COLORS = {
    "bg_main": "#0B0B0B",
    "bg_panel": "#171717",
    "bg_plot": "#141414",
    "orange": "#FF8C00",
    "orange_light": "#FFA726",
    "text": "#FFFFFF",
    "text_sec": "#BDBDBD",
    "green": "#22C55E",
    "red": "#EF4444",
    "series": [
        "#FF8C00",
        "#FFA726",
        "#FFD180",
        "#9CA3AF",
        "#22C55E",
        "#E5E7EB",
    ],
}

# ---------------------------------------------------------------------------
# Frameless State-Driven Storytelling Character Assets
# ---------------------------------------------------------------------------
STORY_STATES: Dict[str, Dict[str, str]] = {
    "welcome": {
        "label": "Ready to Search",
        "tone": "default",
        "text": "What financial information are we looking for today?",
        "sub": "Type a question or pick a sample query to begin exploring the FiQA corpus.",
        "hint": "",
    },
    "query_entered": {
        "label": "Query Ready",
        "tone": "default",
        "text": "Got your question! Ready when you are.",
        "sub": "Choose a retrieval technique and click Search to inspect ranked documents.",
        "hint": "Click Search \u2192",
    },
    "searching": {
        "label": "Searching",
        "tone": "default",
        "text": "Searching the FiQA financial document collection...",
        "sub": "Scoring candidate documents and ranking the best matches.",
        "hint": "",
    },
    "search_success": {
        "label": "Results Ready",
        "tone": "success",
        "text": "I found relevant documents! Check the top results.",
        "sub": "Pointing right toward your ranked passage cards.",
        "hint": "Top results \u2192",
    },
    "no_results": {
        "label": "No Matches",
        "tone": "default",
        "text": "I couldn't find matching documents. Try another query.",
        "sub": "Try broader keywords, switch to Semantic/Hybrid, or toggle Boolean OR mode.",
        "hint": "",
    },
    "search_error": {
        "label": "Search Error",
        "tone": "error",
        "text": "Something went wrong while searching. Please try again.",
        "sub": "Check the error message beside me for details.",
        "hint": "",
    },
    "comparing": {
        "label": "Comparing Models",
        "tone": "default",
        "text": "Let's compare the retrieval techniques side by side.",
        "sub": "Evaluate the exact same query across lexical, dense, and hybrid rankers.",
        "hint": "",
    },
    "evaluation_ready": {
        "label": "Evaluation Ready",
        "tone": "default",
        "text": "Let's see how our retrieval models performed.",
        "sub": "Real FiQA test-split metrics from saved experimental runs.",
        "hint": "Run Evaluation \u2192",
    },
    "evaluating": {
        "label": "Analyzing Metrics",
        "tone": "default",
        "text": "Comparing ranking performance across all retrieval methods...",
        "sub": "Reading nDCG, MAP, MRR, Recall, Precision, and paired t-tests.",
        "hint": "",
    },
    "evaluation_complete": {
        "label": "Evaluation Complete",
        "tone": "success",
        "text": "Evaluation completed! Let's examine the results.",
        "sub": "Pointing toward the live charts, metrics table, and statistical tests.",
        "hint": "Check charts \u2193",
    },
    "best_model_identified": {
        "label": "Best Model Found",
        "tone": "success",
        "text": "This model achieved the highest nDCG@10!",
        "sub": "Highlighted from actual FiQA test-split evaluation results.",
        "hint": "Winner \u2192",
    },
    "evaluation_error": {
        "label": "Evaluation Error",
        "tone": "error",
        "text": "Something went wrong while loading evaluation results.",
        "sub": "Verify that results/comparison/test_results.csv is readable.",
        "hint": "",
    },
}


def _load_mascot_uris(max_dim: int = 300) -> Dict[str, str]:
    """Load all transparent PNG storytelling poses once as base64 data URIs."""
    uris: Dict[str, str] = {}
    for key in STORY_STATES:
        path = MASCOT_DIR / f"{key}.png"
        if not path.exists():
            continue
        with Image.open(path) as img:
            im = img.convert("RGBA")
            im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="PNG", optimize=True)
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            uris[key] = f"data:image/png;base64,{encoded}"
    return uris


MASCOT_URIS = _load_mascot_uris()


def _label_tone_class(tone: str) -> str:
    if tone == "success":
        return "is-success"
    if tone == "error":
        return "is-error"
    return ""


def render_story_sidebar(
    state: str,
    custom_text: Optional[str] = None,
    custom_sub: Optional[str] = None,
    custom_hint: Optional[str] = None,
    compact: bool = False,
) -> str:
    """Frameless transparent character positioned naturally beside dashboard content."""
    info = STORY_STATES.get(state, STORY_STATES["welcome"])
    uri = MASCOT_URIS.get(state, MASCOT_URIS.get("welcome", ""))
    label = html.escape(info["label"])
    tone_cls = _label_tone_class(info["tone"])
    text = html.escape(custom_text or info["text"])
    sub = html.escape(custom_sub or info["sub"])
    hint_val = info["hint"] if custom_hint is None else custom_hint
    hint_html = (
        f'<div class="fs-point-hint"><span class="fs-dash-line"></span>{html.escape(hint_val)}</div>'
        if hint_val
        else ""
    )
    img_html = (
        f'<img src="{uri}" alt="Financial research assistant - {label}" />'
        if uri
        else ""
    )
    compact_cls = " compact" if compact else ""
    return f"""
    <div class="fs-story-col">
        <figure class="fs-story-figure{compact_cls}">
            {img_html}
            <figcaption class="fs-story-caption">
                <span class="fs-story-state-label {tone_cls}">{label}</span>
                <p class="fs-story-msg">{text}</p>
                <p class="fs-story-sub">{sub}</p>
                {hint_html}
            </figcaption>
        </figure>
    </div>
    """


def render_story_inline(
    state: str,
    custom_text: Optional[str] = None,
    custom_sub: Optional[str] = None,
    custom_hint: Optional[str] = None,
) -> str:
    """Frameless horizontal storytelling character directly on #0B0B0B background."""
    info = STORY_STATES.get(state, STORY_STATES["welcome"])
    uri = MASCOT_URIS.get(state, MASCOT_URIS.get("welcome", ""))
    label = html.escape(info["label"])
    tone_cls = _label_tone_class(info["tone"])
    text = html.escape(custom_text or info["text"])
    sub = html.escape(custom_sub or info["sub"])
    hint_val = info["hint"] if custom_hint is None else custom_hint
    hint_html = (
        f'<div class="fs-point-hint"><span class="fs-dash-line"></span>{html.escape(hint_val)}</div>'
        if hint_val
        else ""
    )
    img_html = (
        f'<img src="{uri}" alt="Financial research assistant - {label}" />'
        if uri
        else ""
    )
    return f"""
    <div class="fs-story-inline">
        {img_html}
        <div class="min-w-0 flex-1">
            <span class="fs-story-state-label {tone_cls}">{label}</span>
            <p class="fs-story-msg" style="font-size:1.08rem;">{text}</p>
            <p class="fs-story-sub" style="font-size:0.86rem;">{sub}</p>
            {hint_html}
        </div>
    </div>
    """


def render_header_html() -> str:
    bank_svg = (
        '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
        'stroke-linejoin="round">'
        '<path d="M3 21h18"/><path d="M3 10h18"/><path d="M5 6l7-3 7 3"/>'
        '<path d="M4 10v11"/><path d="M20 10v11"/>'
        '<path d="M8 14v3"/><path d="M12 14v3"/><path d="M16 14v3"/>'
        "</svg>"
    )
    return f"""
    <div class="fs-header">
        <div class="flex items-center gap-3">
            <div class="fs-logo">{bank_svg}</div>
            <div>
                <h1 class="fs-title">FIN<span style="color:#FF8C00;">SEARCH</span></h1>
                <p class="fs-subtitle">Intelligent Financial Information Retrieval &amp; LambdaMART Ranking Platform</p>
            </div>
        </div>
        <div class="flex items-center gap-2 flex-wrap">
            <span class="fs-pill fs-pill-orange">FiQA Benchmark</span>
            <span class="fs-pill fs-pill-green"><span class="fs-dot"></span>Research Platform</span>
        </div>
    </div>
    """


# ---------------------------------------------------------------------------
# Lazy Backend Connector (preserves existing backend untouched)
# ---------------------------------------------------------------------------
class BackendEngine:
    """Thread-safe lazy wrapper around the existing FiQA backend modules."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.loaded = False
        self.corpus: Dict[str, dict] = {}
        self.builder: Optional[FeatureBuilder] = None
        self.boolean_index: Optional[BooleanRetrieval] = None
        self.ranker: Optional[lgb.Booster] = None

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            if not MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Trained LambdaMART model not found at {MODEL_PATH}"
                )
            prev_cwd = os.getcwd()
            try:
                # FeatureBuilder loads models/embeddings/corpus_minilm.npy relatively
                os.chdir(ROOT)
                corpus = load_fiqa(split="test")[0]
                builder = FeatureBuilder(corpus)
                token_corpus = {
                    doc_id: {"tokens": token_set}
                    for doc_id, token_set in zip(builder.doc_ids, builder.doc_sets)
                }
                boolean_index = BooleanRetrieval(token_corpus)
                ranker = lgb.Booster(model_file=str(MODEL_PATH))
            finally:
                os.chdir(prev_cwd)

            self.corpus = corpus
            self.builder = builder
            self.boolean_index = boolean_index
            self.ranker = ranker
            self.loaded = True

    def _top_positive(self, scores: np.ndarray, k: int) -> List[Tuple[str, float]]:
        assert self.builder is not None
        order = np.argsort(scores)[::-1][:k]
        return [
            (self.builder.doc_ids[i], float(scores[i]))
            for i in order
            if scores[i] > 0
        ]

    def run_multi(
        self,
        question: str,
        method_keys: List[str],
        k: int = 5,
        boolean_mode: str = "AND",
    ) -> Dict[str, List[Tuple[str, Optional[float]]]]:
        """Run one or more retrieval methods sharing query computations."""
        self.ensure_loaded()
        assert self.builder is not None
        assert self.boolean_index is not None
        assert self.ranker is not None

        q = preprocess_queries({"q": question})["q"]
        tokens = q["tokens"]
        if not tokens:
            return {m: [] for m in method_keys}

        need = set(method_keys)
        bm_scores: Optional[np.ndarray] = None
        tf_scores: Optional[np.ndarray] = None
        q_emb: Optional[np.ndarray] = None
        sem_scores: Optional[np.ndarray] = None

        if "tfidf" in need:
            tf_scores = (
                (self.builder.matrix @ self.builder.tfidf.transform([tokens]).T)
                .toarray()
                .ravel()
            )
        if need & {"bm25", "hybrid"}:
            bm_scores = self.builder.bm25.get_scores(tokens)
        if need & {"semantic", "hybrid", "lambdamart"}:
            q_emb = self.builder.model.encode(
                [q["cleaned"]], normalize_embeddings=True
            )[0]
        if need & {"semantic", "hybrid"} and q_emb is not None:
            sem_scores = self.builder.doc_emb @ q_emb

        outputs: Dict[str, List[Tuple[str, Optional[float]]]] = {}
        for key in method_keys:
            if key == "boolean":
                hits = self.boolean_index.search(question, mode=boolean_mode)
                outputs[key] = [(doc_id, None) for doc_id in hits[:k]]
            elif key == "tfidf":
                assert tf_scores is not None
                outputs[key] = self._top_positive(tf_scores, k)
            elif key == "bm25":
                assert bm_scores is not None
                outputs[key] = self._top_positive(bm_scores, k)
            elif key == "semantic":
                assert sem_scores is not None
                outputs[key] = self._top_positive(sem_scores, k)
            elif key == "hybrid":
                assert bm_scores is not None and sem_scores is not None
                fused: Dict[str, float] = {}
                for raw_scores, w in ((bm_scores, 1.0), (sem_scores, float(HYBRID_WEIGHT))):
                    for rank, (doc_id, _) in enumerate(
                        self._top_positive(raw_scores, 100), start=1
                    ):
                        fused[doc_id] = fused.get(doc_id, 0.0) + w / (RRF_K + rank)
                outputs[key] = sorted(fused.items(), key=lambda item: -item[1])[:k]
            elif key == "lambdamart":
                assert q_emb is not None
                cand_ids, rows = self.builder.features(tokens, q_emb)
                if not rows:
                    outputs[key] = []
                else:
                    preds = self.ranker.predict(np.array(rows))
                    order = np.argsort(preds)[::-1][:k]
                    outputs[key] = [
                        (self.builder.doc_ids[cand_ids[j]], float(preds[j]))
                        for j in order
                    ]
            else:
                raise ValueError(f"Unsupported retrieval method: {key}")

        return outputs


ENGINE = BackendEngine()


# ---------------------------------------------------------------------------
# HTML Builders — Search & Compare
# ---------------------------------------------------------------------------
def _doc_snippet(text: str, max_len: int = 340) -> Tuple[str, bool]:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_len:
        return cleaned, False
    cut = cleaned[:max_len].rsplit(" ", 1)[0]
    return f"{cut}...", True


def _empty_state_html(title: str, description: str) -> str:
    return f"""
    <div class="fs-empty">
        <h3>{html.escape(title)}</h3>
        <p>{html.escape(description)}</p>
    </div>
    """


def _loading_html(message: str, detail: str = "") -> str:
    detail_html = (
        f'<p style="margin:0;font-size:0.86rem;color:#BDBDBD;">{html.escape(detail)}</p>'
        if detail
        else ""
    )
    return f"""
    <div class="fs-loading">
        <div class="fs-spinner"></div>
        <h3 style="margin:0 0 6px 0;color:#FFFFFF;font-size:1.05rem;">{html.escape(message)}</h3>
        {detail_html}
    </div>
    """


def _error_html(title: str, detail: str) -> str:
    return f"""
    <div class="fs-error-box">
        <strong style="color:#FFFFFF;">{html.escape(title)}</strong>
        <div style="margin-top:6px;">{html.escape(detail)}</div>
    </div>
    """


def render_smart_search_banner() -> str:
    """Plain-language Smart Search explanation shown in Customer Mode."""
    return """
    <div class="fs-smart-banner">
        <div class="flex items-center gap-3 flex-wrap">
            <span class="fs-smart-badge">Smart Search</span>
            <p class="fs-smart-desc">
                Automatically combines keyword and semantic retrieval, then improves ranking using
                machine learning to bring you the most relevant financial documents.
            </p>
        </div>
    </div>
    """


def render_technique_help_html(selected_method: str) -> str:
    """Interactive explanation card + tooltip reference pills for Research Mode."""
    active_desc = TECHNIQUE_DESCRIPTIONS.get(selected_method, "")
    chips: List[str] = []
    for name in SEARCH_METHODS:
        desc = html.escape(TECHNIQUE_DESCRIPTIONS.get(name, ""))
        active_cls = " is-active" if name == selected_method else ""
        chips.append(
            f'<span class="fs-tech-chip{active_cls}" title="{desc}">'
            f"{html.escape(name)}"
            f'<span class="fs-tip-icon" aria-hidden="true">?</span>'
            f"</span>"
        )
    return f"""
    <div class="fs-tech-help">
        <div class="fs-tech-active">
            <span class="fs-method-badge">{html.escape(selected_method)}</span>
            <span class="fs-tech-active-desc">{html.escape(active_desc)}</span>
        </div>
        <div class="fs-tech-chips">
            <span class="fs-tech-label">Hover any technique for details:</span>
            {''.join(chips)}
        </div>
    </div>
    """


def render_search_results_html(
    question: str,
    method_label: str,
    results: List[Tuple[str, Optional[float]]],
    elapsed_ms: float,
    boolean_mode: str = "AND",
    display_override: Optional[str] = None,
    is_customer_mode: bool = False,
) -> str:
    display_method = display_override or (
        f"{method_label} ({boolean_mode})"
        if method_label == "Boolean Retrieval"
        else method_label
    )
    if not results:
        empty_tip = (
            "Try rephrasing your question with slightly broader financial terms."
            if is_customer_mode
            else "Try broader terms, switch to Semantic or Hybrid retrieval, or toggle Boolean OR."
        )
        return _empty_state_html(
            "No matching documents found",
            f'No FiQA documents matched "{question}" using {display_method}. {empty_tip}',
        )

    cards: List[str] = []
    for rank, (doc_id, score) in enumerate(results, start=1):
        doc = ENGINE.corpus.get(doc_id, {})
        raw_title = (doc.get("title") or "").strip()
        raw_text = (doc.get("text") or "").strip()
        snippet, truncated = _doc_snippet(raw_text, max_len=360)

        score_html = (
            '<span class="fs-score-pill fs-score-unranked">Unranked Match</span>'
            if score is None
            else f'<span class="fs-score-pill">Score: {score:.4f}</span>'
        )
        title_html = (
            f'<h4 class="fs-doc-title">{html.escape(raw_title)}</h4>'
            if raw_title
            else ""
        )
        details_html = ""
        if raw_text:
            open_attr = " open" if rank == 1 and truncated else ""
            lbl = "Read full document" if truncated else "View full passage"
            details_html = (
                f'<details class="fs-doc-details"{open_attr}>'
                f"<summary>{lbl}</summary>"
                f'<div class="fs-doc-full">{html.escape(raw_text)}</div>'
                "</details>"
            )

        cards.append(
            f"""
            <article class="fs-doc-card">
                <div class="flex items-center justify-between gap-3 flex-wrap" style="margin-bottom:10px;">
                    <div class="flex items-center gap-2 flex-wrap">
                        <span class="fs-rank-badge">#{rank}</span>
                        <span class="fs-doc-id">Doc ID: {html.escape(str(doc_id))}</span>
                        <span class="fs-method-badge">{html.escape(display_method)}</span>
                    </div>
                    {score_html}
                </div>
                {title_html}
                <p class="fs-doc-snippet">{html.escape(snippet) if snippet else "<em>No text available.</em>"}</p>
                {details_html}
            </article>
            """
        )

    return f"""
    <div class="fs-section-head">
        <h3 class="fs-section-title">Search Results</h3>
        <div class="fs-meta">
            <strong>{len(results)}</strong> document(s) via
            <strong>{html.escape(display_method)}</strong> &middot;
            <span>{elapsed_ms:.0f} ms</span>
        </div>
    </div>
    <div class="flex flex-col gap-3">{''.join(cards)}</div>
    """


def render_compare_results_html(
    selected_labels: List[str],
    runs: Dict[str, List[Tuple[str, Optional[float]]]],
    elapsed_ms: float,
    boolean_mode: str = "AND",
) -> str:
    doc_counts: Dict[str, int] = {}
    for label in selected_labels:
        for doc_id in {d for d, _ in runs.get(label, [])}:
            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1

    total_unique = len(doc_counts)
    shared_docs = sum(1 for c in doc_counts.values() if c >= 2)
    full_overlap = (
        sum(1 for c in doc_counts.values() if c == len(selected_labels))
        if len(selected_labels) >= 2
        else 0
    )

    kpis = f"""
    <div class="fs-kpi-strip">
        <div class="fs-kpi-card">
            <div class="fs-kpi-label">Methods Compared</div>
            <div class="fs-kpi-value accent">{len(selected_labels)}</div>
            <div class="fs-kpi-sub">Consistent query &amp; Top-K</div>
        </div>
        <div class="fs-kpi-card">
            <div class="fs-kpi-label">Unique Documents</div>
            <div class="fs-kpi-value">{total_unique}</div>
            <div class="fs-kpi-sub">Union across methods</div>
        </div>
        <div class="fs-kpi-card">
            <div class="fs-kpi-label">Shared (2+ Methods)</div>
            <div class="fs-kpi-value green">{shared_docs}</div>
            <div class="fs-kpi-sub">{full_overlap} found by every method</div>
        </div>
        <div class="fs-kpi-card">
            <div class="fs-kpi-label">Query Runtime</div>
            <div class="fs-kpi-value">{elapsed_ms:.0f} ms</div>
            <div class="fs-kpi-sub">Shared query encoding</div>
        </div>
    </div>
    """

    cols_html: List[str] = []
    for label in selected_labels:
        items = runs.get(label, [])
        display_label = f"Boolean ({boolean_mode})" if label == "Boolean" else label
        inner: List[str] = []
        if not items:
            inner.append(
                '<p style="color:#8E8E8E;font-size:0.84rem;margin:8px 0;">No matching documents returned.</p>'
            )
        else:
            for rank, (doc_id, score) in enumerate(items, start=1):
                is_shared = doc_counts.get(doc_id, 0) >= 2
                badge = (
                    f'<span class="fs-mini-tag fs-tag-shared">Shared &times;{doc_counts[doc_id]}</span>'
                    if is_shared
                    else '<span class="fs-mini-tag fs-tag-unique">Unique</span>'
                )
                score_txt = "unranked" if score is None else f"{score:.4f}"
                snippet, _ = _doc_snippet(
                    ENGINE.corpus.get(doc_id, {}).get("text", ""), max_len=165
                )
                inner.append(
                    f"""
                    <div class="fs-compare-item">
                        <div class="flex items-center justify-between gap-2 flex-wrap" style="margin-bottom:4px;">
                            <span style="font-weight:700;color:#FFFFFF;font-size:0.83rem;">
                                <span style="color:#FF8C00;">#{rank}</span> &middot; Doc {html.escape(str(doc_id))}
                            </span>
                            {badge}
                        </div>
                        <div style="font-size:0.75rem;color:#86EFAC;font-variant-numeric:tabular-nums;">
                            Score: {score_txt}
                        </div>
                        <p class="fs-compare-snippet">{html.escape(snippet)}</p>
                    </div>
                    """
                )

        cols_html.append(
            f"""
            <div class="fs-compare-col">
                <div class="fs-compare-col-head">
                    <span class="fs-compare-col-title">{html.escape(display_label)}</span>
                    <span class="fs-meta">{len(items)} hits</span>
                </div>
                {''.join(inner)}
            </div>
            """
        )

    note = (
        '<p class="fs-note">Note: Raw relevance scores come from different scoring functions '
        "(cosine similarity, BM25 Okapi, RRF, LambdaMART logits). Compare raw scores primarily "
        "within the same method; use normalized scores and document overlap charts above for cross-method comparison.</p>"
    )
    return kpis + f'<div class="fs-compare-grid">{"".join(cols_html)}</div>' + note


# ---------------------------------------------------------------------------
# Plotly Chart Builders
# ---------------------------------------------------------------------------
def _base_plotly_layout(title: str, height: int = 340) -> dict:
    return dict(
        title=dict(text=title, font=dict(color=COLORS["text"], size=15), x=0.02),
        paper_bgcolor=COLORS["bg_panel"],
        plot_bgcolor=COLORS["bg_plot"],
        font=dict(color=COLORS["text_sec"], family="Inter, Segoe UI, sans-serif", size=12),
        height=height,
        margin=dict(l=52, r=24, t=54, b=46),
        xaxis=dict(gridcolor="#242424", linecolor="#333333", zerolinecolor="#333333"),
        yaxis=dict(gridcolor="#242424", linecolor="#333333", zerolinecolor="#333333"),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=COLORS["text_sec"], size=11),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )


def build_compare_score_chart(
    selected_labels: List[str],
    runs: Dict[str, List[Tuple[str, Optional[float]]]],
) -> go.Figure:
    fig = go.Figure()
    has_scored = False
    for idx, label in enumerate(selected_labels):
        items = [(d, s) for d, s in runs.get(label, []) if s is not None]
        if not items:
            continue
        has_scored = True
        scores = np.array([s for _, s in items], dtype=float)
        lo, hi = float(scores.min()), float(scores.max())
        norm = (scores - lo) / (hi - lo) if hi > lo else np.ones_like(scores)
        ranks = list(range(1, len(items) + 1))
        hover = [
            f"{label} — Rank #{r}<br>Doc ID: {d}<br>Raw Score: {s:.4f}<br>Normalized: {n:.3f}"
            for r, (d, s), n in zip(ranks, items, norm)
        ]
        fig.add_trace(
            go.Scatter(
                x=ranks,
                y=norm,
                mode="lines+markers",
                name=label,
                line=dict(color=COLORS["series"][idx % len(COLORS["series"])], width=2.5),
                marker=dict(size=7),
                text=hover,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    layout = _base_plotly_layout("Normalized Score Decay by Rank", height=340)
    layout["xaxis"]["title"] = "Rank Position"
    layout["xaxis"]["dtick"] = 1
    layout["yaxis"]["title"] = "Within-Method Min-Max Score"
    layout["yaxis"]["range"] = [-0.05, 1.08]
    if not has_scored:
        layout["annotations"] = [
            dict(
                text="Selected method(s) do not produce numeric scores (e.g. Boolean).",
                showarrow=False,
                font=dict(color=COLORS["text_sec"], size=13),
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
            )
        ]
    fig.update_layout(**layout)
    return fig


def build_compare_overlap_chart(
    selected_labels: List[str],
    runs: Dict[str, List[Tuple[str, Optional[float]]]],
) -> go.Figure:
    z: List[List[float]] = []
    text: List[List[str]] = []
    doc_sets = {label: {d for d, _ in runs.get(label, [])} for label in selected_labels}
    for row_l in selected_labels:
        zr, tr = [], []
        a = doc_sets[row_l]
        for col_l in selected_labels:
            b = doc_sets[col_l]
            union = len(a | b)
            inter = len(a & b)
            pct = (100.0 * inter / union) if union else 0.0
            zr.append(round(pct, 1))
            tr.append(f"{pct:.0f}%<br>({inter}/{union})")
        z.append(zr)
        text.append(tr)

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=selected_labels,
            y=selected_labels,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=11, color="#FFFFFF"),
            colorscale=[
                [0.0, "#1A1A1A"],
                [0.35, "#4E2A06"],
                [0.7, "#CC6A00"],
                [1.0, "#FF8C00"],
            ],
            zmin=0,
            zmax=100,
            colorbar=dict(
                title=dict(text="Jaccard %", font=dict(color=COLORS["text_sec"])),
                tickfont=dict(color=COLORS["text_sec"]),
            ),
            hovertemplate="%{y} vs %{x}: %{z:.1f}% overlap<extra></extra>",
        )
    )
    layout = _base_plotly_layout("Top-K Document Overlap (Jaccard %)", height=340)
    layout["margin"] = dict(l=110, r=24, t=54, b=52)
    layout["yaxis"]["autorange"] = "reversed"
    fig.update_layout(**layout)
    return fig


def _empty_plot(message: str, height: int = 340) -> go.Figure:
    fig = go.Figure()
    layout = _base_plotly_layout("", height=height)
    layout["xaxis"]["visible"] = False
    layout["yaxis"]["visible"] = False
    layout["annotations"] = [
        dict(
            text=message,
            showarrow=False,
            font=dict(color=COLORS["text_sec"], size=13),
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
        )
    ]
    fig.update_layout(**layout)
    return fig


# ---------------------------------------------------------------------------
# Evaluation Data Loader & Builders (100% real results, zero fake numbers)
# ---------------------------------------------------------------------------
def load_real_evaluation_data() -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    test_df = (
        pd.read_csv(TEST_RESULTS_PATH)
        if TEST_RESULTS_PATH.exists() and TEST_RESULTS_PATH.stat().st_size > 0
        else None
    )
    pq_df = (
        pd.read_csv(PER_QUERY_PATH, index_col=0)
        if PER_QUERY_PATH.exists() and PER_QUERY_PATH.stat().st_size > 0
        else None
    )
    err_df = (
        pd.read_csv(ERROR_CASES_PATH)
        if ERROR_CASES_PATH.exists() and ERROR_CASES_PATH.stat().st_size > 0
        else None
    )
    return test_df, pq_df, err_df


def build_eval_metrics_chart(df: pd.DataFrame, cutoff: str = "@10") -> go.Figure:
    if cutoff == "@100":
        cols = [c for c in ["NDCG@100", "MAP@100", "Recall@100", "P@100"] if c in df.columns]
    else:
        cols = [c for c in ["NDCG@10", "MAP@10", "MRR@10", "Recall@10", "P@10"] if c in df.columns]

    fig = go.Figure()
    palette = ["#FF8C00", "#FFA726", "#22C55E", "#E5E7EB", "#9CA3AF"]
    for i, col in enumerate(cols):
        fig.add_trace(
            go.Bar(
                name=col,
                x=df["Model"].tolist(),
                y=df[col].tolist(),
                marker_color=palette[i % len(palette)],
                text=[f"{v:.3f}" for v in df[col]],
                textposition="outside",
                textfont=dict(color=COLORS["text_sec"], size=10),
                hovertemplate=f"<b>%{{x}}</b><br>{col}: %{{y:.4f}}<extra></extra>",
            )
        )

    layout = _base_plotly_layout(f"Model-wise Performance Comparison ({cutoff})", height=370)
    layout["barmode"] = "group"
    layout["yaxis"]["title"] = "Score"
    y_max = float(df[cols].max().max()) if cols else 0.5
    layout["yaxis"]["range"] = [0, min(1.0, y_max * 1.22)]
    fig.update_layout(**layout)
    return fig


def build_eval_winloss_chart(pq_df: pd.DataFrame, best_model: str) -> go.Figure:
    baselines = [c for c in pq_df.columns if c != best_model]
    wins, ties, losses = [], [], []
    for base in baselines:
        diff = pq_df[best_model] - pq_df[base]
        wins.append(int((diff > 1e-12).sum()))
        ties.append(int((diff.abs() <= 1e-12).sum()))
        losses.append(int((diff < -1e-12).sum()))

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name=f"{best_model} Better",
            y=baselines,
            x=wins,
            orientation="h",
            marker_color=COLORS["green"],
            hovertemplate=f"{best_model} > %{{y}}: %{{x}} queries<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Tie",
            y=baselines,
            x=ties,
            orientation="h",
            marker_color="#4B5563",
            hovertemplate=f"{best_model} = %{{y}}: %{{x}} queries<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name=f"{best_model} Worse",
            y=baselines,
            x=losses,
            orientation="h",
            marker_color=COLORS["red"],
            hovertemplate=f"{best_model} < %{{y}}: %{{x}} queries<extra></extra>",
        )
    )

    layout = _base_plotly_layout(
        f"Per-Query nDCG@10 Outcome ({best_model} vs Baselines)", height=370
    )
    layout["barmode"] = "stack"
    layout["xaxis"]["title"] = f"Number of Test Queries (n = {len(pq_df)})"
    layout["margin"] = dict(l=90, r=24, t=58, b=48)
    fig.update_layout(**layout)
    return fig


def render_evaluation_bundle(
    cutoff: str = "@10",
    story_mode: str = "evaluation_complete",
) -> Tuple[str, str, str, go.Figure, go.Figure, str, str, str]:
    """Build real Evaluation outputs + frameless character storytelling HTML."""
    try:
        test_df, pq_df, err_df = load_real_evaluation_data()
    except Exception as exc:
        return (
            "evaluation_error",
            render_story_inline("evaluation_error", custom_sub=str(exc)),
            _error_html("Failed to load evaluation files", str(exc)),
            _empty_plot("Unable to load evaluation chart"),
            _empty_plot("Unable to load evaluation chart"),
            "",
            "",
            "",
        )

    if test_df is None or test_df.empty or "Model" not in test_df.columns:
        return (
            "evaluation_ready",
            render_story_inline(
                "evaluation_ready",
                custom_text="No evaluation results found yet.",
                custom_sub="Run src/evaluation/model_comparison.py to populate real FiQA test-split metrics.",
            ),
            _empty_state_html(
                "No evaluation results available yet",
                "Run src/evaluation/model_comparison.py to generate real FiQA metrics in "
                "results/comparison/test_results.csv. No synthetic scores are ever shown.",
            ),
            _empty_plot("Run model_comparison.py to populate evaluation charts"),
            _empty_plot("Run model_comparison.py to populate per-query charts"),
            "",
            "",
            "",
        )

    primary_metric = "NDCG@10" if "NDCG@10" in test_df.columns else test_df.columns[1]
    best_row = test_df.loc[test_df[primary_metric].idxmax()]
    best_model = str(best_row["Model"])
    best_score = float(best_row[primary_metric])

    query_count = len(pq_df) if pq_df is not None else None
    query_count_label = f"{query_count:,}" if query_count is not None else "N/A"

    gains: List[str] = []
    for ref in ("BM25", "SBERT"):
        if ref in test_df["Model"].values and ref != best_model:
            ref_val = float(test_df.loc[test_df["Model"] == ref, primary_metric].iloc[0])
            if ref_val > 0:
                gains.append(f"+{((best_score - ref_val) / ref_val) * 100.0:.1f}% vs {ref}")
    gains_text = " &middot; ".join(gains) if gains else "Measured on FiQA test split"

    # Frameless celebrating mascot standing directly on #0B0B0B OUTSIDE the winner card, pointing RIGHT!
    best_uri = MASCOT_URIS.get("best_model_identified", "")
    best_figure_html = (
        f"""
        <div class="text-center shrink-0" style="width:176px;background:transparent;border:none;">
            <img src="{best_uri}" alt="Character celebrating best model"
                 style="width:168px;height:auto;display:block;margin:0 auto;background:transparent;border:none;filter:drop-shadow(0 10px 20px rgba(0,0,0,0.65));" />
            <div class="fs-point-hint" style="justify-content:center;">
                <span class="fs-dash-line"></span>Top Model \u2192
            </div>
        </div>
        """
        if best_uri
        else ""
    )

    best_stats_html = "".join(
        f"""
        <div class="fs-best-stat">
            <div class="fs-best-stat-k">{html.escape(label)}</div>
            <div class="fs-best-stat-v">{float(best_row[col]):.4f}</div>
        </div>
        """
        for col, label in [
            ("NDCG@10", "nDCG@10"),
            ("MAP@10", "MAP@10"),
            ("MRR@10", "MRR@10"),
            ("Recall@10", "Recall@10"),
            ("P@10", "Precision@10"),
        ]
        if col in test_df.columns
    )

    hero_html = f"""
    <div class="fs-eval-stage">
        {best_figure_html}
        <div class="fs-best-card">
            <div class="flex items-center justify-between gap-4 flex-wrap">
                <div class="flex-1 min-w-0">
                    <span class="fs-best-label">&#9733; Best-Performing Method</span>
                    <h2 class="fs-best-name">
                        <span style="color:#FF8C00;">{html.escape(best_model)}</span> leads FiQA Evaluation
                    </h2>
                    <p style="margin:6px 0 0 0;font-size:0.9rem;color:#BDBDBD;">
                        Highest <strong>{html.escape(primary_metric)} ({best_score:.4f})</strong>
                        across <strong>{query_count_label}</strong> test queries ({gains_text}).
                    </p>
                </div>
                <div class="flex gap-2 flex-wrap">{best_stats_html}</div>
            </div>
        </div>
    </div>
    """

    # Summary KPI cards
    kpi_cards: List[str] = []
    for col, label, cls in [
        ("NDCG@10", "Best nDCG@10", "accent"),
        ("MAP@10", "Best MAP@10", ""),
        ("MRR@10", "Best MRR@10", ""),
        ("Recall@10", "Best Recall@10", ""),
        ("P@10", "Best Precision@10", ""),
    ]:
        if col in test_df.columns:
            idx_m = test_df[col].idxmax()
            val_m = float(test_df.loc[idx_m, col])
            owner = str(test_df.loc[idx_m, "Model"])
            kpi_cards.append(
                f"""
                <div class="fs-kpi-card">
                    <div class="fs-kpi-label">{html.escape(label)}</div>
                    <div class="fs-kpi-value {cls}">{val_m:.4f}</div>
                    <div class="fs-kpi-sub">{html.escape(owner)}</div>
                </div>
                """
            )
    kpi_cards.append(
        f"""
        <div class="fs-kpi-card">
            <div class="fs-kpi-label">Test Queries</div>
            <div class="fs-kpi-value green">{query_count_label}</div>
            <div class="fs-kpi-sub">FiQA test split</div>
        </div>
        """
    )
    summary_html = hero_html + f'<div class="fs-kpi-strip">{"".join(kpi_cards)}</div>'

    metrics_fig = build_eval_metrics_chart(test_df, cutoff=cutoff)
    winloss_fig = (
        build_eval_winloss_chart(pq_df, best_model)
        if pq_df is not None and best_model in pq_df.columns
        else _empty_plot("per_query_ndcg10.csv not found for query-level breakdown")
    )

    numeric_cols = [c for c in test_df.columns if c != "Model"]
    col_best = {c: float(test_df[c].max()) for c in numeric_cols}
    thead = "".join(f"<th>{html.escape(c)}</th>" for c in test_df.columns)
    tbody_rows: List[str] = []
    for _, row in test_df.iterrows():
        model_name = str(row["Model"])
        row_cls = ' class="fs-row-best"' if model_name == best_model else ""
        cells = []
        for c in test_df.columns:
            if c == "Model":
                badge = (
                    ' <span class="fs-mini-tag fs-tag-shared">Best</span>'
                    if model_name == best_model
                    else ""
                )
                cells.append(f"<td><strong>{html.escape(model_name)}</strong>{badge}</td>")
            else:
                v = float(row[c])
                best_cls = ' class="fs-cell-best"' if abs(v - col_best[c]) < 1e-12 else ""
                cells.append(f"<td{best_cls}>{v:.5f}</td>")
        tbody_rows.append(f"<tr{row_cls}>{''.join(cells)}</tr>")

    table_html = f"""
    <div class="fs-section-head">
        <h3 class="fs-section-title">Model-wise Evaluation Metrics</h3>
        <span class="fs-meta">Orange cells mark the highest value in each column</span>
    </div>
    <div class="fs-table-wrap">
        <table class="fs-table">
            <thead><tr>{thead}</tr></thead>
            <tbody>{''.join(tbody_rows)}</tbody>
        </table>
    </div>
    """

    stats_html = ""
    if pq_df is not None and best_model in pq_df.columns:
        stat_rows: List[str] = []
        best_vals = pq_df[best_model].to_numpy()
        for col in pq_df.columns:
            if col == best_model:
                continue
            other_vals = pq_df[col].to_numpy()
            mean_diff = float(np.mean(best_vals - other_vals))
            _, pval = ttest_rel(best_vals, other_vals)
            sig = "Significant (p < 0.05)" if pval < 0.05 else "Not significant"
            sig_cls = "fs-tag-shared" if pval < 0.05 else "fs-tag-unique"
            stat_rows.append(
                f"""
                <tr>
                    <td><strong>{html.escape(best_model)} vs {html.escape(col)}</strong></td>
                    <td>{mean_diff:+.4f}</td>
                    <td>{pval:.4e}</td>
                    <td><span class="fs-mini-tag {sig_cls}">{sig}</span></td>
                </tr>
                """
            )
        stats_html = f"""
        <div class="fs-section-head" style="margin-top:16px;">
            <h3 class="fs-section-title">Paired t-Test Statistical Significance (nDCG@10)</h3>
            <span class="fs-meta">Computed live on <strong>{len(pq_df)}</strong> FiQA test queries</span>
        </div>
        <div class="fs-table-wrap">
            <table class="fs-table">
                <thead>
                    <tr><th>Comparison</th><th>Mean Delta</th><th>p-value</th><th>Status</th></tr>
                </thead>
                <tbody>{''.join(stat_rows)}</tbody>
            </table>
        </div>
        """

    error_html = ""
    if err_df is not None and not err_df.empty:
        cards: List[str] = []
        for _, row in err_df.iterrows():
            case = str(row.get("case", "")).lower()
            is_loss = "loss" in case
            cls = "loss" if is_loss else ""
            tag_cls = "fs-tag-unique" if is_loss else "fs-tag-shared"
            tag_txt = "Biggest Loss" if is_loss else "Biggest Gain"
            q_id = html.escape(str(row.get("query_id", "")))
            q_txt = html.escape(str(row.get("query", "")))
            sb = float(row.get("SBERT", 0.0))
            lm = float(row.get("LambdaMART", 0.0))
            rel = html.escape(str(row.get("relevant_text", "")))
            cards.append(
                f"""
                <div class="fs-case-card {cls}">
                    <div class="flex items-center justify-between">
                        <span class="fs-mini-tag {tag_cls}">{tag_txt}</span>
                        <span class="font-mono" style="font-size:0.74rem;color:#8E8E8E;">QID {q_id}</span>
                    </div>
                    <p style="margin:6px 0 4px 0;font-size:0.9rem;font-weight:600;color:#FFFFFF;">{q_txt}</p>
                    <div class="flex gap-3" style="font-size:0.78rem;color:#BDBDBD;margin-bottom:5px;font-variant-numeric:tabular-nums;">
                        <span>SBERT: <strong>{sb:.3f}</strong></span>
                        <span>LambdaMART: <strong style="color:#FFA726;">{lm:.3f}</strong></span>
                        <span>&Delta;: <strong>{lm - sb:+.3f}</strong></span>
                    </div>
                    <p style="margin:0;font-size:0.8rem;line-height:1.45;color:#8E8E8E;">{rel}...</p>
                </div>
                """
            )
        error_html = f"""
        <div class="fs-section-head" style="margin-top:18px;">
            <h3 class="fs-section-title">Error Analysis — Notable Query Shifts</h3>
            <span class="fs-meta">Loaded from results/evaluation/error_cases.csv</span>
        </div>
        <div class="fs-error-grid">{''.join(cards)}</div>
        """

    if story_mode == "best_model_identified":
        story_html = render_story_inline(
            "best_model_identified",
            custom_text=f"{best_model} achieved the highest {primary_metric} ({best_score:.4f})!",
            custom_sub=f"Evaluated on {query_count_label} FiQA test queries ({gains_text}).",
            custom_hint="Winner below \u2193",
        )
        final_state = "best_model_identified"
    else:
        story_html = render_story_inline(
            "evaluation_complete",
            custom_text="Evaluation completed! Let's examine the results.",
            custom_sub=(
                f"{len(test_df)} models evaluated on {query_count_label} test queries. "
                f"Top model: {best_model} ({primary_metric} = {best_score:.4f})."
            ),
            custom_hint="Charts & metrics below \u2193",
        )
        final_state = "evaluation_complete"

    return (
        final_state,
        story_html,
        summary_html,
        metrics_fig,
        winloss_fig,
        table_html,
        stats_html,
        error_html,
    )


# ---------------------------------------------------------------------------
# Gradio State-Driven Storytelling Callbacks
# ---------------------------------------------------------------------------
def on_query_typed(question: str, mode: str):
    q = (question or "").strip()
    if not q:
        return "welcome", render_story_sidebar("welcome")
    preview = q if len(q) <= 68 else f"{q[:65]}..."
    sub = (
        f'"{preview}" — Smart Search is ready.'
        if mode == CUSTOMER_MODE_LABEL
        else f'"{preview}"'
    )
    return (
        "query_entered",
        render_story_sidebar(
            "query_entered",
            custom_text="Got your question! Ready to search.",
            custom_sub=sub,
            custom_hint="Click Search \u2192",
        ),
    )


def handle_search(
    question: str,
    mode: str,
    method_label: str,
    top_k: int,
    boolean_mode: str,
):
    is_customer = mode != RESEARCH_MODE_LABEL
    effective_method = DEFAULT_SMART_METHOD if is_customer else method_label
    effective_k = DEFAULT_CUSTOMER_TOP_K if is_customer else int(top_k)
    display_method = (
        SMART_SEARCH_LABEL
        if is_customer
        else (
            f"{effective_method} ({boolean_mode})"
            if effective_method == "Boolean Retrieval"
            else effective_method
        )
    )

    q = (question or "").strip()
    if not q:
        yield (
            "no_results",
            render_story_sidebar(
                "no_results",
                custom_text="What financial information are we looking for today?",
                custom_sub="Enter a question first or click one of the sample queries above.",
                custom_hint="",
            ),
            _empty_state_html(
                "Waiting for your query",
                "Enter a financial research question and click Search to retrieve FiQA documents.",
            ),
            q,
        )
        return

    # State 1: Searching
    searching_sub = (
        "Using Smart Search to find and rank the most relevant financial documents."
        if is_customer
        else f"Running {display_method} for your Top-{effective_k} results."
    )
    yield (
        "searching",
        render_story_sidebar(
            "searching",
            custom_text="Searching the FiQA financial document collection...",
            custom_sub=searching_sub,
        ),
        _loading_html(
            f"Searching with {display_method}...",
            "First query loads the FiQA corpus, embeddings, and LambdaMART model into memory.",
        ),
        q,
    )

    try:
        key = METHOD_CANONICAL[effective_method]
        t0 = time.perf_counter()
        runs = ENGINE.run_multi(q, [key], k=effective_k, boolean_mode=boolean_mode)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        results = runs[key]
    except Exception as exc:
        yield (
            "search_error",
            render_story_sidebar("search_error", custom_sub=str(exc)),
            _error_html("Retrieval error", str(exc)),
            q,
        )
        return

    if not results:
        no_res_sub = (
            "Try broader keywords or rephrase your financial question."
            if is_customer
            else "Try broader keywords, switch to Semantic/Hybrid, or toggle Boolean OR mode."
        )
        yield (
            "no_results",
            render_story_sidebar("no_results", custom_sub=no_res_sub),
            render_search_results_html(
                q,
                effective_method,
                results,
                elapsed_ms,
                boolean_mode,
                display_override=display_method,
                is_customer_mode=is_customer,
            ),
            q,
        )
    else:
        count = len(results)
        noun = "document" if count == 1 else "documents"
        yield (
            "search_success",
            render_story_sidebar(
                "search_success",
                custom_text=f"I found {count} relevant {noun}! Check the top results.",
                custom_sub=f"Method: {display_method} ({elapsed_ms:.0f} ms).",
                custom_hint="Look right \u2192",
            ),
            render_search_results_html(
                q,
                effective_method,
                results,
                elapsed_ms,
                boolean_mode,
                display_override=display_method,
                is_customer_mode=is_customer,
            ),
            q,
        )


def handle_compare(
    question: str,
    selected_labels: List[str],
    top_k: int,
    boolean_mode: str,
):
    q = (question or "").strip()
    if not q:
        yield (
            "comparing",
            render_story_inline(
                "comparing",
                custom_text="Enter a query to compare retrieval techniques.",
                custom_sub="Every selected method will run on the exact same question.",
            ),
            _empty_plot("Enter a query and click Compare to plot score decay"),
            _empty_plot("Enter a query and click Compare to plot document overlap"),
            _empty_state_html(
                "Ready to compare",
                "Type a financial question, choose methods, and click Compare Methods.",
            ),
        )
        return

    if not selected_labels:
        yield (
            "no_results",
            render_story_inline(
                "no_results",
                custom_text="Select at least one retrieval method to compare.",
            ),
            _empty_plot("Select retrieval methods above"),
            _empty_plot("Select retrieval methods above"),
            _empty_state_html(
                "No methods selected",
                "Check two or more retrieval techniques to see side-by-side ranking differences.",
            ),
        )
        return

    yield (
        "searching",
        render_story_inline(
            "searching",
            custom_text="Comparing ranking performance across selected methods...",
            custom_sub=f"Running {', '.join(selected_labels)} on the same query.",
        ),
        _empty_plot("Computing score decay curves..."),
        _empty_plot("Computing Jaccard overlap matrix..."),
        _loading_html(
            f"Comparing {len(selected_labels)} retrieval techniques...",
            "Sharing query encoding across semantic, hybrid, and LambdaMART methods.",
        ),
    )

    try:
        keys = [METHOD_CANONICAL[label] for label in selected_labels]
        t0 = time.perf_counter()
        raw_runs = ENGINE.run_multi(q, keys, k=int(top_k), boolean_mode=boolean_mode)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        runs = {label: raw_runs[METHOD_CANONICAL[label]] for label in selected_labels}
        any_hits = any(len(v) > 0 for v in runs.values())
    except Exception as exc:
        yield (
            "search_error",
            render_story_inline("search_error", custom_sub=str(exc)),
            _empty_plot("Comparison error"),
            _empty_plot("Comparison error"),
            _error_html("Comparison failed", str(exc)),
        )
        return

    if not any_hits:
        yield (
            "no_results",
            render_story_inline("no_results"),
            _empty_plot("No matching documents"),
            _empty_plot("No matching documents"),
            render_compare_results_html(selected_labels, runs, elapsed_ms, boolean_mode),
        )
    else:
        total_unique = len({d for items in runs.values() for d, _ in items})
        yield (
            "comparing",
            render_story_inline(
                "comparing",
                custom_text=f"Compared {len(selected_labels)} methods — {total_unique} unique documents found!",
                custom_sub=f"Top-{int(top_k)} results & overlap computed in {elapsed_ms:.0f} ms.",
                custom_hint="See charts below \u2193",
            ),
            build_compare_score_chart(selected_labels, runs),
            build_compare_overlap_chart(selected_labels, runs),
            render_compare_results_html(selected_labels, runs, elapsed_ms, boolean_mode),
        )


def handle_run_evaluation(cutoff: str):
    """Generator walking cleanly: evaluating -> evaluation_complete (or error)."""
    yield (
        "evaluating",
        render_story_inline("evaluating"),
        _loading_html(
            "Analyzing FiQA evaluation metrics...",
            "Loading saved model scores, per-query nDCG@10 values, and running paired t-tests.",
        ),
        _empty_plot("Loading model comparison chart..."),
        _empty_plot("Loading per-query breakdown chart..."),
        "",
        "",
        "",
    )
    time.sleep(0.25)  # Brief beat so user clearly sees calculating storytelling state
    yield render_evaluation_bundle(cutoff=cutoff, story_mode="evaluation_complete")


def handle_highlight_best(cutoff: str):
    return render_evaluation_bundle(cutoff=cutoff, story_mode="best_model_identified")


def on_eval_tab_selected(cutoff: str):
    return render_evaluation_bundle(cutoff=cutoff, story_mode="evaluation_complete")


def on_cutoff_change(cutoff: str):
    test_df, _, _ = load_real_evaluation_data()
    if test_df is None or test_df.empty:
        return _empty_plot("No evaluation results available")
    return build_eval_metrics_chart(test_df, cutoff=cutoff)


def toggle_boolean_mode(method_label: str):
    return (
        gr.update(visible=(method_label == "Boolean Retrieval")),
        render_technique_help_html(method_label),
    )


def toggle_search_mode(mode: str, current_method: str):
    is_research = mode == RESEARCH_MODE_LABEL
    if is_research:
        story_sub = f"Research Mode active. Select any technique below (currently {current_method})."
        story_state = "comparing"
        story_html = render_story_sidebar(
            "comparing",
            custom_text="Research Mode enabled!",
            custom_sub=story_sub,
            custom_hint="",
        )
    else:
        story_state = "welcome"
        story_html = render_story_sidebar(
            "welcome",
            custom_text="What financial information are we looking for today?",
            custom_sub="Smart Search combines keyword and semantic search with ML ranking.",
            custom_hint="",
        )
    return (
        gr.update(visible=(not is_research)),
        gr.update(visible=is_research),
        story_state,
        story_html,
    )


# ---------------------------------------------------------------------------
# Gradio Theme & One-Page Dashboard Layout
# ---------------------------------------------------------------------------
def build_theme() -> gr.themes.Base:
    return gr.themes.Base(
        primary_hue="orange",
        secondary_hue="amber",
        neutral_hue="zinc",
        font=[
            gr.themes.Font("Inter"),
            gr.themes.Font("Segoe UI"),
            gr.themes.Font("system-ui"),
            gr.themes.Font("sans-serif"),
        ],
    ).set(
        body_background_fill="#0B0B0B",
        body_text_color="#FFFFFF",
        background_fill_primary="#171717",
        background_fill_secondary="#202020",
        border_color_primary="#2B2B2B",
        button_primary_background_fill="#FF8C00",
        button_primary_background_fill_hover="#FFA726",
        button_primary_text_color="#0B0B0B",
    )


def build_app() -> gr.Blocks:
    with gr.Blocks(title="FINSEARCH — Financial IR & Ranking Dashboard") as demo:
        # Centralized state-driven storytelling tracker
        app_state = gr.State("welcome")

        gr.HTML(render_header_html(), elem_classes=["clean-block"])

        with gr.Tabs(elem_id="finsearch-tabs"):
            # ===================== SECTION 1: SEARCH =====================
            with gr.Tab("Search", id="tab-search") as tab_search:
                with gr.Column(elem_classes=["control-card"]):
                    with gr.Row(elem_classes=["mode-toggle-row"]):
                        search_mode = gr.Radio(
                            choices=[CUSTOMER_MODE_LABEL, RESEARCH_MODE_LABEL],
                            value=CUSTOMER_MODE_LABEL,
                            label="Search Mode",
                            info="Customer Mode uses Smart Search automatically. Enable Research Mode for algorithm controls.",
                            scale=3,
                            elem_classes=["mode-toggle"],
                        )
                    with gr.Row():
                        search_input = gr.Textbox(
                            label="Financial Research Query",
                            placeholder="Ask your financial research question...",
                            lines=1,
                            scale=5,
                            elem_classes=["search-input"],
                        )
                        search_btn = gr.Button(
                            "Search \u2192",
                            variant="primary",
                            scale=1,
                            elem_classes=["primary-orange"],
                        )

                    # Customer Mode (default): simple Smart Search label + plain explanation
                    smart_search_info = gr.HTML(
                        render_smart_search_banner(),
                        visible=True,
                        elem_classes=["clean-block"],
                    )

                    # Research Mode (hidden by default): full 6-algorithm controls + tooltips
                    with gr.Column(visible=False, elem_classes=["fs-research-panel"]) as research_controls:
                        with gr.Row():
                            search_method = gr.Dropdown(
                                choices=SEARCH_METHODS,
                                value=DEFAULT_SMART_METHOD,
                                label="Retrieval Technique (Research Experiment)",
                                info="Select any individual retrieval or ranking algorithm for controlled experiments.",
                                scale=3,
                            )
                            search_bool_mode = gr.Radio(
                                choices=["AND", "OR"],
                                value="AND",
                                label="Boolean Operator",
                                visible=False,
                                scale=1,
                            )
                            search_topk = gr.Slider(
                                minimum=1,
                                maximum=10,
                                value=DEFAULT_CUSTOMER_TOP_K,
                                step=1,
                                label="Top-K Results",
                                scale=2,
                            )
                        technique_help = gr.HTML(
                            render_technique_help_html(DEFAULT_SMART_METHOD),
                            elem_classes=["clean-block"],
                        )

                    with gr.Row(elem_classes=["sample-row"]):
                        sample_btns = [
                            gr.Button(q, size="sm", variant="secondary")
                            for q in SAMPLE_QUERIES
                        ]

                # Frameless character floating directly on #0B0B0B beside actual result cards!
                with gr.Row(elem_classes=["story-split-row"]):
                    search_story = gr.HTML(
                        render_story_sidebar("welcome"),
                        scale=1,
                        min_width=220,
                        elem_classes=["clean-block"],
                    )
                    search_output = gr.HTML(
                        _empty_state_html(
                            "Your financial research results will appear here",
                            "Enter a financial question above and click Search. "
                            "Smart Search automatically finds and ranks the most relevant FiQA documents.",
                        ),
                        scale=4,
                        elem_classes=["clean-block"],
                    )

            # ===================== SECTION 2: COMPARE ====================
            with gr.Tab("Compare", id="tab-compare") as tab_compare:
                compare_story = gr.HTML(
                    render_story_inline("comparing"),
                    elem_classes=["clean-block"],
                )
                with gr.Column(elem_classes=["control-card"]):
                    with gr.Row():
                        compare_input = gr.Textbox(
                            label="Shared Query for Comparison",
                            placeholder="Ask your financial research question...",
                            lines=1,
                            scale=5,
                            elem_classes=["search-input"],
                        )
                        compare_btn = gr.Button(
                            "Compare Methods",
                            variant="primary",
                            scale=1,
                            elem_classes=["primary-orange"],
                        )
                    with gr.Row():
                        compare_methods = gr.CheckboxGroup(
                            choices=COMPARE_METHODS,
                            value=["BM25", "Semantic", "Hybrid", "Hybrid + LambdaMART"],
                            label="Retrieval Techniques to Compare",
                            scale=4,
                        )
                        compare_bool_mode = gr.Radio(
                            choices=["AND", "OR"],
                            value="AND",
                            label="Boolean Mode",
                            scale=1,
                        )
                        compare_topk = gr.Slider(
                            minimum=1,
                            maximum=10,
                            value=5,
                            step=1,
                            label="Top-K Results",
                            scale=2,
                        )

                with gr.Row():
                    compare_score_plot = gr.Plot(
                        value=_empty_plot("Run a comparison to view score curves"),
                        elem_classes=["plot-card"],
                    )
                    compare_overlap_plot = gr.Plot(
                        value=_empty_plot("Run a comparison to view document overlap"),
                        elem_classes=["plot-card"],
                    )

                compare_output = gr.HTML(
                    _empty_state_html(
                        "Side-by-side comparison ready",
                        "Run the same query across multiple retrieval methods to compare ranking "
                        "positions, normalized score decay, and shared vs unique documents.",
                    ),
                    elem_classes=["clean-block"],
                )

            # =================== SECTION 3: EVALUATION ===================
            with gr.Tab("Evaluation", id="tab-evaluation") as tab_eval:
                eval_story = gr.HTML(
                    render_story_inline("evaluation_ready"),
                    elem_classes=["clean-block"],
                )
                with gr.Row(elem_classes=["control-card"]):
                    eval_cutoff = gr.Radio(
                        choices=["@10", "@100"],
                        value="@10",
                        label="Chart Metric Cutoff",
                        scale=2,
                    )
                    eval_run_btn = gr.Button(
                        "Analyze Evaluation Results",
                        variant="secondary",
                        scale=1,
                        elem_classes=["secondary-dark"],
                    )
                    eval_best_btn = gr.Button(
                        "Highlight Best Model",
                        variant="primary",
                        scale=1,
                        elem_classes=["primary-orange"],
                    )

                eval_summary = gr.HTML(
                    _empty_state_html(
                        "Ready to analyze evaluation metrics",
                        "Open the Evaluation tab or click Analyze Evaluation Results to load saved FiQA test-split metrics.",
                    ),
                    elem_classes=["clean-block"],
                )
                with gr.Row():
                    eval_bar_plot = gr.Plot(
                        value=_empty_plot("Evaluation metrics chart loads here"),
                        elem_classes=["plot-card"],
                    )
                    eval_winloss_plot = gr.Plot(
                        value=_empty_plot("Per-query outcome chart loads here"),
                        elem_classes=["plot-card"],
                    )
                eval_table = gr.HTML("", elem_classes=["clean-block"])
                eval_stats = gr.HTML("", elem_classes=["clean-block"])
                eval_errors = gr.HTML("", elem_classes=["clean-block"])

        gr.HTML(
            """
            <div class="fs-footer">
                <span>FINSEARCH &middot; Financial Information Retrieval &amp; LambdaMART Ranking</span>
                <span>Dataset: FiQA (BEIR) &middot; Styling: Tailwind CSS &middot; UI: Gradio 6 + Plotly</span>
            </div>
            """,
            elem_classes=["clean-block"],
        )

        # ------------------- State-Driven Event Wiring -------------------
        search_mode.change(
            fn=toggle_search_mode,
            inputs=[search_mode, search_method],
            outputs=[smart_search_info, research_controls, app_state, search_story],
        )

        search_method.change(
            fn=toggle_boolean_mode,
            inputs=[search_method],
            outputs=[search_bool_mode, technique_help],
        )

        # Live query_entered state as user types
        search_input.input(
            fn=on_query_typed,
            inputs=[search_input, search_mode],
            outputs=[app_state, search_story],
        )

        # Search triggers (searching -> search_success / no_results / search_error)
        search_btn.click(
            fn=handle_search,
            inputs=[search_input, search_mode, search_method, search_topk, search_bool_mode],
            outputs=[app_state, search_story, search_output, compare_input],
        )
        search_input.submit(
            fn=handle_search,
            inputs=[search_input, search_mode, search_method, search_topk, search_bool_mode],
            outputs=[app_state, search_story, search_output, compare_input],
        )

        for btn, sample_q in zip(sample_btns, SAMPLE_QUERIES):
            btn.click(
                fn=lambda q=sample_q: q,
                outputs=[search_input],
            ).then(
                fn=handle_search,
                inputs=[search_input, search_mode, search_method, search_topk, search_bool_mode],
                outputs=[app_state, search_story, search_output, compare_input],
            )

        # Compare triggers
        compare_btn.click(
            fn=handle_compare,
            inputs=[compare_input, compare_methods, compare_topk, compare_bool_mode],
            outputs=[
                app_state,
                compare_story,
                compare_score_plot,
                compare_overlap_plot,
                compare_output,
            ],
        )
        compare_input.submit(
            fn=handle_compare,
            inputs=[compare_input, compare_methods, compare_topk, compare_bool_mode],
            outputs=[
                app_state,
                compare_story,
                compare_score_plot,
                compare_overlap_plot,
                compare_output,
            ],
        )

        # Tab transitions
        tab_search.select(
            fn=lambda: ("welcome", render_story_sidebar("welcome")),
            outputs=[app_state, search_story],
        )
        tab_compare.select(
            fn=lambda: ("comparing", render_story_inline("comparing")),
            outputs=[app_state, compare_story],
        )
        tab_eval.select(
            fn=on_eval_tab_selected,
            inputs=[eval_cutoff],
            outputs=[
                app_state,
                eval_story,
                eval_summary,
                eval_bar_plot,
                eval_winloss_plot,
                eval_table,
                eval_stats,
                eval_errors,
            ],
        )

        # Evaluation actions
        eval_cutoff.change(
            fn=on_cutoff_change,
            inputs=[eval_cutoff],
            outputs=[eval_bar_plot],
        )
        eval_run_btn.click(
            fn=handle_run_evaluation,
            inputs=[eval_cutoff],
            outputs=[
                app_state,
                eval_story,
                eval_summary,
                eval_bar_plot,
                eval_winloss_plot,
                eval_table,
                eval_stats,
                eval_errors,
            ],
        )
        eval_best_btn.click(
            fn=handle_highlight_best,
            inputs=[eval_cutoff],
            outputs=[
                app_state,
                eval_story,
                eval_summary,
                eval_bar_plot,
                eval_winloss_plot,
                eval_table,
                eval_stats,
                eval_errors,
            ],
        )

        # Pre-populate Evaluation tab with real saved CSV results on load
        demo.load(
            fn=lambda: render_evaluation_bundle("@10", "evaluation_complete")[1:],
            outputs=[
                eval_story,
                eval_summary,
                eval_bar_plot,
                eval_winloss_plot,
                eval_table,
                eval_stats,
                eval_errors,
            ],
        )

    return demo


def main() -> None:
    custom_css = CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else ""
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    demo = build_app()
    demo.queue()
    demo.launch(
        server_name="127.0.0.1",
        server_port=port,
        theme=build_theme(),
        css=custom_css,
        head=TAILWIND_HEAD,
        show_error=True,
        inbrowser=False,
    )


if __name__ == "__main__":
    main()
