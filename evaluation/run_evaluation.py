"""Live evaluation runner for Mini RAG retrieval, citations, and grounded answers."""

import argparse
import io
import json
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
DEFAULT_DATASET_PATH = EVAL_DIR / "dataset.json"
DEFAULT_RESULTS_PATH = EVAL_DIR / "results.json"


def build_pdf_bytes(pages: list[list[str]]) -> bytes:
    """Create a valid multi-page Helvetica PDF from plain text lines."""

    def _stream(lines: list[str]) -> bytes:
        cmds = ["BT", "/F1 11 Tf", "50 740 Td", "16 TL"]
        for idx, line in enumerate(lines):
            esc = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            cmds.append(f"({esc}) Tj" if idx == 0 else f"T* ({esc}) Tj")
        cmds.append("ET")
        return "\n".join(cmds).encode("latin-1")

    # Object numbering: 1=Catalog, 2=Pages, 3..=Page objs, then Content objs, last=Font
    num_pages = len(pages)
    font_obj_num = 3 + 2 * num_pages
    page_kids = " ".join(f"{3 + i} 0 R" for i in range(num_pages))

    objects: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        f"2 0 obj\n<< /Type /Pages /Kids [{page_kids}] /Count {num_pages} >>\nendobj\n".encode(
            "latin-1"
        ),
    ]

    for i in range(num_pages):
        page_num = 3 + i
        content_num = 3 + num_pages + i
        objects.append(
            f"{page_num} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_num} 0 R /Resources << /Font << /F1 {font_obj_num} 0 R >> >> >>\nendobj\n".encode(
                "latin-1"
            )
        )

    for i, lines in enumerate(pages):
        content_num = 3 + num_pages + i
        stream_bytes = _stream(lines)
        objects.append(
            f"{content_num} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode(
                "latin-1"
            )
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )

    objects.append(
        f"{font_obj_num} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".encode(
            "latin-1"
        )
    )

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)
    xref = buf.tell()
    buf.write(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.write(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return buf.getvalue()


def http_json(base_url: str, method: str, path: str, payload=None, timeout: int = 90):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        f"{base_url}{path}", data=data, headers=headers, method=method
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def http_upload_pdf(
    base_url: str, filename: str, pdf_bytes: bytes, title: str, timeout: int = 90
):
    boundary = uuid.uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="title"\r\n\r\n{title}\r\n'.encode(
            "utf-8"
        ),
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: application/pdf\r\n\r\n"
        ).encode("utf-8")
        + pdf_bytes
        + f"\r\n--{boundary}--\r\n".encode("utf-8"),
    ]
    req = urllib.request.Request(
        f"{base_url}/api/documents/upload",
        data=b"".join(parts),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _normalize_for_match(text: str) -> str:
    """Normalize Unicode compatibility spaces/punctuation for string comparison."""
    nfkc = unicodedata.normalize("NFKC", text)
    nfkc = nfkc.replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")
    return " ".join(nfkc.split()).lower()


def wait_for_health(base_url: str, timeout_seconds: int = 20) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            status, body = http_json(base_url, "GET", "/api/health", timeout=3)
            if status == 200 and body.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"Backend did not become healthy at {base_url}")


def compute_retrieval_metrics(
    reranked_snippets: list[dict],
    expected_doc_ids: set[str],
    expected_sections: set[str],
) -> tuple[float | None, float | None]:
    """Compute Precision@K and Recall@K over the reranked context window."""
    if not expected_doc_ids:
        return None, None
    if not reranked_snippets:
        return 0.0, 0.0

    def _section_matches(snippet_section: str) -> bool:
        if not expected_sections:
            return True
        return any(exp.lower() in snippet_section.lower() for exp in expected_sections)

    relevant_hits = 0
    matched_targets: set[str] = set()
    for snip in reranked_snippets:
        doc_match = snip["document_id"] in expected_doc_ids
        sec_match = _section_matches(snip.get("section", ""))
        if doc_match and sec_match:
            relevant_hits += 1
            matched_targets.add(snip["document_id"])
            for exp in expected_sections:
                if exp.lower() in snip.get("section", "").lower():
                    matched_targets.add(exp)

    expected_targets = set(expected_doc_ids) | set(expected_sections)
    precision_at_k = round(relevant_hits / len(reranked_snippets), 4)
    recall_at_k = round(len(matched_targets) / len(expected_targets), 4)
    return precision_at_k, recall_at_k


def run_evaluation(
    base_url: str,
    dataset_path: Path,
    results_path: Path,
    top_k: int = 10,
) -> dict:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    run_tag = uuid.uuid4().hex[:8]
    doc_key_to_id: dict[str, str] = {}
    created_ids: list[str] = []

    try:
        wait_for_health(base_url)

        # 1. Ingest evaluation corpus documents
        ingested_summary = []
        for doc in dataset["corpus_documents"]:
            tagged_title = f"[EVAL {run_tag}] {doc['title']}"
            if doc["file_type"] == "text":
                _, created = http_json(
                    base_url,
                    "POST",
                    "/api/documents/ingest",
                    {"title": tagged_title, "text": doc["content"]},
                )
            elif doc["file_type"] == "pdf":
                pdf_bytes = build_pdf_bytes(doc["pages"])
                _, created = http_upload_pdf(
                    base_url,
                    f"eval_{run_tag}_{doc['filename']}",
                    pdf_bytes,
                    tagged_title,
                )
            else:
                raise ValueError(f"Unsupported corpus file_type: {doc['file_type']}")

            doc_id = created["document_id"]
            doc_key_to_id[doc["doc_key"]] = doc_id
            created_ids.append(doc_id)
            ingested_summary.append(
                {
                    "doc_key": doc["doc_key"],
                    "document_id": doc_id,
                    "file_type": created["file_type"],
                    "chunk_count": created["chunk_count"],
                }
            )

        # 2. Evaluate each QA pair against live retrieval + reranking + generation
        pair_results = []
        for pair in dataset["qa_pairs"]:
            _, res = http_json(
                base_url,
                "POST",
                "/api/chat/query",
                {"question": pair["question"], "top_k": top_k},
            )

            expected_doc_ids = {doc_key_to_id[k] for k in pair["expected_doc_keys"]}
            expected_sections = set(pair["expected_sections"])
            snippets = res.get("source_snippets", [])
            citations = res.get("citations", [])
            answer = res.get("answer", "")
            answered = bool(res.get("answered"))

            precision_k, recall_k = compute_retrieval_metrics(
                snippets, expected_doc_ids, expected_sections
            )

            if pair["expected_answered"]:
                normalized_answer = _normalize_for_match(answer)
                fact_hits = [
                    fact
                    for fact in pair["expected_fact_substrings"]
                    if _normalize_for_match(fact) in normalized_answer
                ]
                fact_recall = round(
                    len(fact_hits) / len(pair["expected_fact_substrings"]), 4
                )
                cited_doc_ids = {
                    s["document_id"]
                    for s in snippets
                    if s["chunk_id"] in {c["chunk_id"] for c in citations}
                }
                citation_valid = bool(citations) and bool(cited_doc_ids & expected_doc_ids)
                guardrail_pass = None
            else:
                fact_hits = []
                fact_recall = None
                citation_valid = None
                guardrail_pass = (not answered) and (len(citations) == 0)

            pair_results.append(
                {
                    "id": pair["id"],
                    "category": pair["category"],
                    "question": pair["question"],
                    "expected_answered": pair["expected_answered"],
                    "actual_answered": answered,
                    "answer": answer,
                    "automated_checks": {
                        "precision_at_k": precision_k,
                        "recall_at_k": recall_k,
                        "k_evaluated": len(snippets),
                        "expected_facts_matched": fact_hits,
                        "automated_fact_match_rate": fact_recall,
                        "citation_valid": citation_valid,
                        "guardrail_pass": guardrail_pass,
                    },
                    "human_judged_quality": {
                        "status": "pending_human_review",
                        "faithfulness_1_to_5": None,
                        "completeness_1_to_5": None,
                        "clarity_1_to_5": None,
                    },
                    "retrieval_info": res.get("retrieval_info"),
                    "citations_count": len(citations),
                    "citations": citations,
                    "token_usage": res.get("token_usage"),
                    "cost_estimate": res.get("cost_estimate"),
                    "duration_ms": res.get("duration_ms"),
                }
            )

        # Aggregate measured metrics
        answerable = [r for r in pair_results if r["expected_answered"]]
        unanswerable = [r for r in pair_results if not r["expected_answered"]]

        avg_precision = round(
            sum(r["automated_checks"]["precision_at_k"] for r in answerable)
            / len(answerable),
            4,
        )
        avg_recall = round(
            sum(r["automated_checks"]["recall_at_k"] for r in answerable)
            / len(answerable),
            4,
        )
        avg_fact_match = round(
            sum(r["automated_checks"]["automated_fact_match_rate"] for r in answerable)
            / len(answerable),
            4,
        )
        citation_accuracy = round(
            sum(1 for r in answerable if r["automated_checks"]["citation_valid"])
            / len(answerable),
            4,
        )
        guardrail_accuracy = round(
            sum(1 for r in unanswerable if r["automated_checks"]["guardrail_pass"])
            / len(unanswerable),
            4,
        )
        avg_latency_ms = round(
            sum(r["duration_ms"] for r in pair_results) / len(pair_results), 2
        )

        report = {
            "run_tag": run_tag,
            "executed_at": datetime.now(timezone.utc).isoformat(),
            "dataset_name": dataset["dataset_name"],
            "evaluation_mode": "live_providers",
            "corpus_ingested": ingested_summary,
            "summary_metrics": {
                "total_qa_pairs": len(pair_results),
                "answerable_pairs": len(answerable),
                "unanswerable_pairs": len(unanswerable),
                "mean_precision_at_k": avg_precision,
                "mean_recall_at_k": avg_recall,
                "automated_fact_match_rate": avg_fact_match,
                "citation_accuracy": citation_accuracy,
                "no_answer_guardrail_accuracy": guardrail_accuracy,
                "mean_total_latency_ms": avg_latency_ms,
                "human_judged_quality_status": "pending_human_review",
            },
            "results": pair_results,
        }
        results_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        for doc_id in created_ids:
            try:
                http_json(base_url, "DELETE", f"/api/documents/{doc_id}")
            except Exception as exc:
                print(f"Cleanup warning for {doc_id}: {exc}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Mini RAG evaluation suite.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8017")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--start-server",
        action="store_true",
        help="Start a temporary local Uvicorn server for this evaluation run.",
    )
    args = parser.parse_args()

    proc = None
    try:
        if args.start_server:
            port = args.base_url.rsplit(":", 1)[-1].split("/")[0]
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "app.main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    port,
                ],
                cwd=str(BACKEND_DIR),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        report = run_evaluation(
            base_url=args.base_url,
            dataset_path=args.dataset,
            results_path=args.output,
            top_k=args.top_k,
        )
        print(json.dumps(report["summary_metrics"], indent=2))
        return 0
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())

