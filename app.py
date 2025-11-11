import json
import re
from datetime import datetime
from typing import Any, Dict, List, Tuple

import pandas as pd
import streamlit as st
from groq import Groq
from pymongo import MongoClient

# ---------------- Page ----------------
st.set_page_config(page_title="Retail Sales Analysis", layout="wide")
st.title("Retail Sales Analysis")

# ---------------- Secrets ----------------
DEPLOY_ASR_KEY = st.secrets.get("ASR_KEY")
DEPLOY_TEXT_KEY = st.secrets.get("TEXT_KEY")
DEPLOY_MONGO_URI = st.secrets.get("MONGO_URI")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.subheader("Credentials")

    using_deploy_secrets = bool(DEPLOY_ASR_KEY and DEPLOY_TEXT_KEY and DEPLOY_MONGO_URI)
    if using_deploy_secrets:
        st.success("Using deployment secrets")
        ASR_KEY = DEPLOY_ASR_KEY
        TEXT_KEY = DEPLOY_TEXT_KEY
        MONGO_URI = DEPLOY_MONGO_URI
    else:
        ASR_KEY = st.text_input("Speech key", type="password")
        TEXT_KEY = st.text_input("Text key", type="password")
        MONGO_URI = st.text_input("MongoDB URI", type="password")

    st.subheader("Audio")
    audio_file = st.file_uploader("Upload file", type=["m4a", "mp3", "wav", "mp4", "aac"])
    run_btn = st.button("Run analysis")

# ---------------- Prompts and Schema ----------------
SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "sales_outcome": {
            "type": "OBJECT",
            "properties": {
                "label": {"type": "string", "enum": ["Sale", "No Sale", "Maybe"]},
                "confidence": {"type": "number"},
                "evidence": {"type": "ARRAY", "items": {"type": "string"}}
            },
            "required": ["label", "confidence"]
        },
        "overall_performance": {
            "type": "OBJECT",
            "properties": {
                "score": {"type": "number"},
                "out_of": {"type": "integer"},
                "confidence": {"type": "number"}
            },
            "required": ["score", "out_of"]
        },
        "detailed_performance": {
            "type": "OBJECT",
            "properties": {
                "building_rapport": {"type": "OBJECT","properties": {"score": {"type": "number"}, "evidence": {"type": "ARRAY","items": {"type": "string"}}},"required": ["score"]},
                "product_expertise": {"type": "OBJECT","properties": {"score": {"type": "number"}, "evidence": {"type": "ARRAY","items": {"type": "string"}}},"required": ["score"]},
                "value_framing": {"type": "OBJECT","properties": {"score": {"type": "number"}, "evidence": {"type": "ARRAY","items": {"type": "string"}}},"required": ["score"]},
                "objection_handling": {"type": "OBJECT","properties": {"score": {"type": "number"}, "evidence": {"type": "ARRAY","items": {"type": "string"}}},"required": ["score"]},
                "cross_selling": {"type": "OBJECT","properties": {"score": {"type": "number"}, "evidence": {"type": "ARRAY","items": {"type": "string"}}},"required": ["score"]},
                "buying_intent_establishment": {"type": "OBJECT","properties": {"score": {"type": "number"}, "evidence": {"type": "ARRAY","items": {"type": "string"}}},"required": ["score"]},
                "motivation_probing": {"type": "OBJECT","properties": {"score": {"type": "number"}, "evidence": {"type": "ARRAY","items": {"type": "string"}}},"required": ["score"]},
                "budget_handling": {"type": "OBJECT","properties": {"score": {"type": "number"}, "evidence": {"type": "ARRAY","items": {"type": "string"}}},"required": ["score"]}
            },
            "required": [
                "building_rapport", "product_expertise", "value_framing",
                "objection_handling", "cross_selling", "buying_intent_establishment",
                "motivation_probing", "budget_handling"
            ]
        },
        "key_moments": {
            "type": "OBJECT",
            "properties": {
                "what_went_well": {"type": "ARRAY","items": {"type": "string"}},
                "focus_areas": {"type": "ARRAY","items": {"type": "string"}}
            },
            "required": ["what_went_well", "focus_areas"]
        },
        "sales_technique_analysis": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "technique": {"type": "string"},
                    "score": {"type": "number"},
                    "out_of": {"type": "integer"},
                    "examples": {"type": "ARRAY","items": {"type": "string"}}
                },
                "required": ["technique", "score", "out_of"]
            }
        },
        "additional_insights": {"type": "ARRAY","items": {"type": "string"}}
    },
    "required": ["sales_outcome", "overall_performance", "detailed_performance"]
}

TASK_PROMPT = """
# Retail Sales Conversation Analysis

Objective
Return one JSON object that scores the interaction, cites timestamped evidence, highlights key moments, and includes an overall confidence score.

Input
Transcript with time ranges like "[mm.ss–mm.ss] text".

Scoring policy
- All scores are integers 0–5 only.
- If a metric has 0 valid evidence items → score = 0.
- Scores ≥3 require at least 2 timestamped evidence examples.
- A factual error caps Product Expertise at 2.
- Missing behaviors cap:
  • No trial close → Buying Intent Establishment ≤2
  • No explicit needs questions → Motivation Probing ≤2
  • No price discussion after a cost mention → Budget Handling ≤2
  • No add-on suggestion → Cross Selling ≤1
  • No acknowledgment + resolution loop on an objection → Objection Handling ≤2

Outcome coupling
- Sale: normal scoring.
- Maybe: Overall ≤3 unless clear next step or commitment.
- No Sale: if objection unresolved → Objection Handling ≤2.

Score anchors
- 5: multiple targeted behaviors, correct facts, strong closure, ≥3 evidence.
- 4: strong performance with minor miss, ≥2 evidence.
- 3: present but generic or incomplete, ≥2 evidence.
- 2: weak or partial attempt, ≥1 evidence.
- 1: token effort, ≥1 evidence.
- 0: missing or contradicted.

Metrics
- Building Rapport
- Product Expertise
- Value Framing
- Objection Handling
- Cross Selling
- Buying Intent Establishment
- Motivation Probing
- Budget Handling

Evidence rules
- Use short quotes prefixed by timestamps, e.g., "[89.13–92.13] Would you like to try...".
- Do not invent content.
- Include at least one evidence item showing why a cap was applied if relevant.
- Avoid reusing the same quote for more than two metrics.

Pauses
- Treat a long pause as a gap ≥5 seconds. If it affects flow, note it in "additional_insights" with surrounding timestamps.

Output contract
- Strict JSON only. No prose.
- "overall_performance.score" = rounded average of eight metrics.
- Add "overall_performance.confidence" 0–100 estimating certainty of scoring quality.

Techniques block
Include exactly three items:
- Buying Intent Establishment
- Motivation Probing
- Budget Constraint Handling
Each contains a score out_of 5 and 1–3 timestamped evidence examples.
"""

SYSTEM_PROMPT = (
    "You are a retail conversation analyst. Evaluate timestamped store-floor sales dialogs. "
    "Compute scores against the rubric, extract concise evidence with timestamps, and output strict JSON only, "
    "matching the provided schema. Do not include extra text."
)

# ---------------- Helpers ----------------
def strip_ts_prefix(line: str) -> str:
    return re.sub(r"^\s*\[[^\]]+\]\s*", "", str(line)).strip()

def transcript_plain(segments: List[Dict[str, Any]]) -> str:
    texts = []
    for seg in segments or []:
        t = str(seg.get("text", "")).strip()
        if t:
            texts.append(t)
    return " ".join(texts).strip()

def try_parse_json(payload: str) -> Tuple[Dict[str, Any], str]:
    i, j = payload.find("{"), payload.rfind("}")
    if i == -1 or j == -1 or j <= i:
        return {}, "No JSON object detected"
    blob = payload[i:j+1]
    blob = blob.replace("“", '"').replace("”", '"').replace("’", "'")
    blob = re.sub(r",(\s*[}\]])", r"\1", blob)
    try:
        return json.loads(blob), ""
    except Exception as e:
        return {}, f"JSON parse error: {e}"

def score_table(d: Dict[str, Any]) -> pd.DataFrame:
    perf = d.get("detailed_performance", {})
    rows = []
    for k, v in perf.items():
        rows.append({
            "metric": k.replace("_", " ").title(),
            "score": v.get("score", 0),
            "evidence_count": len(v.get("evidence", []) or [])
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("metric").reset_index(drop=True)
    return df

def _fmt_ts_dot(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = int(round(sec - m * 60))
    return f"{m:02d}.{s:02d}"

# ---------------- Main ----------------
if run_btn:
    if not ASR_KEY or not TEXT_KEY:
        st.error("Enter both credentials")
        st.stop()
    if not MONGO_URI:
        st.error("Enter MongoDB URI")
        st.stop()
    if not audio_file:
        st.error("Upload an audio file")
        st.stop()

    speech = Groq(api_key=ASR_KEY)
    textgen = Groq(api_key=TEXT_KEY)

    st.subheader("Transcription")
    with st.spinner("Processing"):
        tx = speech.audio.transcriptions.create(
            file=(audio_file.name, audio_file.read()),
            model="whisper-large-v3-turbo",
            temperature=0,
            response_format="verbose_json",
        )
        segments = getattr(tx, "segments", None)
        if segments is None and isinstance(tx, dict):
            segments = tx.get("segments", [])

        convo = transcript_plain(segments)

        segments_ts: List[Dict[str, Any]] = []
        for seg in (segments or []):
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", start))
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            segments_ts.append({
                "start_sec": start,
                "end_sec": end,
                "start_ts": _fmt_ts_dot(start),
                "end_ts": _fmt_ts_dot(end),
                "range": f"[{_fmt_ts_dot(start)}–{_fmt_ts_dot(end)}]",
                "text": text,
            })

    st.success("Done")
    with st.expander("Conversation"):
        st.write(convo if convo else "(empty)")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Schema:\n"
                + json.dumps(SCHEMA, ensure_ascii=False)
                + "\n\nInstructions:\n"
                + TASK_PROMPT
                + "\n\nTranscript:\n"
                + "\n".join(f"{seg['range']} {seg['text']}" for seg in segments_ts)
            ),
        },
    ]

    st.subheader("Analysis")
    with st.spinner("Scoring the conversation"):
        stream = textgen.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=messages,
            temperature=0.2,
            max_completion_tokens=2048,
            top_p=0.9,
            stream=True,
            response_format={"type": "json_object"},
        )
        buffer = ""
        for chunk in stream:
            d = chunk.choices[0].delta
            if d and getattr(d, "content", None) is not None:
                buffer += d.content

    data, err = try_parse_json(buffer)
    if err:
        st.error(err)
        st.stop()

    cols = st.columns([1, 1, 1, 2])
    so = data.get("sales_outcome", {}) or {}
    op = data.get("overall_performance", {}) or {}

    with cols[0]:
        st.metric("Outcome", so.get("label", "Unknown"))
    with cols[1]:
        if isinstance(so.get("confidence"), (int, float)):
            st.metric("Outcome confidence", f"{int(so['confidence'])}/100")
    with cols[2]:
        st.metric("Overall score", f"{op.get('score', 0)}/{op.get('out_of', 5)}")
    with cols[3]:
        if isinstance(op.get("confidence"), (int, float)):
            st.metric("Scoring confidence", f"{int(op['confidence'])}/100")

    st.divider()
    st.markdown("### Detailed performance")

    df = score_table(data)
    left, right = st.columns([1.2, 1])
    with left:
        if not df.empty:
            st.dataframe(df, use_container_width=True, hide_index=True)
    with right:
        if not df.empty:
            st.bar_chart(df[["metric", "score"]].set_index("metric"))

    perf = data.get("detailed_performance", {}) or {}
    if perf:
        st.markdown("#### Metric highlights")
        for m, body in perf.items():
            with st.expander(m.replace("_", " ").title()):
                st.write(f"Score: {body.get('score', 0)}/5")
                for s in (body.get("evidence", []) or [])[:5]:
                    st.markdown(f"- {strip_ts_prefix(s)}")

    st.divider()
    st.markdown("### Techniques")
    for t in data.get("sales_technique_analysis", []) or []:
        with st.expander(t.get("technique", "Technique")):
            st.write(f"Score: {t.get('score', 0)}/{t.get('out_of', 5)}")
            for s in (t.get("examples", []) or [])[:5]:
                st.markdown(f"- {strip_ts_prefix(s)}")

    st.divider()
    km = data.get("key_moments", {}) or {}
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### What went well")
        for s in km.get("what_went_well", []) or []:
            st.markdown(f"- {s}")
    with c2:
        st.markdown("#### Focus areas")
        for s in km.get("focus_areas", []) or []:
            st.markdown(f"- {s}")

    st.divider()
    st.download_button(
        "Download results (JSON)",
        data=json.dumps(data, indent=2),
        file_name="retail_sales_analysis.json",
        mime="application/json",
    )

    # ---------------- MongoDB save ----------------
    try:
        client = MongoClient(MONGO_URI)
        db = client["sales_analytics"]
        collection = db["conversations"]
        doc = {
            "file_name": audio_file.name,
            "created_at": datetime.utcnow().isoformat() + "Z",
            "transcript_text": convo,
            "transcript_segments": segments_ts,
            "analysis": data
        }
        collection.insert_one(doc)
    except Exception as e:
        st.warning(f"Database save skipped: {e}")
