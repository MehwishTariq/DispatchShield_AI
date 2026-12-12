"""Streamlit interface for the DispatchShield incident briefing pipeline."""

import hashlib
import html
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional, Protocol

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dispatchshield.application import _build_pipeline
from dispatchshield.domain.results import IncidentPayload
from dispatchshield.reporting.report_generator import ReportGenerator


class UploadedMedia(Protocol):
    name: str

    def getvalue(self) -> bytes: ...


def _file_signature(
    audio_file: Optional[UploadedMedia],
    image_file: Optional[UploadedMedia],
) -> tuple[str, str]:
    """Return stable signatures so a report is shown only for its uploaded inputs."""
    audio_signature = ""
    image_signature = ""
    if audio_file is not None:
        audio_signature = hashlib.sha256(audio_file.getvalue()).hexdigest()
    if image_file is not None:
        image_signature = hashlib.sha256(image_file.getvalue()).hexdigest()
    return audio_signature, image_signature


def _generate_report(
    audio_bytes: Optional[bytes],
    audio_name: Optional[str],
    image_bytes: Optional[bytes],
    image_name: Optional[str],
) -> dict[str, object]:
    """Run the existing pipeline using temporary paths for uploaded media."""
    with tempfile.TemporaryDirectory(prefix="dispatchshield-") as directory:
        temp_dir = Path(directory)
        audio_path = None
        image_path = None
        if audio_bytes is not None and audio_name is not None:
            audio_path = temp_dir / f"incident-audio{Path(audio_name).suffix.lower()}"
            audio_path.write_bytes(audio_bytes)
        if image_bytes is not None and image_name is not None:
            image_path = temp_dir / f"incident-image{Path(image_name).suffix.lower()}"
            image_path.write_bytes(image_bytes)

        payload = IncidentPayload(audio=audio_path, image=image_path)
        report = _build_pipeline(payload).process(payload)
        return ReportGenerator.to_dict(report)


def _report_card(report: dict[str, object], case_id: str) -> str:
    """Build the escaped HTML content for the triage card."""
    audio = report.get("audio", {})
    vision = report.get("vision", {})
    text = report.get("text", {})
    if not isinstance(audio, dict):
        audio = {}
    if not isinstance(vision, dict):
        vision = {}
    if not isinstance(text, dict):
        text = {}

    priority_value = str(report.get("priority_tier", "Unknown"))
    priority = html.escape(priority_value)
    severity_label = vision.get("severity_label")
    severity_value = (
        f"{severity_label} ({priority_value})"
        if severity_label is not None
        else priority_value
    )
    case_id = html.escape(case_id)
    severity = html.escape(severity_value.upper())
    location_mentions = text.get("location_mentions", [])
    location_value = (
        ", ".join(str(location) for location in location_mentions)
        if isinstance(location_mentions, list) and location_mentions
        else "Not identified"
    )
    location = html.escape(location_value)
    incident_type = html.escape(
        str(text.get("incident_type", "Not identified")).replace("_", " ").title()
    )
    setting = html.escape(
        str(text.get("setting", "Not identified")).replace("_", " ").title()
    )
    trapped = html.escape(str(text.get("trapped", "N/A")))
    injuries = html.escape(str(text.get("injuries", "N/A")))
    distress = html.escape(str(audio.get("distress_level", "Not assessed")))
    transcription_value = text.get("raw_text")
    transcription = html.escape(
        transcription_value.strip()
        if isinstance(transcription_value, str) and transcription_value.strip()
        else "No transcription available. Upload audio to generate one."
    )
    review_required = report.get("requires_human_dispatcher_review") is True
    review_label = (
        "HUMAN REVIEW REQUIRED" if review_required else "REVIEW NOT FLAGGED"
    )
    review_class = "review-required" if review_required else "review-clear"
    return f"""
    <div class="report-card triage-card">
      <div class="triage-heading">
        <div>
          <div class="eyebrow">DISPATCHSHIELD</div>
          <h2>Triage Card</h2>
        </div>
        <div class="review-badge {review_class}">{review_label}</div>
      </div>
      <div class="triage-overview">
        <div class="overview-field">
          <span>Case ID</span><strong>{case_id}</strong>
        </div>
        <div class="overview-field severity-field">
          <span>Severity / Priority</span><strong>{severity}</strong>
        </div>
      </div>
      <div class="location-field">
        <span>Location</span><strong>{location}</strong>
      </div>
      <section class="triage-section">
        <h3>Incident Details</h3>
        <div class="incident-details-grid">
          <div class="detail-field">
            <span>Incident Type</span><strong>{incident_type}</strong>
          </div>
          <div class="detail-field">
            <span>Setting</span><strong>{setting}</strong>
          </div>
          <div class="detail-field">
            <span>People Trapped</span><strong>{trapped}</strong>
          </div>
          <div class="detail-field">
            <span>Injuries</span><strong>{injuries}</strong>
          </div>
          <div class="detail-field">
            <span>Audio Distress</span><strong>{distress}</strong>
          </div>
        </div>
      </section>
      <section class="triage-section transcription-section">
        <h3>Transcription</h3>
        <div class="transcription-box">{transcription}</div>
      </section>
    </div>
    """


def _start_report_generation() -> None:
    st.session_state["dispatchshield_processing"] = True


def main() -> None:
    st.set_page_config(
        page_title="DispatchShield | Incident Briefing",
        page_icon="🛡️",
        layout="wide",
    )
    if "dispatchshield_processing" not in st.session_state:
        st.session_state["dispatchshield_processing"] = False

    st.markdown(
        """
        <style>
        .stApp {
          --primary-color: #16817e;
          --text-color: #172d45;
          --secondary-text-color: #536579;
          --background-color: #f3f6fb;
          --secondary-background-color: #ffffff;
          background: #f3f6fb;
          color: #172d45;
        }
        .stApp [data-testid="stMarkdownContainer"],
        .stApp [data-testid="stWidgetLabel"],
        .stApp [data-testid="stFileUploaderDropzoneInstructions"],
        .stApp [data-testid="stCaptionContainer"] {
          color: #172d45;
        }
        .stApp [data-testid="stFileUploaderDropzone"] button {
          color: #ffffff !important;
          background: #10243a !important;
          border-color: #10243a !important;
        }
        .stApp [data-testid="stFileUploaderDropzone"] button *,
        .stApp [data-testid="stFileUploaderDropzone"] button svg {
          color: #ffffff !important;
          fill: #ffffff !important;
          stroke: #ffffff !important;
        }
        .stApp [data-testid="stSpinner"],
        .stApp [data-testid="stSpinner"] svg,
        .stApp [data-testid="stSpinner"] [role="progressbar"] {
          color: #16817e !important;
          border-color: #16817e !important;
        }
        .stApp [data-testid="stSpinner"] svg {
          fill: none !important;
          stroke: #16817e !important;
        }
        .stApp [data-testid="stSpinner"] [role="progressbar"] {
          border-bottom-color: transparent !important;
        }
        .block-container { max-width: 1180px; padding-top: 2rem; }
        .hero { padding: 1.4rem 1.6rem; border-radius: 18px; color: white;
                background: linear-gradient(115deg, #10243a, #176b70);
                margin-bottom: 1.4rem; }
        .hero h1 { margin: 0; color: white; font-size: 2rem; }
        .hero p { margin: .45rem 0 0; color: #d7e9ed; }
        .report-card { background: #ffffff; border: 2px solid #f59e0b;
                       border-radius: 18px; padding: 1.25rem;
                       box-shadow: 0 8px 24px rgba(16, 36, 58, .07); }
        .triage-heading { display: flex; align-items: center;
                          justify-content: space-between; gap: .8rem;
                          margin-bottom: 1rem; }
        .eyebrow { color: #536579; font-size: .72rem; font-weight: 700;
                   letter-spacing: .1em; }
        .triage-card h2 { color: #10243a; margin: .2rem 0 0;
                          font-size: 1.4rem; }
        .review-badge { border-radius: 6px; padding: .45rem .6rem;
                        font-size: .68rem; font-weight: 800;
                        letter-spacing: .03em; text-align: center; }
        .review-required { color: #ffffff; background: #dc2626; }
        .review-clear { color: #155e75; background: #e0f2fe; }
        .triage-overview { display: grid;
                           grid-template-columns: 1fr 1fr; gap: .6rem; }
        .overview-field, .location-field, .detail-field {
          border: 1px solid #d5deea; background: #f8fafc;
          border-radius: 9px; padding: .65rem .75rem;
        }
        .overview-field span, .location-field span, .detail-field span {
          display: block; color: #536579; font-size: .7rem;
          font-weight: 700; text-transform: uppercase; margin-bottom: .25rem;
        }
        .overview-field strong, .location-field strong, .detail-field strong {
          color: #172d45; font-size: .9rem; overflow-wrap: anywhere;
        }
        .severity-field { border-color: #fecaca; background: #fff1f2; }
        .severity-field span, .severity-field strong { color: #b91c1c; }
        .location-field { margin-top: .6rem; }
        .triage-section { margin-top: 1rem; }
        .triage-card h3 { color: #10243a; font-size: .95rem;
                          margin: 0 0 .55rem; }
        .incident-details-grid { display: grid;
                                 grid-template-columns: 1fr 1fr; gap: .55rem; }
        .detail-field { padding: .55rem .65rem; }
        .detail-field span { font-size: .66rem; }
        .detail-field strong { font-size: .84rem; }
        .transcription-box { background: #10243a; border: 1px solid #d5deea;
                             border-radius: 9px; color: #ffffff;
                             line-height: 1.55; padding: .75rem;
                             white-space: pre-wrap; overflow-wrap: anywhere; }
        @media (max-width: 700px) {
          .triage-heading { align-items: flex-start; flex-direction: column; }
          .review-badge { text-align: left; }
        }
        </style>
        <div class="hero">
          <h1>DispatchShield</h1>
          <p>Upload incident evidence to generate a prioritized briefing.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    audio_col, image_col = st.columns(2, gap="large")
    with audio_col:
        st.subheader("Audio evidence")
        audio_file = st.file_uploader(
            "Upload audio",
            type=["wav", "mp3", "m4a", "flac", "ogg"],
            help="Audio is processed when you select Generate report.",
            key="incident_audio",
        )
    with image_col:
        st.subheader("Image evidence")
        image_file = st.file_uploader(
            "Upload an incident image",
            type=["png", "jpg", "jpeg", "webp"],
            key="incident_image",
        )
        if image_file is not None:
            st.image(
                image_file.getvalue(),
                caption=image_file.name,
                use_container_width=True,
            )

    input_signature = _file_signature(audio_file, image_file)
    is_processing = st.session_state["dispatchshield_processing"]
    st.button(
        "Generating report..." if is_processing else "Generate report",
        type="primary",
        disabled=(audio_file is None and image_file is None) or is_processing,
        use_container_width=True,
        on_click=_start_report_generation,
        key="generate_incident_report",
    )

    if st.session_state["dispatchshield_processing"]:
        processing_started = time.perf_counter()
        try:
            with st.spinner(
                "Analyzing incident evidence and preparing the briefing..."
            ):
                generated_report = _generate_report(
                    audio_file.getvalue() if audio_file is not None else None,
                    audio_file.name if audio_file is not None else None,
                    image_file.getvalue() if image_file is not None else None,
                    image_file.name if image_file is not None else None,
                )
        finally:
            processing_seconds = time.perf_counter() - processing_started
            st.session_state["dispatchshield_processing"] = False
        st.session_state["dispatchshield_report"] = generated_report
        st.session_state["dispatchshield_signature"] = input_signature
        st.session_state["dispatchshield_processing_seconds"] = processing_seconds
        st.rerun()

    report = st.session_state.get("dispatchshield_report")
    report_signature = st.session_state.get("dispatchshield_signature")
    if isinstance(report, dict) and report_signature == input_signature:
        st.markdown("### Generated report")
        processing_seconds = st.session_state.get(
            "dispatchshield_processing_seconds"
        )
        if isinstance(processing_seconds, (int, float)):
            st.caption(f"Processing time: {processing_seconds:.2f} seconds")
        report_col, json_col = st.columns([1.1, 0.9], gap="large")
        with report_col:
            case_hash = hashlib.sha256(
                "".join(input_signature).encode("ascii")
            ).hexdigest()[:10].upper()
            st.markdown(
                _report_card(report, f"DS-{case_hash}"),
                unsafe_allow_html=True,
            )
        with json_col:
            st.subheader("Raw JSON")
            st.code(json.dumps(report, indent=2, ensure_ascii=False), language="json")


if __name__ == "__main__":
    main()
