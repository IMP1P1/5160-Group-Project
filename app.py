"""Streamlit app for the Group 07 email and URL screening project."""

import logging
import re
import unicodedata
from html import escape
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import streamlit as st
from huggingface_hub import get_token
from transformers import AutoTokenizer, pipeline


MODELS = {
    "email": {
        "id": "IMP1P1/isom5160-group07-p1-email-phishing",
        "revision": "c66f8c39165e4416d285ada58743b3262efa8ea3",
        "task": "zero-shot-classification",
        "max_tokens": 128,
        "local_folder": "DeBERTa_Email_Phishing",
    },
    "url": {
        "id": "IMP1P1/isom5160-group07-p2-url-ph5",
        "revision": "413401b7021bc317496a3e28670530843fe796f0",
        "task": "text-classification",
        "max_tokens": 64,
        "local_folder": "Ph5_Malicious_URL",
    },
}
LOCAL_MODELS = Path(__file__).resolve().parent.parent.parent / "Group07_Dataset_files" / "Fine-tuned_Model_files"
EMAIL_HYPOTHESIS = "This email is a {} attempt."
EMAIL_ALERT_THRESHOLD = 0.50
URL_ALERT_THRESHOLD = 0.50
MEDIUM_RISK_MIN_SCORE = 0.40
MEDIUM_RISK_MAX_SCORE = 0.60
URL_LABELS = {"benign": "Benign", "phishing": "Phishing", "malware": "Malware"}
EMAIL_ACTIONS = {
    "high": (
        "Avoid replying to this email.",
        "Leave its links and attachments closed. If it claims to be from HSBC, forward it to phishing@hsbc.com.",
    ),
    "medium": (
        "Check with HSBC before acting.",
        "If the email is about your HSBC account, use the contact details on www.hsbc.com.hk to check the request.",
    ),
    "low": (
        "Review the email as usual.",
        "If the email asks you to sign in, open the HSBC HK App directly to check your account.",
    ),
}
URL_ACTIONS = {
    "high": (
        "Do not open this link.",
        "Use the HSBC HK App for banking. "
        "If you already entered your HSBC banking details, call HSBC immediately using the number on www.hsbc.com.hk.",
    ),
    "medium": (
        "Check the link before opening it.",
        "For HSBC banking, open the HSBC HK App or type www.hsbc.com.hk into your browser.",
    ),
    "low": (
        "Check the website before you sign in.",
        "Use the HSBC HK App or start at www.hsbc.com.hk when you need to sign in to your HSBC account.",
    ),
}
RESULT_STYLES = """
<style>
.screening-result {
    color: #f5f7fb;
    background: #171c26;
    border: 1px solid #384354;
    border-radius: 1rem;
    padding: clamp(0.85rem, 3vw, 1.25rem);
}
.screening-result[data-risk="high"] { --risk-color: #ff8883; --risk-tint: #452a32; }
.screening-result[data-risk="medium"] { --risk-color: #f5cc72; --risk-tint: #40351f; }
.screening-result[data-risk="low"] { --risk-color: #74dab0; --risk-tint: #1d3c35; }
.screening-result .screening-action {
    background: #222936;
    border: 1px solid #3b4659;
    border-inline-start: 0.25rem solid var(--risk-color);
    border-radius: 0.75rem;
    padding: 0.9rem 1rem;
    margin-bottom: 1rem;
}
.screening-result .screening-action-header,
.screening-result .screening-score-header,
.screening-result .screening-scale {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem 0.75rem;
}
.screening-result .screening-action-header h2 {
    color: #d6ddea;
    font-family: inherit;
    font-size: 0.95rem;
    font-weight: 650;
    line-height: 1.35;
    margin: 0;
    padding: 0;
}
.screening-result .screening-badge {
    color: var(--risk-color);
    background: var(--risk-tint);
    border-radius: 999px;
    padding: 0.2rem 0.7rem;
    font-size: 0.85rem;
    font-weight: 700;
    white-space: nowrap;
}
.screening-result .screening-action-title {
    color: #f5f7fb;
    font-size: clamp(1.2rem, 4vw, 1.65rem);
    font-weight: 700;
    line-height: 1.25;
    margin: 0.5rem 0 0.35rem;
}
.screening-result .screening-action-detail {
    color: #d6ddea;
    line-height: 1.45;
    margin: 0;
}
.screening-result .screening-score-label,
.screening-result .screening-status {
    color: #c6d0df;
    font-size: 0.9rem;
}
.screening-result .screening-score {
    display: block;
    color: var(--risk-color);
    font-size: clamp(2rem, 6vw, 2.65rem);
    line-height: 1.2;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
}
.screening-result .screening-track {
    position: relative;
    height: 0.55rem;
    margin-top: 0.6rem;
    border-radius: 999px;
    background: #3a4658;
}
.screening-result .screening-fill {
    display: block;
    height: 100%;
    border-radius: inherit;
    background: var(--risk-color);
}
.screening-result .screening-marker {
    position: absolute;
    top: -0.15rem;
    bottom: -0.15rem;
    width: 2px;
    transform: translateX(-50%);
    border-radius: 2px;
    background: #f5f7fb;
    box-shadow: 0 0 0 1px #171c26;
}
.screening-result .screening-scale,
.screening-result .screening-note {
    color: #c6d0df;
    font-size: 0.8rem;
    line-height: 1.4;
}
.screening-result .screening-scale { margin-top: 0.5rem; }
.screening-result .screening-note { margin: 0.85rem 0 0; }
</style>
"""
CONTACT_MASKS = (
    (re.compile(r"\b(?:https?://|hxxps?://|www\.)[^\s<>]+", re.IGNORECASE), "[URL]"),
    (re.compile(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}"), "[EMAIL_ADDRESS]"),
    (re.compile(r"(?<!\w)(?:\+?\d[ ().-]*){9,}\d(?!\w)"), "[NUMBER]"),
)
LOGGER = logging.getLogger(__name__)


def read_hf_token():
    try:
        token = st.secrets.get("HF_TOKEN")
    except FileNotFoundError:
        token = None
    if isinstance(token, str) and token.strip():
        return token.strip()
    return get_token()


@st.cache_resource(max_entries=1, show_spinner=False)
def load_model(check, local_path, _token):
    settings = MODELS[check]
    source = str(local_path) if local_path else settings["id"]
    hub_options = {} if local_path else {"revision": settings["revision"], "token": _token}
    tokenizer = AutoTokenizer.from_pretrained(
        source,
        trust_remote_code=False,
        local_files_only=bool(local_path),
        **hub_options,
    )
    # The NLI pipeline uses the tokenizer limit for the email and hypothesis pair.
    tokenizer.model_max_length = settings["max_tokens"]
    return pipeline(
        settings["task"],
        model=source,
        tokenizer=tokenizer,
        device="cpu",
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True, "local_files_only": bool(local_path)},
        **hub_options,
    )


def clean_email_text(value):
    """Apply the same normalization and contact masks used for P1 training."""
    text = unicodedata.normalize("NFKC", value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch) != "Cc")
    for pattern, replacement in CONTACT_MASKS:
        text = pattern.sub(replacement, text)
    return text.strip()


def prepare_url(value):
    """Keep the scheme, host and path used by the P2 evaluation dataset."""
    url = value.strip()
    if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in url) or "\\" in url:
        raise ValueError("Enter one valid HTTP or HTTPS URL.")
    try:
        parts = urlsplit(url)
        host = parts.hostname
        _ = parts.port
    except ValueError:
        raise ValueError("Enter one valid HTTP or HTTPS URL.") from None
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError("Enter a complete URL beginning with http:// or https://.")
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def classify_email(classifier, text):
    result = classifier(
        text,
        candidate_labels=["phishing"],
        hypothesis_template=EMAIL_HYPOTHESIS,
        multi_label=True,
    )
    score = float(result["scores"][0])
    if not 0 <= score <= 1:
        raise ValueError("The email model returned an invalid score.")
    return score


def classify_url(classifier, url):
    result = classifier(url, top_k=None, truncation=True, max_length=MODELS["url"]["max_tokens"])
    scores = {item["label"].lower(): float(item["score"]) for item in result}
    if scores.keys() != URL_LABELS.keys() or not all(0 <= score <= 1 for score in scores.values()):
        raise ValueError("The URL model returned invalid scores.")
    return scores


def run_check(check, text, classify):
    local_path = LOCAL_MODELS / MODELS[check]["local_folder"] if LOCAL_MODELS.is_dir() else None
    token = None if local_path else read_hf_token()
    if local_path and not (local_path / "model.safetensors").is_file():
        st.error(f"The bundled model files are missing from {local_path.name}.")
        return None
    if not local_path and not token:
        st.error("Set HF_TOKEN in the Streamlit secrets to access the private models.")
        return None
    try:
        with st.spinner("Loading the model and checking the input…"):
            return classify(load_model(check, local_path, token), text)
    except Exception as error:
        LOGGER.warning("Screening failed for %s (%s)", check, type(error).__name__)
        st.error("The check failed. Verify the bundled model files." if local_path else
                 "The check failed. Verify Hugging Face access and try again.")
        return None


def show_risk_result(*, score, threshold, alert_at_threshold, score_label, alert_label, actions):
    if alert_at_threshold:
        alert = score >= threshold
        alert_rule = "at or above"
    else:
        alert = score > threshold
        alert_rule = "above"

    if score > MEDIUM_RISK_MAX_SCORE:
        risk = "high"
    elif score >= MEDIUM_RISK_MIN_SCORE:
        risk = "medium"
    else:
        risk = "low"

    title, detail = actions[risk]
    status = alert_label if alert else "Below alert threshold"
    threshold_text = f"Alert threshold {threshold:.0%}"
    st.html(
        f"""
        <section class="screening-result" data-risk="{risk}" aria-label="{escape(score_label)} result">
            <div class="screening-action">
                <div class="screening-action-header">
                    <h2>Recommended action</h2>
                    <span class="screening-badge">{risk.capitalize()} risk</span>
                </div>
                <p class="screening-action-title">{escape(title)}</p>
                <p class="screening-action-detail">{escape(detail)}</p>
            </div>
            <div class="screening-score-header">
                <div>
                    <span class="screening-score-label">{escape(score_label)}</span>
                    <strong class="screening-score">{score:.2%}</strong>
                </div>
                <span class="screening-status">{escape(status)}</span>
            </div>
            <div class="screening-track" role="meter" aria-label="{escape(score_label)}"
                 aria-valuemin="0" aria-valuemax="100" aria-valuenow="{score * 100:.6f}"
                 aria-valuetext="{score:.2%}. {threshold_text}. {risk.capitalize()} risk.">
                <span class="screening-fill" style="width: {score:.6%}" aria-hidden="true"></span>
                <span class="screening-marker" style="left: {threshold:.6%}" aria-hidden="true"></span>
            </div>
            <div class="screening-scale" aria-hidden="true">
                <span>0%</span><span>{threshold_text}</span><span>100%</span>
            </div>
            <p class="screening-note">
                The model can miss threats or flag legitimate content. Use the score as one signal.<br>
                Higher scores indicate more risk. Scores from {MEDIUM_RISK_MIN_SCORE:.0%} to
                {MEDIUM_RISK_MAX_SCORE:.0%} show Medium risk. Alerts appear {alert_rule} {threshold:.0%}.
            </p>
        </section>
        """
    )


def show_email_screen():
    with st.form("email_form"):
        subject = st.text_input("Email subject (optional)")
        body = st.text_area("English email body", height=180)
        submitted = st.form_submit_button("Check email", type="primary")

    if submitted:
        st.session_state.pop("email_result", None)
        clean_body = clean_email_text(body)
        if not clean_body:
            st.warning("Enter the email body to run the check.")
            return
        email = f"{clean_email_text(subject)}\n{clean_body}"
        st.session_state["email_result"] = run_check("email", email, classify_email)

    score = st.session_state.get("email_result")
    if score is None:
        return

    show_risk_result(
        score=score,
        threshold=EMAIL_ALERT_THRESHOLD,
        alert_at_threshold=True,
        score_label="Phishing score",
        alert_label="Phishing alert",
        actions=EMAIL_ACTIONS,
    )


def show_url_screen():
    with st.form("url_form"):
        raw_url = st.text_input("URL", placeholder="https://example.org/help")
        submitted = st.form_submit_button("Check URL", type="primary")

    if submitted:
        st.session_state.pop("url_result", None)
        try:
            url = prepare_url(raw_url)
        except ValueError as error:
            st.warning(str(error))
            return
        st.session_state["url_result"] = run_check("url", url, classify_url)

    scores = st.session_state.get("url_result")
    if scores is None:
        return

    malicious_score = 1.0 - scores["benign"]
    label = max(("phishing", "malware"), key=scores.__getitem__)
    show_risk_result(
        score=malicious_score,
        threshold=URL_ALERT_THRESHOLD,
        alert_at_threshold=True,
        score_label="Malicious URL score",
        alert_label=f"{URL_LABELS[label]} alert",
        actions=URL_ACTIONS,
    )
    st.dataframe(
        [{"Class": name, "Score": f"{scores[label]:.2%}"} for label, name in URL_LABELS.items()],
        hide_index=True,
    )


def main():
    st.set_page_config(page_title="Email and URL Screening")
    st.title("Email and URL Screening")
    st.caption("HSBC Hong Kong · ISOM 5160 Group 07")
    st.html(RESULT_STYLES)

    email_tab, url_tab = st.tabs(["Email phishing", "Malicious URLs"])
    with email_tab:
        show_email_screen()
    with url_tab:
        show_url_screen()


if __name__ == "__main__":
    main()
