"""Streamlit app for the Group 07 email and URL screening project."""

import logging
import re
import unicodedata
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
    },
    "url": {
        "id": "IMP1P1/isom5160-group07-p2-url-ph5",
        "revision": "413401b7021bc317496a3e28670530843fe796f0",
        "task": "text-classification",
        "max_tokens": 64,
    },
}
EMAIL_HYPOTHESIS = "This email is a {} attempt."
EMAIL_ALERT_THRESHOLD = 0.50
URL_ALERT_THRESHOLD = 0.70
URL_LABELS = {"benign": "Benign", "phishing": "Phishing", "malware": "Malware"}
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
def load_model(check, _token):
    settings = MODELS[check]
    tokenizer = AutoTokenizer.from_pretrained(
        settings["id"],
        revision=settings["revision"],
        token=_token,
        trust_remote_code=False,
    )
    # The NLI pipeline uses the tokenizer limit for the email and hypothesis pair.
    tokenizer.model_max_length = settings["max_tokens"]
    return pipeline(
        settings["task"],
        model=settings["id"],
        tokenizer=tokenizer,
        revision=settings["revision"],
        token=_token,
        device="cpu",
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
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
    token = read_hf_token()
    if not token:
        st.error("Set HF_TOKEN in the Streamlit secrets to access the private models.")
        return None
    try:
        with st.spinner("Loading the model and checking the input…"):
            return classify(load_model(check, token), text)
    except Exception as error:
        LOGGER.warning("Screening failed for %s (%s)", check, type(error).__name__)
        st.error("The check failed. Verify Hugging Face access and try again.")
        return None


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

    if score >= EMAIL_ALERT_THRESHOLD:
        st.warning("This email triggered a phishing alert.")
        recommended_action = (
            "Treat this email as untrusted and ignore its instructions. "
            "Verify the request through an official HSBC contact channel."
        )
    else:
        st.info("This email did not trigger a phishing alert.")
        recommended_action = "Confirm any request for payment or sensitive information with the sender directly."
    st.markdown(f"**Recommended action** — {recommended_action}")
    st.metric("Phishing score", f"{score:.2%}")
    st.caption(f"Alert threshold {EMAIL_ALERT_THRESHOLD:.0%}")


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
    if malicious_score > URL_ALERT_THRESHOLD:
        label = max(("phishing", "malware"), key=scores.__getitem__)
        st.warning(f"This URL triggered a {label} alert.")
        recommended_action = "Do not click this link. Open the service's official website directly."
    else:
        st.info("This URL did not trigger a malicious-link alert.")
        recommended_action = "Check the domain before opening the link or entering sensitive information."
    st.markdown(f"**Recommended action** — {recommended_action}")
    st.metric("Malicious URL score", f"{malicious_score:.2%}")
    st.caption(f"Alert threshold {URL_ALERT_THRESHOLD:.2%}")
    st.dataframe(
        [{"Class": name, "Score": f"{scores[label]:.2%}"} for label, name in URL_LABELS.items()],
        hide_index=True,
    )


def main():
    st.set_page_config(page_title="Email and URL Screening")
    st.title("Email and URL Screening")
    st.caption("HSBC Hong Kong · ISOM 5160 Group 07")

    email_tab, url_tab = st.tabs(["Email phishing", "Malicious URLs"])
    with email_tab:
        show_email_screen()
    with url_tab:
        show_url_screen()


if __name__ == "__main__":
    main()
