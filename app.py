"""
app.py
------
Streamlit user interface for the AI Email Assistant.
Run with:  streamlit run app.py
"""

import os

import streamlit as st
from dotenv import load_dotenv

# Load the API key from the .env file BEFORE importing our own modules.
load_dotenv()

from graph import build_graph, run_workflow  # noqa: E402

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
st.set_page_config(page_title="AI Email Assistant", page_icon="✉️", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1000px;}
    .hero {background: linear-gradient(135deg, #4f46e5, #7c3aed); color: white;
           padding: 1.4rem 1.8rem; border-radius: 14px; margin-bottom: 1.2rem;}
    .hero h1 {margin: 0; font-size: 2rem; color: white;}
    .hero p {margin: .3rem 0 0 0; opacity: .92;}
    .badge {color: white; padding: 6px 18px; border-radius: 999px; font-weight: 600;
            display: inline-block; font-size: 1.05rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_graph():
    """Compile the LangGraph workflow only once and reuse it."""
    return build_graph()


CATEGORY_STYLE = {
    "Academic": ("📚", "#2563eb"),
    "Work / Internship": ("💼", "#0f766e"),
    "Personal": ("🏠", "#9333ea"),
    "Meeting / Event": ("📅", "#d97706"),
    "Urgent": ("🚨", "#dc2626"),
    "Promotional": ("🏷️", "#db2777"),
    "Other": ("📂", "#64748b"),
}
PRIORITY_STYLE = {"High": ("🔴", "#dc2626"), "Medium": ("🟠", "#ea580c"), "Low": ("🟢", "#16a34a")}


# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------
def next_run_id() -> int:
    """Each new result gets a new id so editable widgets refresh with the new text."""
    st.session_state["run_counter"] = st.session_state.get("run_counter", 0) + 1
    return st.session_state["run_counter"]


def run_task(user_input: str, task_hint: str, fields: dict, message: str):
    """Run the LangGraph workflow with a loading spinner. Returns the result or None."""
    with st.spinner(message):
        final_state = run_workflow(
            user_input=user_input,
            task_hint=task_hint,
            email_content=fields,
            graph=get_graph(),
        )
    if final_state.get("error"):
        st.error(f"❌ {final_state['error']}")
        return None
    result = final_state["result"]
    result["run_id"] = next_run_id()
    return result


def bullets(items):
    """Render a list as markdown bullets."""
    for item in items:
        st.markdown(f"- {item}")


def render_draft(result: dict, prefix: str):
    """Show subject and body separately, editable, plus a copy-friendly block."""
    st.success("✅ Email generated! You can edit it below.")
    rid = result["run_id"]
    subject = st.text_input("📌 Subject", value=result["subject"], key=f"{prefix}_subject_{rid}")
    body = st.text_area("📝 Email body", value=result["body"], height=320, key=f"{prefix}_body_{rid}")
    st.markdown("**📋 Copy-friendly version** (use the copy icon at the top-right of the box)")
    st.code(f"Subject: {subject}\n\n{body}", language=None)


def render_summary(result: dict, prefix: str):
    """Show the summary as bullets, with a one-line option."""
    st.success("✅ Summary ready!")
    mode = st.radio(
        "Summary format",
        ["Detailed bullet points", "One-line summary"],
        horizontal=True,
        key=f"{prefix}_mode_{result['run_id']}",
    )
    if mode == "One-line summary":
        st.info(result["one_line_summary"] or "No summary available.")
        copy_text = result["one_line_summary"]
    else:
        st.markdown("#### 🎯 Main purpose")
        st.write(result["purpose"] or "Not clearly stated.")
        st.markdown("#### 🔑 Key points")
        bullets(result["key_points"]) if result["key_points"] else st.write("None found.")
        st.markdown("#### 📅 Important dates & deadlines")
        bullets(result["important_dates"]) if result["important_dates"] else st.write("None found.")
        st.markdown("#### ✅ Required actions")
        bullets(result["action_items"]) if result["action_items"] else st.write("None found.")

        lines = ["Purpose: " + result["purpose"], "", "Key points:"]
        lines += [f"- {i}" for i in result["key_points"]]
        lines += ["", "Important dates:"] + [f"- {i}" for i in result["important_dates"]]
        lines += ["", "Action items:"] + [f"- {i}" for i in result["action_items"]]
        copy_text = "\n".join(lines)

    st.markdown("**📋 Copy-friendly version**")
    st.code(copy_text, language=None)


def render_classification(result: dict):
    """Show category and priority as colored badges."""
    st.success("✅ Email classified!")
    cat_icon, cat_color = CATEGORY_STYLE.get(result["category"], CATEGORY_STYLE["Other"])
    pri_icon, pri_color = PRIORITY_STYLE.get(result["priority"], PRIORITY_STYLE["Medium"])
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Category**")
        st.markdown(
            f'<span class="badge" style="background:{cat_color}">{cat_icon} {result["category"]}</span>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown("**Priority**")
        st.markdown(
            f'<span class="badge" style="background:{pri_color}">{pri_icon} {result["priority"]}</span>',
            unsafe_allow_html=True,
        )
    st.markdown("#### 💡 Why this classification?")
    st.write(result["explanation"] or "No explanation provided.")
    st.code(
        f"Category: {result['category']}\nPriority: {result['priority']}\nReason: {result['explanation']}",
        language=None,
    )


def clear_fields(field_keys, result_key):
    """Callback for the Clear button: empty the inputs and remove the old result."""
    for key in field_keys:
        st.session_state[key] = ""
    st.session_state.pop(result_key, None)


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.title("✉️ Email Assistant")
page = st.sidebar.radio(
    "Navigation",
    ["✍️ Draft Email", "📄 Summarize Email", "🏷️ Classify Email", "🤖 Smart Assistant"],
)
st.sidebar.divider()
key_value = os.getenv("GOOGLE_API_KEY", "").strip()
if key_value and not key_value.startswith("your_"):
    st.sidebar.success("Gemini API key loaded ✔")
else:
    st.sidebar.error("Gemini API key missing. Add GOOGLE_API_KEY to the .env file and restart.")
st.sidebar.caption("Powered by LangGraph + LangChain + Gemini")

# ----------------------------------------------------------------------------
# Title
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>✉️ AI Email Assistant</h1>
      <p>Draft professional emails, summarize long messages and classify your inbox —
         powered by a LangGraph agentic AI workflow and Google Gemini.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Page 1: Draft Email
# ----------------------------------------------------------------------------
if page == "✍️ Draft Email":
    st.subheader("✍️ Draft Email")
    DRAFT_KEYS = ["d_recipient", "d_subject", "d_purpose", "d_details"]

    col1, col2 = st.columns(2)
    with col1:
        email_type = st.selectbox(
            "Email type",
            [
                "Leave request",
                "Internship application",
                "Meeting request",
                "Apology",
                "Follow-up",
                "General / Other",
            ],
        )
    with col2:
        tone = st.selectbox("Tone", ["Professional", "Formal", "Informal"])

    recipient = st.text_input("Recipient (name / designation)", key="d_recipient",
                              placeholder="e.g. Head of Department, Dr. Sharma")
    subject = st.text_input("Subject (optional)", key="d_subject",
                            placeholder="Leave blank and the AI will write one")
    purpose = st.text_area("Purpose / instructions *", key="d_purpose", height=130,
                           placeholder="e.g. Write a leave request email to my HOD for 3 days due to personal reasons.")
    details = st.text_area("Extra details (optional)", key="d_details", height=80,
                           placeholder="e.g. Dates: 12–14 March, I will complete my assignments before leaving")

    b1, b2, _ = st.columns([1, 1, 4])
    generate = b1.button("✨ Generate", type="primary", use_container_width=True)
    b2.button("🗑️ Clear", use_container_width=True, key="d_clear",
              on_click=clear_fields, args=(DRAFT_KEYS, "draft_result"))

    if generate:
        if not purpose.strip():
            st.warning("⚠️ Please describe the purpose of the email first.")
        else:
            fields = {
                "email_type": email_type,
                "tone": tone,
                "recipient": recipient.strip(),
                "subject": subject.strip(),
                "purpose": purpose.strip(),
                "details": details.strip(),
            }
            result = run_task(purpose, "draft", fields, "Writing your email...")
            if result:
                st.session_state["draft_result"] = result
            else:
                st.session_state.pop("draft_result", None)

    if "draft_result" in st.session_state:
        st.divider()
        render_draft(st.session_state["draft_result"], "draft")

# ----------------------------------------------------------------------------
# Page 2: Summarize Email
# ----------------------------------------------------------------------------
elif page == "📄 Summarize Email":
    st.subheader("📄 Summarize Email")
    SUM_KEYS = ["s_text"]

    email_text = st.text_area("Paste the email here *", key="s_text", height=300,
                              placeholder="Paste a long email message...")
    b1, b2, _ = st.columns([1, 1, 4])
    summarize = b1.button("📄 Summarize", type="primary", use_container_width=True)
    b2.button("🗑️ Clear", use_container_width=True, key="s_clear",
              on_click=clear_fields, args=(SUM_KEYS, "summary_result"))

    if summarize:
        if not email_text.strip():
            st.warning("⚠️ Please paste an email to summarize.")
        else:
            result = run_task(email_text, "summarize", {"email_text": email_text.strip()},
                              "Reading and summarizing the email...")
            if result:
                st.session_state["summary_result"] = result
            else:
                st.session_state.pop("summary_result", None)

    if "summary_result" in st.session_state:
        st.divider()
        render_summary(st.session_state["summary_result"], "summary")

# ----------------------------------------------------------------------------
# Page 3: Classify Email
# ----------------------------------------------------------------------------
elif page == "🏷️ Classify Email":
    st.subheader("🏷️ Classify Email")
    CLS_KEYS = ["c_subject", "c_body"]

    c_subject = st.text_input("Email subject", key="c_subject",
                              placeholder="e.g. Internship interview on Friday")
    c_body = st.text_area("Email body *", key="c_body", height=250,
                          placeholder="Paste the email body here...")
    b1, b2, _ = st.columns([1, 1, 4])
    classify = b1.button("🏷️ Classify", type="primary", use_container_width=True)
    b2.button("🗑️ Clear", use_container_width=True, key="c_clear",
              on_click=clear_fields, args=(CLS_KEYS, "classify_result"))

    if classify:
        if not c_body.strip():
            st.warning("⚠️ Please paste the email body to classify.")
        else:
            result = run_task(c_body, "classify",
                              {"subject": c_subject.strip(), "email_body": c_body.strip()},
                              "Analyzing the email...")
            if result:
                st.session_state["classify_result"] = result
            else:
                st.session_state.pop("classify_result", None)

    if "classify_result" in st.session_state:
        st.divider()
        render_classification(st.session_state["classify_result"])

# ----------------------------------------------------------------------------
# Page 4: Smart Assistant (automatic intent detection by the LangGraph agent)
# ----------------------------------------------------------------------------
else:
    st.subheader("🤖 Smart Assistant")
    st.caption("Just type what you want. The agent detects whether to draft, summarize or classify.")
    SMART_KEYS = ["a_text"]

    a_text = st.text_area("Your request *", key="a_text", height=240,
                          placeholder=("Examples:\n"
                                       "• Write an apology email to my professor for missing the lab.\n"
                                       "• Summarize this email: <paste email>\n"
                                       "• Classify this email: <paste email>"))
    b1, b2, _ = st.columns([1, 1, 4])
    go = b1.button("🚀 Run", type="primary", use_container_width=True)
    b2.button("🗑️ Clear", use_container_width=True, key="a_clear",
              on_click=clear_fields, args=(SMART_KEYS, "smart_result"))

    if go:
        if not a_text.strip():
            st.warning("⚠️ Please type a request first.")
        else:
            result = run_task(a_text, "", {}, "Detecting intent and working on it...")
            if result:
                st.session_state["smart_result"] = result
            else:
                st.session_state.pop("smart_result", None)

    if "smart_result" in st.session_state:
        res = st.session_state["smart_result"]
        st.divider()
        st.info(f"🧭 Detected intent: **{res['intent']}**")
        if res["intent"] == "draft":
            render_draft(res, "smart")
        elif res["intent"] == "summarize":
            render_summary(res, "smart")
        else:
            render_classification(res)
