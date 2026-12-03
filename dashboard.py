import streamlit as st, requests, pandas as pd
import re, json, os

st.set_page_config(page_title="Qaasid", layout="wide")
st.title("Qaasid")
st.caption("Emotion-Aware Customer Intelligence for Roman Urdu D2C reviews")

API = os.getenv("QAASID_API")   # set ho to API use hogi, warna model seedha load hoga
if not API:
    from qaasid_core import analyze

def predict(text):
    if API:
        r = requests.post(API, json={"text": str(text)}, timeout=30)
        r.raise_for_status()
        return r.json()
    return analyze(text)

tab1, tab2, tab3 = st.tabs(["Single review", "Batch analysis (CSV)", "Chat import (WhatsApp / Instagram)"])

# ---------- Tab 1 ----------
with tab1:
    text = st.text_area("Roman Urdu review likho", "Product toota hua aya, refund chahiye abhi", height=120)
    if st.button("Analyze", type="primary") and text.strip():
        try:
            r = predict(text)
            c1, c2, c3 = st.columns(3)
            c1.metric("Emotion", r["emotion"])
            c2.metric("Urgency score", r["urgency_score"])
            c3.metric("Priority", r["priority"])
            if r["priority"] == "HIGH":
                st.error("HIGH priority: seller ko aaj action lena chahiye.")
            elif r["priority"] == "MEDIUM":
                st.warning("MEDIUM priority")
            else:
                st.success("LOW priority")
            st.bar_chart(pd.Series(r["probs"]))
        except Exception as e:
            st.error(f"API se connect nahi hua. uvicorn chal raha hai? ({e})")

# ---------- Tab 2 ----------
with tab2:
    st.write("CSV upload karo jisme `text` naam ka column ho (max 300 rows demo ke liye).")
    f = st.file_uploader("Reviews CSV", type=["csv"])
    if f is not None:
        df = pd.read_csv(f, encoding="utf-8-sig")
        if "text" not in df.columns:
            st.error("CSV mein `text` column hona zaroori hai.")
        else:
            df = df.head(300).copy()
            if st.button("Run batch analysis"):
                rows, prog = [], st.progress(0)
                for i, t in enumerate(df["text"]):
                    try:
                        r = predict(t)
                        rows.append({"text": t, "emotion": r["emotion"],
                                     "urgency_score": r["urgency_score"], "priority": r["priority"]})
                    except Exception as e:
                        st.error(f"API error: {e}"); break
                    prog.progress((i+1)/len(df))
                if rows:
                    out = pd.DataFrame(rows).sort_values("urgency_score", ascending=False)
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Reviews", len(out))
                    k2.metric("HIGH priority", int((out.priority=="HIGH").sum()))
                    k3.metric("Avg urgency", round(out.urgency_score.mean(), 1))
                    k4.metric("Top emotion", out.emotion.mode()[0])

                    st.subheader("Emotion distribution")
                    st.bar_chart(out.emotion.value_counts())

                    st.subheader("Priority alerts (sab se urgent upar)")
                    st.dataframe(out, use_container_width=True, height=400)

                    st.download_button("Download results CSV",
                        out.to_csv(index=False).encode("utf-8-sig"), "results.csv", "text/csv")
                    # ---------- Tab 3 ----------
WA = re.compile(r"^\[?(\d{1,4}[/.]\d{1,2}[/.]\d{1,4}),?\s+(\d{1,2}:\d{2}(?::\d{2})?\s?(?:[APap][Mm])?)\]?\s*-?\s*([^:]+?):\s(.*)$")

def parse_whatsapp(raw):
    msgs = []
    for line in raw.splitlines():
        line = line.replace("\u200e", "").replace("\u202f", " ").strip()
        m = WA.match(line)
        if m:
            msgs.append({"date": m[1], "sender": m[3].strip(), "text": m[4]})
        elif msgs and line:
            msgs[-1]["text"] += " " + line
    return msgs

def fix_ig(s):
    try: return s.encode("latin-1").decode("utf-8")
    except Exception: return s

def parse_instagram(raw):
    data = json.loads(raw)
    return [{"date": m.get("timestamp_ms", ""), "sender": fix_ig(m.get("sender_name", "")),
             "text": fix_ig(m["content"])} for m in data.get("messages", []) if m.get("content")]

with tab3:
    st.write("WhatsApp chat export (.txt) ya Instagram `messages_1.json` upload karo.")
    f3 = st.file_uploader("Chat file", type=["txt", "json"], key="chat")
    if f3 is not None:
        raw = f3.read().decode("utf-8", errors="ignore")
        try:
            msgs = parse_instagram(raw) if f3.name.endswith(".json") else parse_whatsapp(raw)
        except Exception as e:
            msgs = []; st.error(f"File parse nahi hui: {e}")
        if not msgs:
            st.warning("Koi message nahi mila. Export format check karo.")
        else:
            cdf = pd.DataFrame(msgs)
            senders = sorted(cdf["sender"].unique())
            seller = st.multiselect("Seller / apna account (inhein exclude karna hai)", senders)
            cust = cdf[~cdf["sender"].isin(seller)]
            cust = cust[cust["text"].str.split().str.len() >= 3].head(300)
            st.caption(f"{len(cdf)} messages mile, {len(cust)} customer messages analyze honge.")
            if st.button("Analyze chat") and len(cust):
                rows, prog = [], st.progress(0)
                for i, (_, r_) in enumerate(cust.iterrows()):
                    try:
                        r = predict(r_["text"])
                        rows.append({"customer": r_["sender"], "message": r_["text"],
                                     "emotion": r["emotion"], "urgency_score": r["urgency_score"],
                                     "priority": r["priority"]})
                    except Exception as e:
                        st.error(f"API error: {e}"); break
                    prog.progress((i + 1) / len(cust))
                if rows:
                    out = pd.DataFrame(rows).sort_values("urgency_score", ascending=False)
                    a, b = st.columns(2)
                    a.metric("HIGH priority messages", int((out.priority == "HIGH").sum()))
                    b.metric("Customers", out.customer.nunique())
                    st.dataframe(out, use_container_width=True, height=400)
                    st.download_button("Download CSV", out.to_csv(index=False).encode("utf-8-sig"), "chat_results.csv", "text/csv")