"""Live dashboard for the churn pipeline.

Run on your computer (not in Docker) while the stream is running:
  streamlit run dashboard/app.py

It reads the Parquet files that churn_stream.py writes to ./output/predictions and
refreshes every few seconds.
"""

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", Path(__file__).resolve().parent.parent / "output"))
HIGH_RISK = 0.5

st.set_page_config(page_title="Churn pipeline", layout="wide")
st.title("Live customer churn scoring")
st.caption("Kafka events scored by a Spark MLlib model. Reads the Parquet output of the streaming job.")


def load_predictions() -> pd.DataFrame:
    folder = OUTPUT_DIR / "predictions"
    frames = []
    for f in sorted(folder.glob("*.parquet")):
        try:
            frames.append(pd.read_parquet(f))
        except Exception:  # a file still being written: pick it up on the next refresh
            continue
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values("event_time")


def model_card():
    path = OUTPUT_DIR / "model_metrics.json"
    if not path.exists():
        st.info("Run train_model.py to see the model's test results here.")
        return
    m = json.loads(path.read_text())
    st.subheader("Model quality (on held-out test data)")
    a, b, c, d = st.columns(4)
    a.metric("AUC", m["auc"], help=f"1.0 is perfect, 0.5 is a coin flip. Best possible on this data: {m['oracle_auc']}")
    b.metric("Accuracy", f"{m['accuracy']:.1%}", help=f"Always guessing 'stays' scores {m['baseline_majority_accuracy']:.1%}")
    c.metric("F1", m["f1"])
    d.metric("Test customers", f"{m['test_rows']:,}")


@st.fragment(run_every=5)
def live():
    df = load_predictions()
    if df.empty:
        st.warning("No scored events yet. Start the producer and the streaming job.")
        return

    latest = df.tail(1000)  # keep the page fast on long runs
    a, b, c, d = st.columns(4)
    a.metric("Customers scored", f"{len(df):,}")
    b.metric("Average churn risk", f"{df['churn_probability'].mean():.1%}")
    c.metric("High risk (> 50%)", f"{(df['churn_probability'] > HIGH_RISK).mean():.1%}")
    d.metric("Last event", df["event_time"].max().strftime("%H:%M:%S"))

    left, right = st.columns(2)
    with left:
        st.subheader("Average churn risk over time")
        over_time = df.set_index("event_time")["churn_probability"].resample("10s").mean().dropna()
        st.line_chart(over_time)
    with right:
        st.subheader("Churn risk by contract type")
        st.bar_chart(df.groupby("contract_type")["churn_probability"].mean())

    st.subheader("Highest-risk customers in the latest events")
    top = latest.sort_values("churn_probability", ascending=False).head(10)
    st.dataframe(
        top[["customer_id", "churn_probability", "contract_type", "tenure_months",
             "support_calls_last_30d", "internet_service", "monthly_charges"]]
        .style.format({"churn_probability": "{:.1%}", "monthly_charges": "{:.2f}"}),
        hide_index=True,
    )


model_card()
st.divider()
live()
