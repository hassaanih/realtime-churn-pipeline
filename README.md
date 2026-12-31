# Real-time customer churn prediction with Kafka and Spark

A streaming pipeline that scores customers for churn risk as events arrive. A producer
sends customer events to **Kafka**, **Spark Structured Streaming** scores each one with
a **Spark MLlib** model, and a **Streamlit** dashboard shows the results live. Everything
runs locally with Docker. All data is synthetic.

![Live churn dashboard](docs/screenshots/dashboard-demo.gif)

## Results

The model is trained on 20,000 synthetic customers and tested on 20% it never saw:

| Metric | Result | For comparison |
|---|---|---|
| AUC | **0.82** | 0.50 is a coin flip; 0.82 is the best possible on this data |
| Accuracy | **76%** | 66% by always guessing "stays" |
| F1 | 0.76 | |

The "best possible" figure exists because the labels are random draws from a known
churn probability, so no model can beat the true probability. The trained model reaches
it, which shows that the pipeline learns the real signal and does not just memorise.

## Architecture

```mermaid
flowchart LR
    P["Producer<br/>synthetic customer events"] -->|JSON, 1/sec| K[("Kafka<br/>topic: customer_events")]
    K --> S["Spark Structured Streaming<br/>parse + score with MLlib model"]
    M[("Saved model<br/>churn_model")] --> S
    S -->|Parquet, every 10 s| O[("output/predictions")]
    S -->|per-minute churn metrics| C["Console"]
    O --> D["Streamlit dashboard<br/>live charts"]
    T["train_model.py<br/>train / test split + evaluation"] --> M
    T --> J[("output/model_metrics.json")]
    J --> D
```

| Part | File | What it does |
|---|---|---|
| Data generator | `common/churn_data.py` | Creates customers whose churn depends on their features. Used by training and by the producer, so both see the same kind of data. |
| Producer | `producer/producer.py` | Sends one customer event per second to Kafka. It sends features only, never the label. |
| Training | `spark_app/train_model.py` | Builds the model, evaluates it on held-out data and saves it. |
| Model pipeline | `spark_app/pipeline.py` | Indexing, one-hot encoding, scaling and logistic regression. |
| Streaming job | `spark_app/churn_stream.py` | Reads Kafka, scores events, writes Parquet and per-minute metrics. |
| Dashboard | `dashboard/app.py` | Reads the Parquet output and refreshes every 5 seconds. |

## Run it

You need Docker Desktop and Python 3.10 or newer.

```bash
# 1. Start Kafka, Zookeeper, Spark and the producer
docker compose up -d --build

# 2. Train the model (prints AUC and accuracy)
docker exec -it spark /opt/spark/bin/spark-submit /opt/spark_app/train_model.py

# 3. Start scoring the live stream (keep this window open; the first run downloads the Kafka connector)
docker exec -it spark /opt/spark/bin/spark-submit \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 \
  /opt/spark_app/churn_stream.py
```

In a new terminal, start the dashboard on your computer:

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run dashboard/app.py
```

Watch events being sent with `docker logs -f producer`. Stop everything with
`docker compose down`. On Windows `cmd`, replace the trailing `\` with `^`.

## Tests

```bash
pip install -r requirements-dev.txt     # also needs Java 17 or 21
python -m pytest tests
```

The tests check the data generator and run training and scoring on a local Spark
session. That includes parsing Kafka-style JSON messages and checking that a risky
customer scores much higher than a safe one.

## Design decisions

- **Churn depends on the features.** Customers on month-to-month contracts, with short
  tenure and many support calls, churn more. A model needs a signal to learn, and a
  known signal lets the results be checked against the best possible score.
- **Train/test split.** The 20% test set is never used for training, so the reported
  numbers describe unseen customers.
- **One-hot encoding.** Contract type and internet service are categories. Encoding
  them as 0, 1 and 2 would imply an order that does not exist.
- **No label in the stream.** Real systems only learn who churned later, so the producer
  does not send it and the model must predict from features.
- **Shared generator.** Training and the producer use the same module, so the model
  scores the same kind of data it was trained on.
- **Parquet output.** Scored events are stored in a columnar format, so the dashboard
  and any other tool can read them without touching Spark.

## Limitations

- The data is synthetic, so the results show that the pipeline works, not how it would
  do on real customers.
- One Kafka broker and one Spark node: fine for a demo, not built for scale.
- The model is trained once. It is not retrained automatically or checked for drift.
- Scoring has no authentication or encryption on Kafka.

## Ideas for next steps

- Train on a public dataset such as the Telco Customer Churn data and compare models.
- Replay true outcomes later and track live accuracy to detect drift.
- Add a model registry and scheduled retraining.
