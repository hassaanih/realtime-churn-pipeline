from kafka import KafkaProducer
import json
import time
import random
from datetime import datetime

producer = KafkaProducer(
    bootstrap_servers="kafka:9092",
    value_serializer=lambda v: json.dumps(v).encode("utf-8")
)

TOPIC = "customer_events"

print("🚀 Kafka producer started...")

while True:
    event = {
        "customer_id": f"C{random.randint(1000,9999)}",
        "event_time": datetime.utcnow().isoformat(),
        "monthly_charges": round(random.uniform(20, 120), 2),
        "tenure_months": random.randint(1, 60),
        "contract_type": random.choice(["month-to-month", "one-year", "two-year"]),
        "support_calls_last_30d": random.randint(0, 5),
        "internet_service": random.choice(["dsl", "fiber", "none"]),
        "churned": random.choice([0, 1])  # label (used for training only)
    }

    producer.send(TOPIC, event)
    print("Sent:", event)

    time.sleep(1)
