"""Send synthetic customer events to the Kafka topic `customer_events`.

Events carry features only. The churn label is deliberately not sent: in real life
you only learn who churned later, and the model must predict it from the features.

Environment variables:
  KAFKA_BOOTSTRAP   Kafka address (default kafka:9092)
  EVENTS_PER_SEC    send rate (default 1)
"""

import json
import os
import random
import time
import uuid
from datetime import datetime, timezone

from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable

from churn_data import random_customer

BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092")
TOPIC = "customer_events"
RATE = float(os.environ.get("EVENTS_PER_SEC", "1"))


def connect(retries: int = 30) -> KafkaProducer:
    """Kafka takes a few seconds to start, so keep trying instead of crashing."""
    for attempt in range(1, retries + 1):
        try:
            return KafkaProducer(
                bootstrap_servers=BOOTSTRAP,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            )
        except NoBrokersAvailable:
            print(f"Kafka not ready at {BOOTSTRAP} (attempt {attempt}/{retries}), retrying...")
            time.sleep(2)
    raise SystemExit(f"Could not reach Kafka at {BOOTSTRAP}")


def main() -> None:
    producer = connect()
    rng = random.Random()
    print(f"Producer started: {RATE} events/s to topic '{TOPIC}'")
    while True:
        event = random_customer(rng)
        event["customer_id"] = "C" + uuid.uuid4().hex[:8]
        event["event_time"] = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
        producer.send(TOPIC, event)
        print("Sent:", event, flush=True)
        time.sleep(1.0 / RATE)


if __name__ == "__main__":
    main()
