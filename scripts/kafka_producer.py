from kafka import KafkaProducer
import json
import time
import random

# Kafka configuration
producer = KafkaProducer(
    bootstrap_servers='localhost:9092',
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

topic_name = "customer-events"

# Simulated customer event generator
def generate_event():
    return {
        "customer_id": f"C{random.randint(1000, 9999)}",
        "tenure": random.randint(1, 36),
        "monthly_charges": round(random.uniform(30, 120), 2),
        "total_charges": round(random.uniform(100, 5000), 2)
    }

# Produce streaming events
try:
    while True:
        event = generate_event()
        producer.send(
            topic_name,
            key=event["customer_id"].encode("utf-8"),
            value=event
        )
        print("Sent:", event)
        time.sleep(2)  # simulate real-time events
except KeyboardInterrupt:
    print("Stopping producer...")
finally:
    producer.flush()
    producer.close()
