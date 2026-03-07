"""Quick script to send events to Kafka in waves for Spark to consume."""
import time
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.evidence_streaming import run_producer_benchmark

print("Sending 300 events in 3 waves...")
for wave in range(3):
    print(f"\n  Wave {wave+1}: sending 100 events...")
    result = run_producer_benchmark("localhost:9092", "video.violations", 100)
    delivered = result["num_delivered"]
    print(f"  Delivered: {delivered}")
    time.sleep(8)
print("\nDone sending all events!")
