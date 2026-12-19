"""Load test for the bonus part.  Run against YOUR OWN deployment only.

    locust -f backend/loadtest/locustfile.py --host https://<your-api-url>
    # headless run, 5 minutes, CSV evidence written to backend/loadtest/results_*.csv:
    locust -f backend/loadtest/locustfile.py --host https://<your-api-url> --headless \
        -u 200 -r 5 -t 5m --csv backend/loadtest/results

Every request gets a unique suffix so the response cache is bypassed and the model is really
exercised. Set CACHED=1 to measure the cached path instead.
"""
import os
import random
import uuid

from locust import HttpUser, between, task

PARAS = [
    "The city council voted on a new housing proposal that supporters say will lower rents.",
    "Opponents argued the change would strip residents of a voice in local decisions.",
    "A poll found that most voters support building more homes near transit.",
    "The state agency must confirm the plan complies with the law before a final vote.",
    "Developers said permitting delays have pushed construction costs higher.",
    "Police arrested two people after the protest outside the courthouse.",
]
CACHED = os.environ.get("CACHED") == "1"


class Reader(HttpUser):
    wait_time = between(1, 3)

    @task(10)
    def analyze(self):
        paras = random.sample(PARAS, k=random.randint(3, 5))
        if not CACHED:
            paras[-1] += f" ref {uuid.uuid4().hex[:8]}"
        self.client.post("/api/analyze", json={"title": "Test", "text": "\n\n".join(paras)}, name="/api/analyze")

    @task(1)
    def health(self):
        self.client.get("/api/health", name="/api/health")
