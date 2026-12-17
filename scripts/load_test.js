import http from "k6/http";
import { check, sleep } from "k6";
import { Rate, Trend } from "k6/metrics";

const BASE_URL = __ENV.DOCUMIND_API_URL || "http://127.0.0.1:8000";
const SAMPLE_PATH = __ENV.SAMPLE_IMAGE || "../tests/data/british_cheque.png";
const SAMPLE_BYTES = open(SAMPLE_PATH, "b");

const extractLatencyMs = new Trend("documind_extract_duration_ms", true);
const errorRate = new Rate("documind_errors");

export const options = {
  stages: [
    { duration: "10s", target: 2 },
    { duration: "30s", target: 5 },
    { duration: "10s", target: 0 },
  ],
  thresholds: {
    http_req_failed: ["rate<0.01"],
    checks: ["rate>0.99"],
    documind_errors: ["rate<0.01"],
    "http_req_duration{endpoint:health}": ["p(95)<200"],
    "http_req_duration{endpoint:extract}": ["p(95)<8000"],
    "http_req_duration{endpoint:extract_batch}": ["p(95)<15000"],
  },
};

export default function () {
  const healthRes = http.get(`${BASE_URL}/health`, {
    tags: { endpoint: "health" },
  });
  const healthOk = check(healthRes, {
    "health status is 200": (r) => r.status === 200,
    "health reports ok": (r) => r.json("status") === "ok",
    "health reports model_present": (r) => r.json("model_present") === true,
  });
  errorRate.add(!healthOk);

  const extractPayload = {
    file: http.file(SAMPLE_BYTES, "sample.png", "image/png"),
  };
  const extractRes = http.post(`${BASE_URL}/extract?format=json&doc_type=auto`, extractPayload, {
    tags: { endpoint: "extract" },
  });
  extractLatencyMs.add(extractRes.timings.duration);

  const extractOk = check(extractRes, {
    "extract status is 200": (r) => r.status === 200,
    "extract returns doc_type": (r) => Boolean(r.json("doc_type")),
    "extract returns fields array": (r) => Array.isArray(r.json("fields")),
  });
  errorRate.add(!extractOk);

  if (__ITER % 5 === 0) {
    const batchPayload = {
      files: http.file(SAMPLE_BYTES, "batch_1.png", "image/png"),
    };
    const batchRes = http.post(`${BASE_URL}/extract/batch?format=json`, batchPayload, {
      tags: { endpoint: "extract_batch" },
    });
    const batchOk = check(batchRes, {
      "batch status is 200": (r) => r.status === 200,
      "batch returns results": (r) => Array.isArray(r.json("results")),
    });
    errorRate.add(!batchOk);
  }

  sleep(1);
}
