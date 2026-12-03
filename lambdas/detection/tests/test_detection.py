"""Run from the repository root:
python -m pip install -r lambdas/detection/requirements.txt pytest
python -m pytest lambdas/detection/tests -q
"""
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock

import boto3
import pytest


@pytest.fixture
def detection(monkeypatch):
    # The module creates DynamoDB table handles on import. Replace the
    # resource factory first so tests cannot contact AWS.
    monkeypatch.setattr(boto3, "resource", Mock())
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    path = Path(__file__).resolve().parents[1] / "handler.py"
    spec = importlib.util.spec_from_file_location("detection_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.events_table = Mock()
    module.alerts_table = Mock()
    return module


def test_query_reads_all_pages(detection):
    first = {"event_id": "first"}
    second = {"event_id": "second"}
    key = {"service": "login-service", "timestamp": "2026-05-02T00:00:00Z"}
    next_key = {"service": "login-service", "timestamp": "2026-05-02T00:00:01Z"}
    detection.events_table.query.side_effect = [
        {"Items": [first], "LastEvaluatedKey": key},
        {"Items": [], "LastEvaluatedKey": next_key},
        {"Items": [second]},
    ]

    assert detection.query_recent_events("login-service", 5) == [first, second]
    calls = detection.events_table.query.call_args_list
    assert "ExclusiveStartKey" not in calls[0].kwargs
    assert calls[1].kwargs["ExclusiveStartKey"] == key
    assert calls[2].kwargs["ExclusiveStartKey"] == next_key
    assert all(
        call.kwargs["KeyConditionExpression"] == calls[0].kwargs["KeyConditionExpression"]
        for call in calls
    )


def test_duplicate_found_on_later_page(detection):
    key = {"alert_id": "previous"}
    detection.alerts_table.scan.side_effect = [
        {"Items": [], "LastEvaluatedKey": key},
        {"Items": [{
            "service": "login-service",
            "anomaly_type": "failed_login_burst",
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }], "LastEvaluatedKey": {"alert_id": "match"}},
    ]

    assert detection.recent_duplicate_exists("login-service", "failed_login_burst")
    assert detection.alerts_table.scan.call_count == 2
    assert detection.alerts_table.scan.call_args.kwargs["ExclusiveStartKey"] == key


def test_duplicate_ignores_expired_and_unrelated_alerts(detection):
    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    detection.alerts_table.scan.return_value = {"Items": [
        {"service": "login-service", "anomaly_type": "failed_login_burst",
         "timestamp": "2000-01-01T00:00:00Z"},
        {"service": "checkout-service", "anomaly_type": "failed_login_burst",
         "timestamp": now},
        {"service": "login-service", "anomaly_type": "api_error_spike",
         "timestamp": now},
    ]}
    assert not detection.recent_duplicate_exists("login-service", "failed_login_burst")


@pytest.mark.parametrize("payload", [
    "null",
    "[]",
    "not JSON",
    '{"explanation": null, "recommended_actions": ["Review logs"]}',
    '{"explanation": "   ", "recommended_actions": ["Review logs"]}',
    '{"explanation": "Spike", "recommended_actions": "Review logs"}',
    '{"explanation": "Spike", "recommended_actions": []}',
    '{"explanation": "Spike", "recommended_actions": [null]}',
    '{"explanation": "Spike"}',
])
def test_invalid_ai_response_preserves_fallback(detection, monkeypatch, payload):
    monkeypatch.setenv("GEMINI_API_KEY", "test-only")
    client = Mock()
    client.models.generate_content.return_value.text = payload
    monkeypatch.setattr(detection.genai, "Client", Mock(return_value=client))
    alert = {"explanation": "Fallback", "recommended_actions": ["Check logs"]}
    assert detection.generate_ai_explanation(alert) == alert


def test_valid_ai_response_is_used(detection, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-only")
    client = Mock()
    enriched = {"explanation": "Error spike", "recommended_actions": ["Review logs"]}
    client.models.generate_content.return_value.text = json.dumps(enriched)
    monkeypatch.setattr(detection.genai, "Client", Mock(return_value=client))
    alert = {"explanation": "Fallback", "recommended_actions": ["Check logs"]}
    assert detection.generate_ai_explanation(alert) == enriched


def test_missing_api_key_does_not_call_model(detection, monkeypatch):
    factory = Mock()
    monkeypatch.setattr(detection.genai, "Client", factory)
    alert = {"explanation": "Fallback", "recommended_actions": ["Check logs"]}
    assert detection.generate_ai_explanation(alert) == alert
    factory.assert_not_called()


@pytest.mark.parametrize("event_type,service,threshold,anomaly_type", [
    ("failed_login", "login-service", 10, "failed_login_burst"),
    ("api_error", "api-gateway", 10, "api_error_spike"),
    ("payment_failed", "payment-service", 5, "payment_failure_burst"),
])
def test_detection_threshold(detection, event_type, service, threshold, anomaly_type):
    events = [
        {"event_type": event_type, "service": service, "ip_address": "192.0.2.10"}
        for _ in range(threshold)
    ]
    assert detection.detect_anomalies(events[:-1]) == []
    alerts = detection.detect_anomalies(events)
    assert len(alerts) == 1
    assert alerts[0]["anomaly_type"] == anomaly_type
    assert alerts[0]["severity"] == "warning"
