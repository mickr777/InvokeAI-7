"""A cached JWT must not authorize native worker operations after auth changes."""

import io
import json
import urllib.error

import pytest
from PIL import Image

from invokeai.app.invocations.remote_worker import credential_vault
from invokeai.app.invocations.remote_worker.errors import RemoteWorkerAuthenticationError
from invokeai.app.invocations.remote_worker.remote_client import (
    RemoteConfig,
    RemoteEnqueueUncertainError,
    RemoteInvokeClient,
    RemoteInvokeError,
)


@pytest.fixture
def worker(monkeypatch):
    """Native endpoints deliberately accept requests when authentication is off."""
    client = RemoteInvokeClient(RemoteConfig(base_url="https://worker", user_id="alice"))
    state = {
        "status": b'{"multiuser_enabled": true, "setup_required": false}',
        "calls": [],
        "credentials": True,
        "login_count": 0,
        "reject_once": False,
        "lose_enqueue": False,
        "enqueue_count": 0,
    }

    def credentials(owner, url):
        assert (owner, url) == ("alice", "https://worker")
        if state["credentials"]:
            return {"email": "alice@example.test", "password": "test-password"}
        return None

    def request(method, path, **kwargs):
        state["calls"].append((method, path))
        if path == "/api/v1/auth/status":
            assert kwargs["include_auth"] is False
            if isinstance(state["status"], Exception):
                raise state["status"]
            return state["status"]
        if path == "/api/v1/auth/login":
            state["login_count"] += 1
            assert kwargs["include_auth"] is False
            assert json.loads(kwargs["body"])["email"] == "alice@example.test"
            return json.dumps({"token": f"token-{state['login_count']}"}).encode()
        assert kwargs["include_auth"] is True
        if state["reject_once"]:
            state["reject_once"] = False
            if state.get("disable_on_401"):
                state["status"] = b'{"multiuser_enabled": false, "setup_required": false}'
            raise urllib.error.HTTPError(path, 401, "Unauthorized", {}, io.BytesIO(b"Unauthorized"))
        if path == "/api/v2/models/":
            return b'{"models": []}'
        if path.endswith("/current"):
            return b"null"
        if path.endswith("/previews"):
            return b'[{"item_id": 7, "percentage": 0.5}]'
        if state.get("fail_native_once") is not None:
            raise state.pop("fail_native_once")
        if path.endswith("/enqueue_batch"):
            state["enqueue_count"] += 1
            if state["lose_enqueue"] and state["enqueue_count"] == 1:
                state["status"] = state["lost_enqueue_status"]
                raise RemoteInvokeError("Response lost after possible admission") from TimeoutError()
            return b'{"requested": 1, "enqueued": 1, "item_ids": [7]}'
        if "/enqueue_batch/receipt?" in path:
            # The system account has no receipt for Alice's accepted job.
            raise urllib.error.HTTPError(
                path, 404, "Not Found", {}, io.BytesIO(b'{"detail": "Enqueue receipt not found"}')
            )
        if path.startswith("/api/v1/images/upload?"):
            return b'{"image_name": "input.png"}'
        if path.startswith("/api/v1/videos/upload?"):
            return b'{"video_name": "input.mp4"}'
        if path.endswith("/full"):
            if kwargs.get("response_path") is not None:
                kwargs["response_path"].write_bytes(b"video")
                return b""
            output = io.BytesIO()
            Image.new("RGB", (1, 1)).save(output, format="PNG")
            return output.getvalue()
        if path.endswith("/acknowledge"):
            return b""
        if path.endswith("/cancel"):
            return b'{"item_id": 7, "status": "canceled"}'
        if method == "DELETE":
            return b"{}"
        if path.startswith(("/api/v1/images/i/", "/api/v1/videos/i/")):
            return b"{}"
        if path.endswith("/i/7"):
            return json.dumps(
                {"item_id": 7, "queue_id": "default", "status": state.get("item_status", "completed")}
            ).encode()
        pytest.fail(f"Unexpected request: {method} {path}")

    monkeypatch.setattr(credential_vault, "get_saved_credentials", credentials)
    monkeypatch.setattr(client, "_request_raw", request)
    assert client.get_current_item() is None
    assert state["login_count"] == 1
    return client, state


def _native_calls(state, since):
    return [call for call in state["calls"][since:] if not call[1].startswith("/api/v1/auth/")]


@pytest.mark.parametrize(
    "operation",
    [
        "image_upload",
        "video_upload",
        "enqueue",
        "acknowledge",
        "cancel",
        "delete_queue",
        "image_metadata",
        "video_metadata",
        "image_download",
        "video_download",
        "delete_image",
        "delete_video",
    ],
)
def test_disabled_worker_rejects_sensitive_operation_after_login(worker, tmp_path, operation):
    client, state = worker
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")
    destination = tmp_path / "download.mp4"
    operations = {
        "image_upload": lambda: client.upload_input_image(Image.new("RGB", (1, 1))),
        "video_upload": lambda: client.upload_input_video(source),
        "enqueue": lambda: client.enqueue_graph({"nodes": {}, "edges": []}),
        "acknowledge": lambda: client.acknowledge_enqueue("dispatch-key"),
        "cancel": lambda: client.cancel_queue_item(7),
        "delete_queue": lambda: client.delete_queue_item(7),
        "image_metadata": lambda: client.get_image_metadata("result.png"),
        "video_metadata": lambda: client.get_video_metadata("result.mp4"),
        "image_download": lambda: client.download_image("result.png"),
        "video_download": lambda: client.download_video("result.mp4", destination),
        "delete_image": lambda: client.delete_image("result.png"),
        "delete_video": lambda: client.delete_video("result.mp4"),
    }
    # Simulate a restart in single-user mode between authenticated operations.
    state["status"] = b'{"multiuser_enabled": false, "setup_required": false}'
    since = len(state["calls"])
    with pytest.raises(RemoteWorkerAuthenticationError):
        operations[operation]()
    assert not _native_calls(state, since)
    assert state["login_count"] == 1
    assert not destination.exists()


def test_disabled_after_model_preparation_blocks_input_upload(worker):
    client, state = worker
    assert client.list_models() == []
    state["status"] = b'{"multiuser_enabled": false, "setup_required": false}'
    since = len(state["calls"])
    with pytest.raises(RemoteWorkerAuthenticationError):
        client.upload_input_image(Image.new("RGB", (1, 1)))
    assert not _native_calls(state, since)


def test_disabled_between_image_and_video_uploads(worker, tmp_path):
    client, state = worker
    assert client.upload_input_image(Image.new("RGB", (1, 1))) == "input.png"
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")
    state["status"] = b'{"multiuser_enabled": false, "setup_required": false}'
    since = len(state["calls"])
    with pytest.raises(RemoteWorkerAuthenticationError):
        client.upload_input_video(source)
    assert not _native_calls(state, since)


@pytest.mark.parametrize(
    "status",
    [
        b'{"multiuser_enabled": false, "setup_required": false}',
        b'{"multiuser_enabled": true, "setup_required": true}',
        b"invalid JSON",
        RemoteInvokeError("Worker status unavailable"),
    ],
)
def test_authentication_loss_during_receipt_recovery_prevents_replay(worker, status):
    client, state = worker
    state["lose_enqueue"] = True
    state["lost_enqueue_status"] = status
    since = len(state["calls"])
    with pytest.raises(RemoteEnqueueUncertainError):
        client.enqueue_graph({"nodes": {}, "edges": []}, idempotency_key="dispatch-key")
    assert state["enqueue_count"] == 1
    assert _native_calls(state, since) == [("POST", "/api/v1/queue/default/enqueue_batch")]
    assert state["login_count"] == 1


def test_401_followed_by_disabled_authentication_never_resends_password(worker):
    client, state = worker
    state["reject_once"] = True
    state["disable_on_401"] = True
    since = len(state["calls"])
    with pytest.raises(RemoteWorkerAuthenticationError):
        client.cancel_queue_item(7)
    assert state["login_count"] == 1
    assert _native_calls(state, since) == [("PUT", "/api/v1/queue/default/i/7/cancel")]


@pytest.mark.parametrize(
    "status",
    [
        b'{"multiuser_enabled": true, "setup_required": true}',
        b'{"multiuser_enabled": "true", "setup_required": false}',
        b"invalid JSON",
        RemoteInvokeError("Worker status unavailable"),
    ],
)
def test_invalid_cached_worker_status_blocks_new_enqueue(worker, status):
    client, state = worker
    state["status"] = status
    since = len(state["calls"])
    with pytest.raises(RemoteInvokeError) as error:
        client.enqueue_graph({"nodes": {}, "edges": []})
    assert not isinstance(error.value, RemoteEnqueueUncertainError)
    assert not _native_calls(state, since)
    assert state["login_count"] == 1


def test_authenticated_restart_still_allows_token_renewal(worker):
    client, state = worker
    state["reject_once"] = True
    assert client.cancel_queue_item(7)["status"] == "canceled"
    assert state["login_count"] == 2


def test_valid_token_cancel_after_credentials_removed(worker):
    client, state = worker
    state["credentials"] = False
    assert client.cancel_queue_item(7)["status"] == "canceled"
    assert state["login_count"] == 1


def test_monitoring_rechecks_mode_with_bounded_request_budget(worker, monkeypatch):
    from types import SimpleNamespace

    from invokeai.app.invocations.remote_worker import remote_client

    client, state = worker
    state["item_status"] = "in_progress"
    start = client._auth_checked_at
    assert start is not None
    clock = [start]
    monkeypatch.setattr(remote_client, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    since = len(state["calls"])

    for step in range(40):
        clock[0] = start + step * 0.25
        assert client.get_item(7, monitoring=True)["status"] == "in_progress"
        assert client.get_progress_preview(7)["percentage"] == 0.5

    # 80 native reads in ten seconds; only one additional status request.
    assert len(_native_calls(state, since)) == 80
    assert state["calls"][since:].count(("GET", "/api/v1/auth/status")) == 1
    assert state["login_count"] == 1

    state["status"] = b'{"multiuser_enabled": false, "setup_required": false}'
    clock[0] = start + 10.0
    since = len(state["calls"])
    with pytest.raises(RemoteWorkerAuthenticationError):
        client.get_item(7, monitoring=True)
    with pytest.raises(RemoteWorkerAuthenticationError):
        client.get_progress_preview(7)
    assert not _native_calls(state, since)


def test_terminal_monitoring_result_requires_fresh_authentication(worker, monkeypatch):
    from types import SimpleNamespace

    from invokeai.app.invocations.remote_worker import remote_client

    client, state = worker
    start = client._auth_checked_at
    monkeypatch.setattr(remote_client, "time", SimpleNamespace(monotonic=lambda: start))
    state["status"] = b'{"multiuser_enabled": false, "setup_required": false}'
    since = len(state["calls"])
    with pytest.raises(RemoteWorkerAuthenticationError):
        client.get_item(7, monitoring=True)
    assert state["calls"][since:] == [
        ("GET", "/api/v1/queue/default/i/7"),
        ("GET", "/api/v1/auth/status"),
    ]


def test_transport_failure_invalidates_recent_monitoring_authentication(worker, monkeypatch):
    from types import SimpleNamespace

    from invokeai.app.invocations.remote_worker import remote_client

    client, state = worker
    start = client._auth_checked_at
    monkeypatch.setattr(remote_client, "time", SimpleNamespace(monotonic=lambda: start))
    state["fail_native_once"] = RemoteInvokeError("Connection lost")
    with pytest.raises(RemoteInvokeError, match="Connection lost"):
        client.get_item(7, monitoring=True)
    state["status"] = b'{"multiuser_enabled": false, "setup_required": false}'
    since = len(state["calls"])
    with pytest.raises(RemoteWorkerAuthenticationError):
        client.get_item(7, monitoring=True)
    assert not _native_calls(state, since)


@pytest.mark.parametrize("operation", ["capacity", "model_hash"])
def test_auth_status_404_is_not_a_legacy_endpoint_fallback(worker, operation):
    client, state = worker
    state["status"] = urllib.error.HTTPError("/api/v1/auth/status", 404, "Unavailable", {}, io.BytesIO(b""))
    since = len(state["calls"])
    with pytest.raises(RemoteWorkerAuthenticationError):
        if operation == "capacity":
            client.get_generation_worker_capacity()
        else:
            client.get_model_by_hash("hash")
    assert not _native_calls(state, since)
