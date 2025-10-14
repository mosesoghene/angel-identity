"""
Comprehensive tests for the Face Recognition Microservice API.

These tests use pytest and a TestClient to simulate HTTP requests to the FastAPI
application. External dependencies like the FaceService and VectorStore are mocked
to ensure the tests are fast, reliable, and focus solely on the API layer's behavior
(routing, request/response validation, error handling, etc.).
"""

import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

# Before importing the app, set the API_KEY for the test environment
import os

os.environ['API_KEY'] = 'test-secret-key'

from app.main import app
from app.exceptions import (
    FaceNotDetectedError,
    MultipleFacesError,
    PoorImageQualityError,
    PersonNotFoundError
)

# A valid, tiny (1x1 pixel) black PNG image encoded in Base64
# This is used as valid input for image fields.
TINY_B64_IMAGE = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="


@pytest.fixture(scope="module")
def client():
    """
    Pytest fixture to create a TestClient instance for the FastAPI app.
    This client will be used to make requests to the endpoints.
    """
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def mock_services():
    """
    Pytest fixture to automatically mock the FaceService for all tests.
    This prevents the actual model from being loaded and avoids dependency on
    Qdrant/Redis during testing.
    """
    with patch("app.main.face_service", autospec=True) as mock_face_service:
        yield mock_face_service


# --- Test Cases ---

def test_health_check(client: TestClient):
    """
    Tests the public /health endpoint.
    """
    # Mock the health check results from dependencies
    with patch("app.main.vector_store.health_check", return_value=True), \
            patch("app.main.redis_client.ping", return_value=True):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True
        assert data["qdrant"] == "connected"
        assert data["redis"] == "connected"


def test_authentication(client: TestClient):
    """
    Tests the API key authentication middleware.
    """
    # 1. No API Key
    response = client.post("/register", json={"person_id": "test", "images": []})
    assert response.status_code == 401
    assert response.json()["error"] == "UNAUTHORIZED"

    # 2. Incorrect API Key
    response = client.post(
        "/register",
        headers={"X-API-Key": "wrong-key"},
        json={"person_id": "test", "images": []}
    )
    assert response.status_code == 401
    assert response.json()["error"] == "UNAUTHORIZED"

    # 3. Correct API Key (should pass auth and hit validation)
    response = client.post(
        "/register",
        headers={"X-API-Key": "test-secret-key"},
        json={"person_id": "test", "images": []}  # Invalid body to test auth pass-through
    )
    assert response.status_code == 422  # 422 Unprocessable Entity due to validation error


# --- /register Endpoint Tests ---

def test_register_success(client: TestClient, mock_services: MagicMock):
    """
    Tests successful registration.
    """
    mock_services.register_face.return_value = {
        "embeddings_stored": 1,
        "average_quality": 0.95
    }

    response = client.post(
        "/register",
        headers={"X-API-Key": "test-secret-key"},
        json={"person_id": "person-123", "images": [TINY_B64_IMAGE]}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["embeddings_stored"] == 1
    assert data["average_quality"] == 0.95
    mock_services.register_face.assert_called_once_with("person-123", [TINY_B64_IMAGE])


def test_register_face_not_detected(client: TestClient, mock_services: MagicMock):
    """
    Tests registration failure when no face is detected.
    """
    mock_services.register_face.side_effect = FaceNotDetectedError("No face found.")

    response = client.post(
        "/register",
        headers={"X-API-Key": "test-secret-key"},
        json={"person_id": "person-123", "images": [TINY_B64_IMAGE]}
    )

    assert response.status_code == 400
    data = response.json()
    assert data["error"] == "FACE_NOT_DETECTED"
    assert "No face found" in data["message"]


def test_register_multiple_faces(client: TestClient, mock_services: MagicMock):
    """
    Tests registration failure when multiple faces are detected.
    """
    mock_services.register_face.side_effect = MultipleFacesError("Too many faces.")

    response = client.post(
        "/register",
        headers={"X-API-Key": "test-secret-key"},
        json={"person_id": "person-123", "images": [TINY_B64_IMAGE]}
    )

    assert response.status_code == 400
    data = response.json()
    assert data["error"] == "MULTIPLE_FACES_DETECTED"
    assert "Too many faces" in data["message"]


def test_register_invalid_input(client: TestClient):
    """
    Tests registration with invalid request body (non-base64 image).
    """
    response = client.post(
        "/register",
        headers={"X-API-Key": "test-secret-key"},
        json={"person_id": "person-123", "images": ["this-is-not-base64"]}
    )
    assert response.status_code == 422  # FastAPI's validation error


# --- /verify Endpoint Tests ---

def test_verify_match_found(client: TestClient, mock_services: MagicMock):
    """
    Tests successful verification with a match.
    """
    mock_services.verify_face.return_value = {
        "person_id": "person-123",
        "confidence": 0.88
    }

    response = client.post(
        "/verify",
        headers={"X-API-Key": "test-secret-key"},
        json={"image": TINY_B64_IMAGE}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["person_id"] == "person-123"
    assert data["confidence"] == 0.88
    mock_services.verify_face.assert_called_once_with(TINY_B64_IMAGE)


def test_verify_no_match_found(client: TestClient, mock_services: MagicMock):
    """
    Tests verification where no match is found above the threshold.
    This should still be a 200 OK response.
    """
    mock_services.verify_face.return_value = {
        "person_id": None,
        "confidence": 0.0
    }

    response = client.post(
        "/verify",
        headers={"X-API-Key": "test-secret-key"},
        json={"image": TINY_B64_IMAGE}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["person_id"] is None
    assert data["confidence"] == 0.0


def test_verify_poor_quality(client: TestClient, mock_services: MagicMock):
    """
    Tests verification failure due to poor image quality.
    """
    mock_services.verify_face.side_effect = PoorImageQualityError("Image is too blurry.")

    response = client.post(
        "/verify",
        headers={"X-API-Key": "test-secret-key"},
        json={"image": TINY_B64_IMAGE}
    )

    assert response.status_code == 400
    data = response.json()
    assert data["error"] == "POOR_IMAGE_QUALITY"
    assert "blurry" in data["message"]


# --- /faces/{person_id} Endpoint Tests ---

def test_update_faces_success(client: TestClient, mock_services: MagicMock):
    """
    Tests successful update of a person's embeddings.
    """
    mock_services.update_face.return_value = {"embeddings_updated": 3}

    response = client.put(
        "/faces/person-123",
        headers={"X-API-Key": "test-secret-key"},
        json={"images": [TINY_B64_IMAGE] * 3}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["embeddings_updated"] == 3
    mock_services.update_face.assert_called_once_with("person-123", [TINY_B64_IMAGE] * 3)


def test_delete_faces_success(client: TestClient, mock_services: MagicMock):
    """
    Tests successful deletion of a person's embeddings.
    """
    mock_services.delete_face.return_value = True

    response = client.delete(
        "/faces/person-123",
        headers={"X-API-Key": "test-secret-key"}
    )

    assert response.status_code == 200
    assert response.json() == {"success": True}
    mock_services.delete_face.assert_called_once_with("person-123")
