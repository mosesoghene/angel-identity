# Face Recognition Microservice

A high-performance, stateless microservice for face recognition operations, built with FastAPI, InsightFace, and Qdrant. This service is designed to be integrated into a larger security system, such as a private school's attendance and access control application.

## Overview

This service provides a simple, robust API for handling all face-related operations, allowing the primary application (e.g., a C# backend) to remain focused on its core business logic. It is designed to be run in a containerized environment using Docker.

### Features

-   **Face Registration**: Store multiple face embeddings for a single person ID.
-   **Face Verification**: Verify a face against the entire database and return the matching person ID and confidence score.
-   **Face Management**: Update and delete face embeddings for any person.
-   **High Performance**: Utilizes the efficient `buffalo_l` model from InsightFace and the fast Qdrant vector database.
-   **Secure**: Endpoints are protected via API key authentication.
-   **Production Ready**: Containerized with Docker and includes health checks for orchestration.

### Technical Stack

-   **Framework**: FastAPI
-   **Face Recognition**: InsightFace (`buffalo_l` model)
-   **Vector Database**: Qdrant
-   **Caching/Session**: Redis
-   **Containerization**: Docker & Docker Compose
-   **Python Version**: 3.10

---

## Setup and Running

### Running with Docker (Recommended)

This is the simplest and most reliable way to run the entire stack, including the application, the vector database, and the Redis cache.

**Prerequisites:**
-   Docker Desktop installed and running.
-   The `models/buffalo_l` directory containing the InsightFace model files must be present in the project root.

**Steps:**

1.  **Configure API Key**:
    Open the `.env` file and set a secure `API_KEY`.

2.  **Build and Run Services**:
    Open a terminal in the project root and run:
    