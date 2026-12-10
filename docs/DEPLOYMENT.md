# Azure Deployment – RetinoGrade AI

## 1. Overview

RetinoGrade AI is deployed using Microsoft Azure Container Apps.

The application is containerized using Docker, with the Docker image hosted on Docker Hub and deployed to Azure Container Apps.

**Live Application:**

https://retinograde-ai.blueflower-e9591803.francecentral.azurecontainerapps.io/

## 2. Deployment Technologies

- **Cloud Provider:** Microsoft Azure
- **Deployment Service:** Azure Container Apps
- **Containerization:** Docker
- **Container Registry:** Docker Hub
- **Container Image:** `omarkhaled67/retinograde-ai:v2`
- **Region:** France Central
- **Ingress:** Public HTTP ingress with HTTPS access

## 3. Docker Configuration

The Docker configuration is located at:

`docker/Dockerfile`

The Docker image contains the application dependencies and the components required to run the system.

### Build Docker Image

From the project root:

```bash
docker build -f docker/Dockerfile -t omarkhaled67/retinograde-ai:v2 .
```

### Push Image to Docker Hub

```bash
docker push omarkhaled67/retinograde-ai:v2
```

## 4. Azure Container Apps Configuration

The application is deployed as an Azure Container App with the following configuration:

| Setting | Value |
|---|---|
| Container App Name | retinograde-ai |
| Cloud Service | Azure Container Apps |
| Region | France Central |
| Image Registry | Docker Hub |
| Image | omarkhaled67/retinograde-ai:v2 |
| Ingress | Enabled |
| Ingress Traffic | External |
| Target Port | 8000 |
| Transport | HTTP |

### Container Startup Configuration

The Azure container configuration uses the following startup command:

**Command:**
```bash
uvicorn
```

**Arguments:**
```bash
Backend_API.API:app --host 0.0.0.0 --port 8000
```

This starts the FastAPI application and makes it accessible through the container's network interface.

## 5. Accessing the Application

The deployed application can be accessed through the following endpoints:

| Endpoint | Description |
|---|---|
| `/` | Application root |
| `/docs` | FastAPI interactive API documentation |
| `/health` | Application health check |
| `/predict` | Diabetic Retinopathy prediction endpoint |

**Base URL:**

https://retinograde-ai.blueflower-e9591803.francecentral.azurecontainerapps.io/

**API Documentation:**

https://retinograde-ai.blueflower-e9591803.francecentral.azurecontainerapps.io/docs

**Health Check:**

https://retinograde-ai.blueflower-e9591803.francecentral.azurecontainerapps.io/health

## 6. Updating the Deployment

Whenever the application is updated:

1. Rebuild the Docker image.
2. Push the updated image to Docker Hub.
3. Update the container image version in Azure Container Apps.
4. Verify the deployment through the application URL and health endpoint.

## 7. Deployment Status

The application has been deployed to Microsoft Azure Container Apps and is accessible through its public endpoint.
