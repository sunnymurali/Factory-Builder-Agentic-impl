# Docker Setup & WSL Guide

## Prerequisites

Make sure Docker is available in WSL. The easiest way on Windows 11 is Docker Desktop with WSL2 integration:

- Docker Desktop → Settings → Resources → WSL Integration → enable your distro (e.g. Ubuntu)

Or install Docker Engine directly inside WSL:

```bash
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER   # then restart WSL
```

## Navigate to the project

Your Windows `C:\Users\Sunny\Documents\LearnCode` is mounted at:

```bash
cd /mnt/c/Users/Sunny/Documents/LearnCode/sql_agent
```

## Commands

**Build and start both services**
```bash
docker compose up --build
```

**Rebuild only one service (e.g. after code changes)**
```bash
docker compose up --build sql_agent
```

**Run in detached (background) mode**
```bash
docker compose up --build -d
```

**View logs**
```bash
docker compose logs -f
```

**Stop everything**
```bash
docker compose down
```

**Stop and wipe the vector data volume**
```bash
docker compose down -v
```

## Notes

- `vectorservice.Dockerfile` is a dev-friendly version of the vector service — uses standard `python:3.11-slim` instead of the corporate Red Hat UBI image, and skips the internal CA cert downloads. Safe to use locally or in WSL without VPN.
- The build context for `vectorservice` is set to the parent `LearnCode/` folder so Docker can reach both `sql_agent/` and `vectorservice/` files.

## Service URLs

| Service | URL |
|---|---|
| SQL Agent | http://localhost:8001 |
| Vector Service | http://localhost:6333 |
| SQL Agent Docs | http://localhost:8001/docs |
| Vector Service Health | http://localhost:6333/health |
