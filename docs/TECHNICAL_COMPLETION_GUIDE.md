# Technical Completion Guide — BAN6800

## What has been added

1. `monitoring/batch_monitor.py`: input-quality and batch flag-rate summary.
2. Dashboard Monitoring section: accepts a non-confidential demonstration CSV and exports a batch summary.
3. `docs/MODEL_CARD.md`: intended use, limitations, evaluation, fairness, human oversight and monitoring recommendations.
4. `tests/`: API endpoint tests and batch-monitoring tests.
5. `.github/workflows/ci.yml`: compile and automated test workflow.
6. `Dockerfile.api`, `Dockerfile.dashboard`, `docker-compose.yml` and `.dockerignore`.
7. Corrected dashboard README paths from `dashboard/` to the actual `dashboards/` folder.

## Run tests locally

Use the project Python environment and install the pinned API dependencies:

```bash
python -m pip install -r requirements-api.txt
python -m pip install pytest httpx
python -m pytest -q tests
```

The serialized model was created with scikit-learn 1.9.1. Run it with the same scikit-learn version to avoid pickle compatibility warnings or behaviour differences.

## Run containers

With Docker Desktop or Docker Engine installed:

```bash
docker compose up --build
```

- API: http://localhost:8000
- API health: http://localhost:8000/health
- API docs: http://localhost:8000/docs
- Dashboard: http://localhost:8501

Stop services:

```bash
docker compose down
```

Container builds and runtime health checks must be executed on a Docker-enabled machine. Their presence in the repository is configuration evidence, not proof of a successful build or deployment.

## Enable GitHub Actions

Commit and push the updated files to the existing GitHub repository. The workflow runs on pushes and pull requests to `main` or `master`, and can also be started manually from the Actions tab.

After pushing:
1. Open the repository's Actions tab.
2. Open the `BAN6800 project checks` workflow.
3. Confirm the latest run is green.
4. Save a screenshot of the successful run for the capstone evidence.

## Monitoring interpretation

The monitoring utility uses the 3.09% internal chronological validation flag rate as an illustrative comparison point. It does not establish statistical drift, model degradation or accuracy. A production monitoring design would require a suitable reference dataset, stable feature baselines, ongoing telemetry, verified review outcomes and governance approval.

## Important deployment boundary

The public Streamlit dashboard is already documented in the Module 5 lecturer guide. This update does not push to GitHub, alter the live Streamlit deployment or publish the FastAPI service. The user must review and push the files; redeployment should be performed only after local tests and repository checks.
