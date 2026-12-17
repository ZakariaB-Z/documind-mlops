# DocuMind n8n Automation & MLOps Workflows

Cette suite de **4 workflows n8n** orchestre l'automatisation métier OCR et la surveillance MLOps continue autour de l'API FastAPI DocuMind (`http://api:8000`).

## Architecture des Workflows

| Fichier | Déclencheur | Endpoints DocuMind | Sortie |
|---|---|---|---|
| `01_document_intake_ocr_routing.json` | `POST /webhook/documind-intake` | `POST /extract` | Export JSON dans `data/exports/<type>s/` (`conf >= 0.85` & 0 alerte) ou alerte HITL dans `data/exports/alerts/` + Webhook |
| `02_health_and_drift_monitoring_alert.json` | Cron horaire + Manuel | `GET /health`, `GET /monitoring/drift` | Rapport incident dans `data/exports/alerts/` + Webhook si API/DB/modèle KO ou dérive PSI/KS/Chi² |
| `03_hitl_review_queue_digest.json` | Cron quotidien (09h00) + Manuel | `POST /auth/login`, `GET /review?status=pending`, `GET /stats` | Digest quotidien JSON dans `data/exports/digests/` + Webhook si `pending > 0` |
| `04_validated_dataset_export_retraining_prep.json` | Cron hebdo (dim. 02h00) + Manuel | `POST /auth/login`, `GET /review/counts`, `GET /dataset/export` | Archive ZIP horodatée dans `data/exports/retraining_snapshots/` si `validated >= 10` |

## Démarrage Rapide avec Docker Compose

1. Démarrez la pile principale avec le profil **automation** (`postgres`, `api`, `ui`, `n8n`), ou **observability** pour inclure aussi `mlflow` et `prometheus` :

   ```powershell
   docker compose --profile automation up -d --build
   ```

2. Ouvrez l'interface n8n : **http://127.0.0.1:5678**

3. Importez les 4 workflows :
   - **Via l'UI n8n :** *Workflows $\rightarrow$ Import from File* et sélectionnez les 4 fichiers dans `n8n/workflows/`.
   - **Ou via la CLI Docker :**
     ```powershell
     docker compose exec n8n n8n import:workflow --separate --input=/workflows
     ```

## Variables d'Environnement (`.env`)

- `DOCUMIND_API_URL` : URL de l'API FastAPI (dans Docker Compose : `http://api:8000`).
- `DOCUMIND_UI_URL` : URL de l'interface Streamlit pour les liens HITL (`http://localhost:8501`).
- `DOCUMIND_ALERT_WEBHOOK_URL` *(optionnel)* : URL Webhook (Slack, Discord, Teams ou endpoint interne) recevant les alertes et digests. Si vide, les workflows continuent d'écrire les fichiers d'audit locaux dans `data/exports/`.
- `DOCUMIND_SERVICE_EMAIL` & `DOCUMIND_SERVICE_PASSWORD` : Compte utilisateur DocuMind utilisé par les workflows `03` et `04` pour `/auth/login`.

## Test Manuel du Workflow 01 (Webhook OCR)

Une fois le workflow `01` activé dans n8n :

```powershell
curl.exe -X POST "http://127.0.0.1:5678/webhook/documind-intake?doc_type=auto" `
  -F "file=@tests/data/receipt_009000.jpg"
```

- Si la confiance moyenne est $\ge 0.85$ sans avertissement, le JSON structuré est écrit dans `data/exports/receipts/` et le webhook renvoie `200 OK` (`"status": "auto_approved"`).
- Sinon, une alerte HITL est enregistrée dans `data/exports/alerts/` et le webhook renvoie `202 Accepted` (`"status": "pending_review"`).
