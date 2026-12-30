#!/usr/bin/env bash
# Finishes the Azure setup. The API web app, plan and database were already created in the portal.
# Run in Git Bash, from the project folder, after `az login`. No password or token is stored in this file.
set -euo pipefail
export MSYS_NO_PATHCONV=1   # stops Git Bash from rewriting /app/... paths

RG="documindmlops"
PLAN="plan-documind"
API="documindmlops"
UI="documind-ui-adam"
DB="documind-db-adam-es26"
ST="stdocumind261936977"
ID="id-documind-deploy"
GH_USER="adamrafia222-a11y"
SUBJECT="repo:adamrafia222-a11y@261936977/documind_mlops@1516644763:ref:refs/heads/main"

read -rsp "GitHub token (read:packages): " GH_TOKEN; echo
read -rsp "Database password: " DB_PASS; echo

[ -f models/invoices_yolo.pt ] || { echo "Put the model files in ./models first"; exit 1; }
LOC=$(az appservice plan show -g $RG -n $PLAN --query location -o tsv | tr -d ' ' | tr '[:upper:]' '[:lower:]')

# 2. File shares for model weights and data
az storage account create -g $RG -n $ST -l $LOC --sku Standard_LRS
KEY=$(az storage account keys list -g $RG -n $ST --query "[0].value" -o tsv)
for S in models data; do az storage share create -n $S --account-name $ST --account-key "$KEY"; done
for D in scans monitoring; do
  az storage directory create -s data -n $D --account-name $ST --account-key "$KEY"
done
az storage file upload-batch -d models -s ./models --account-name $ST --account-key "$KEY"

# 3. UI web app on the same plan (the API app already exists)
az webapp create -g $RG -p $PLAN -n $UI \
  --container-image-name "ghcr.io/$GH_USER/documind-ui:latest" \
  --container-registry-url https://ghcr.io \
  --container-registry-user "$GH_USER" --container-registry-password "$GH_TOKEN"
API_HOST=$(az webapp show -g $RG -n $API --query defaultHostName -o tsv)

# 4. API settings and mounts
az webapp config appsettings set -g $RG -n $API --settings \
  WEBSITES_PORT=8000 WEBSITES_CONTAINER_START_TIME_LIMIT=600 \
  DATABASE_URL="postgresql://documind:$DB_PASS@$DB.postgres.database.azure.com:5432/postgres?sslmode=require" \
  DOCUMIND_BASE_DIR=/app TESSERACT_CMD=/usr/bin/tesseract OCR_LANG=eng+fra \
  DOCUMIND_HANDWRITING=off DOCUMIND_PRETRAINED_OCR=off
for S in models data; do
  az webapp config storage-account add -g $RG -n $API --custom-id $S \
    --storage-type AzureFiles --account-name $ST --share-name $S \
    --access-key "$KEY" --mount-path /app/$S
done

# 5. UI settings
az webapp config appsettings set -g $RG -n $UI --settings \
  WEBSITES_PORT=8501 DOCUMIND_API_URL="https://$API_HOST"

# 6. Passwordless login for GitHub Actions (OIDC)
az identity create -g $RG -n $ID -l $LOC
PRINCIPAL=$(az identity show -g $RG -n $ID --query principalId -o tsv)
for APP in $API $UI; do
  az role assignment create --assignee-object-id $PRINCIPAL \
    --assignee-principal-type ServicePrincipal --role "Website Contributor" \
    --scope "$(az webapp show -g $RG -n $APP --query id -o tsv)"
done
az identity federated-credential create -g $RG --identity-name $ID -n github-main \
  --issuer https://token.actions.githubusercontent.com \
  --subject "$SUBJECT" --audiences api://AzureADTokenExchange

echo "--- Put these in GitHub ---"
echo "Secret AZURE_CLIENT_ID:       $(az identity show -g $RG -n $ID --query clientId -o tsv)"
echo "Secret AZURE_TENANT_ID:       $(az account show --query tenantId -o tsv)"
echo "Secret AZURE_SUBSCRIPTION_ID: $(az account show --query id -o tsv)"
echo "Variable AZURE_API_NAME: $API"
echo "Variable AZURE_UI_NAME:  $UI"
echo "Variable AZURE_API_URL:  https://$API_HOST"
echo "Variable AZURE_UI_URL:   https://$(az webapp show -g $RG -n $UI --query defaultHostName -o tsv)"
