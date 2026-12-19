#!/usr/bin/env bash
# backup-db.sh - back up the agentic_ai PostgreSQL database with pg_dump.
#
# Usage on the VM:
#   chmod +x backup-db.sh
#   ./backup-db.sh
#
# Creates a dated SQL file in ./backups/ (next to this script), keeps it
# readable only by its owner, and deletes backups older than 7 days.
# Database settings are read from the .env file next to this script, so
# no password is written inside this script.
#
# Restore example (run as the postgres admin user):
#   sudo -u postgres psql -d agentic_ai -f backups/agentic_ai_YYYY-MM-DD_HHMMSS.sql

set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKUP_DIR="$APP_DIR/backups"

# Load DB_* values from .env if present (values must not contain spaces)
if [ -f "$APP_DIR/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "$APP_DIR/.env"
    set +a
fi

DB_HOST="${DB_HOST:-localhost}"
DB_PORT="${DB_PORT:-5432}"
DB_NAME="${DB_NAME:-agentic_ai}"
DB_USER="${DB_USER:-agent_user}"
DB_PASSWORD="${DB_PASSWORD:-}"

mkdir -p "$BACKUP_DIR"
TIMESTAMP="$(date +%Y-%m-%d_%H%M%S)"
BACKUP_FILE="$BACKUP_DIR/${DB_NAME}_${TIMESTAMP}.sql"

PGPASSWORD="$DB_PASSWORD" pg_dump \
    -h "$DB_HOST" \
    -p "$DB_PORT" \
    -U "$DB_USER" \
    -d "$DB_NAME" \
    -f "$BACKUP_FILE"

chmod 600 "$BACKUP_FILE"
echo "Backup written to: $BACKUP_FILE"

# Retention: remove backups older than 7 days
find "$BACKUP_DIR" -name "${DB_NAME}_*.sql" -type f -mtime +7 -delete
