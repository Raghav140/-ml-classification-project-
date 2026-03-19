#!/bin/bash
# Production Docker entrypoint script for Loan Approval Predictor API

set -e

# Function to log messages
log() {
    echo "$(date '+%Y-%m-%d %H:%M:%S') [ENTRYPOINT] $1"
}

# Function to check if a file exists
check_file() {
    if [[ ! -f "$1" ]]; then
        log "ERROR: Required file $1 not found"
        exit 1
    fi
}

# Function to wait for service
wait_for_service() {
    local host=$1
    local port=$2
    local service=$3
    local timeout=${4:-30}
    
    log "Waiting for $service at $host:$port..."
    
    for i in $(seq 1 $timeout); do
        if nc -z "$host" "$port" 2>/dev/null; then
            log "$service is ready!"
            return 0
        fi
        sleep 1
    done
    
    log "ERROR: $service not ready after $timeout seconds"
    return 1
}

# Function to validate environment
validate_environment() {
    log "Validating environment..."
    
    # Check required directories
    mkdir -p /app/logs /app/models /app/temp
    
    # Check model file
    if [[ -n "$MODEL_PATH" ]]; then
        check_file "$MODEL_PATH"
    else
        check_file "/app/models/best_model.pkl"
    fi
    
    # Validate critical environment variables
    if [[ "$ENVIRONMENT" == "production" ]]; then
        if [[ "$SECRET_KEY" == "your-secret-key-change-in-production" ]]; then
            log "WARNING: Using default SECRET_KEY in production!"
        fi
    fi
    
    log "Environment validation completed"
}

# Function to initialize application
initialize_app() {
    log "Initializing application..."
    
    # Set Python path
    export PYTHONPATH="/app:$PYTHONPATH"
    
    # Create log directories
    mkdir -p /app/logs
    
    # Set default environment variables
    export ENVIRONMENT=${ENVIRONMENT:-production}
    export HOST=${HOST:-0.0.0.0}
    export PORT=${PORT:-8000}
    export WORKERS=${WORKERS:-4}
    export LOG_LEVEL=${LOG_LEVEL:-INFO}
    export MODEL_PATH=${MODEL_PATH:-/app/models/best_model.pkl}
    export LOG_FILE=${LOG_FILE:-/app/logs/api.log}
    
    log "Application initialized with:"
    log "  Environment: $ENVIRONMENT"
    log "  Host: $HOST"
    log "  Port: $PORT"
    log "  Workers: $WORKERS"
    log "  Log Level: $LOG_LEVEL"
    log "  Model Path: $MODEL_PATH"
    log "  Log File: $LOG_FILE"
}

# Function to run health check
health_check() {
    log "Running pre-start health check..."
    
    # Check if Python can import required modules
    python -c "
import sys
try:
    import fastapi
    import uvicorn
    import pandas
    import numpy
    import sklearn
    import shap
    import pydantic
    log('All required modules imported successfully')
except ImportError as e:
    log(f'ERROR: Failed to import module: {e}')
    sys.exit(1)
"
    
    if [[ $? -ne 0 ]]; then
        log "ERROR: Module import check failed"
        exit 1
    fi
    
    # Test model loading
    python -c "
import sys
import os
sys.path.append('/app')
try:
    from src.predict import LoanPredictor
    predictor = LoanPredictor()
    predictor.load_model_and_components('$MODEL_PATH')
    log('Model loaded successfully')
except Exception as e:
    log(f'ERROR: Failed to load model: {e}')
    sys.exit(1)
"
    
    if [[ $? -ne 0 ]]; then
        log "ERROR: Model loading check failed"
        exit 1
    fi
    
    log "Pre-start health check passed"
}

# Function to start application
start_app() {
    log "Starting Loan Approval Predictor API..."
    
    # Set umask for security
    umask 022
    
    # Start the application
    if [[ "$ENVIRONMENT" == "development" ]]; then
        # Development mode with auto-reload
        exec python -m uvicorn api.production_app:app \
            --host "$HOST" \
            --port "$PORT" \
            --reload \
            --log-level "$LOG_LEVEL" \
            --access-log
    else
        # Production mode
        exec python -m uvicorn api.production_app:app \
            --host "$HOST" \
            --port "$PORT" \
            --workers "$WORKERS" \
            --log-level "$LOG_LEVEL" \
            --access-log \
            --no-access-log \
            --timeout-keep-alive 65 \
            --timeout-graceful-shutdown 30
    fi
}

# Function to handle signals
cleanup() {
    log "Received shutdown signal, cleaning up..."
    # Add cleanup tasks here
    exit 0
}

# Set up signal handlers
trap cleanup SIGTERM SIGINT

# Main execution
main() {
    log "Starting Loan Approval Predictor API container..."
    
    # Wait for any dependent services
    if [[ -n "$REDIS_URL" ]]; then
        # Extract host and port from REDIS_URL
        REDIS_HOST=$(echo "$REDIS_URL" | sed -n 's/.*:\/\/\([^:]*\):.*/\1/p')
        REDIS_PORT=$(echo "$REDIS_URL" | sed -n 's/.*:\([0-9]*\).*/\1/p')
        wait_for_service "$REDIS_HOST" "$REDIS_PORT" "Redis" 30
    fi
    
    if [[ -n "$DATABASE_URL" ]]; then
        # Extract host and port from DATABASE_URL
        DB_HOST=$(echo "$DATABASE_URL" | sed -n 's/.*@\([^:]*\):.*/\1/p')
        DB_PORT=$(echo "$DATABASE_URL" | sed -n 's/.*:\([0-9]*\)\/.*/\1/p')
        wait_for_service "$DB_HOST" "$DB_PORT" "Database" 30
    fi
    
    # Run initialization steps
    validate_environment
    initialize_app
    health_check
    
    # Start the application
    start_app
}

# Execute main function
main "$@"
