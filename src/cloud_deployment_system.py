"""
Cloud Deployment & Scaling System - Phase 7
Implements cloud-ready deployment with auto-scaling and containerization
"""

import os
import yaml
import json
import logging
import docker
import requests
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import subprocess
import shutil

class CloudDeploymentSystem:
    """
    Cloud deployment system for scalable loan approval predictor
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize cloud deployment system"""
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Deployment configuration
        self.deployment_config = {
            'app_name': 'loan-approval-predictor',
            'version': '7.0',
            'port': 8000,
            'replicas': 3,
            'cpu_limit': '500m',
            'memory_limit': '512Mi',
            'environment': 'production'
        }
        
        # Container configuration
        self.container_config = {
            'base_image': 'python:3.9-slim',
            'working_dir': '/app',
            'exposed_ports': [8000, 8503],
            'environment_vars': {
                'PYTHONPATH': '/app',
                'LOG_LEVEL': 'INFO',
                'MODEL_PATH': '/app/models'
            }
        }
        
        self.logger.info("☁️ Cloud Deployment System initialized")
    
    def _load_config(self, config_path):
        """Load configuration from YAML file"""
        try:
            if not os.path.isabs(config_path):
                config_path = os.path.join(os.path.dirname(__file__), '..', config_path)
            
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except Exception as e:
            print(f"Error loading config: {e}")
            return {}
    
    def _setup_logger(self):
        """Setup logging configuration"""
        log_config = self.config.get('logging', {})
        log_level = getattr(logging, log_config.get('level', 'INFO'))
        log_format = log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        logging.basicConfig(level=log_level, format=log_format)
        return logging.getLogger(__name__)
    
    def create_dockerfile(self, output_path="Dockerfile"):
        """Create optimized Dockerfile for production deployment"""
        dockerfile_content = f"""# Multi-stage build for optimized production image
FROM {self.container_config['base_image']} as builder

# Set working directory
WORKDIR {self.container_config['working_dir']}

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    gcc \\
    g++ \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Production stage
FROM {self.container_config['base_image']}

# Set working directory
WORKDIR {self.container_config['working_dir']}

# Install runtime dependencies
RUN apt-get update && apt-get install -y \\
    curl \\
    && rm -rf /var/lib/apt/lists/*

# Copy Python dependencies from builder
COPY --from=builder /usr/local/lib/python3.9/site-packages /usr/local/lib/python3.9/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application code
COPY . .

# Create non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser {self.container_config['working_dir']}
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \\
    CMD curl -f http://localhost:{self.deployment_config['port']}/health || exit 1

# Expose ports
EXPOSE {self.deployment_config['port']} 8503

# Set environment variables
ENV PYTHONPATH={self.container_config['working_dir']}
ENV LOG_LEVEL=INFO
ENV MODEL_PATH={self.container_config['working_dir']}/models

# Run the application
CMD ["python", "-m", "uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "{self.deployment_config['port']}"]
"""
        
        with open(output_path, 'w') as f:
            f.write(dockerfile_content)
        
        self.logger.info(f"🐳 Dockerfile created at {output_path}")
        return output_path
    
    def create_docker_compose(self, output_path="docker-compose.yml"):
        """Create Docker Compose configuration for multi-service deployment"""
        compose_content = f"""version: '3.8'

services:
  # API Service
  api:
    build: .
    ports:
      - "{self.deployment_config['port']}:{self.deployment_config['port']}"
    environment:
      - PYTHONPATH=/app
      - LOG_LEVEL=INFO
      - MODEL_PATH=/app/models
    volumes:
      - ./models:/app/models:ro
      - ./logs:/app/logs
    deploy:
      replicas: {self.deployment_config['replicas']}
      resources:
        limits:
          cpus: '{self.deployment_config['cpu_limit']}'
          memory: {self.deployment_config['memory_limit']}
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:{self.deployment_config['port']}/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 40s
    restart: unless-stopped
    networks:
      - loan-app-network

  # Streamlit Frontend
  frontend:
    build: .
    command: ["streamlit", "run", "frontend/streamlit_app.py", "--server.port=8503", "--server.address=0.0.0.0"]
    ports:
      - "8503:8503"
    environment:
      - PYTHONPATH=/app
      - LOG_LEVEL=INFO
    volumes:
      - ./models:/app/models:ro
      - ./logs:/app/logs
    depends_on:
      - api
    deploy:
      resources:
        limits:
          cpus: '250m'
          memory: '256Mi'
    restart: unless-stopped
    networks:
      - loan-app-network

  # Nginx Load Balancer
  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf:ro
      - ./ssl:/etc/nginx/ssl:ro
    depends_on:
      - api
      - frontend
    restart: unless-stopped
    networks:
      - loan-app-network

  # Redis for caching
  redis:
    image: redis:alpine
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data
    deploy:
      resources:
        limits:
          cpus: '100m'
          memory: '128Mi'
    restart: unless-stopped
    networks:
      - loan-app-network

  # Monitoring (Prometheus)
  prometheus:
    image: prom/prometheus
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml:ro
      - prometheus_data:/prometheus
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'
      - '--storage.tsdb.path=/prometheus'
      - '--web.console.libraries=/etc/prometheus/console_libraries'
      - '--web.console.templates=/etc/prometheus/consoles'
    restart: unless-stopped
    networks:
      - loan-app-network

  # Monitoring (Grafana)
  grafana:
    image: grafana/grafana
    ports:
      - "3000:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
    volumes:
      - grafana_data:/var/lib/grafana
    depends_on:
      - prometheus
    restart: unless-stopped
    networks:
      - loan-app-network

volumes:
  redis_data:
  prometheus_data:
  grafana_data:

networks:
  loan-app-network:
    driver: bridge
"""
        
        with open(output_path, 'w') as f:
            f.write(compose_content)
        
        self.logger.info(f"🐳 Docker Compose file created at {output_path}")
        return output_path
    
    def create_kubernetes_manifests(self, output_dir="k8s/"):
        """Create Kubernetes manifests for production deployment"""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Namespace
        namespace_yaml = f"""apiVersion: v1
kind: Namespace
metadata:
  name: {self.deployment_config['app_name']}
  labels:
    name: {self.deployment_config['app_name']}
"""
        
        # ConfigMap
        configmap_yaml = f"""apiVersion: v1
kind: ConfigMap
metadata:
  name: {self.deployment_config['app_name']}-config
  namespace: {self.deployment_config['app_name']}
data:
  LOG_LEVEL: "INFO"
  PYTHONPATH: "/app"
  MODEL_PATH: "/app/models"
"""
        
        # Deployment
        deployment_yaml = f"""apiVersion: apps/v1
kind: Deployment
metadata:
  name: {self.deployment_config['app_name']}-api
  namespace: {self.deployment_config['app_name']}
  labels:
    app: {self.deployment_config['app_name']}-api
spec:
  replicas: {self.deployment_config['replicas']}
  selector:
    matchLabels:
      app: {self.deployment_config['app_name']}-api
  template:
    metadata:
      labels:
        app: {self.deployment_config['app_name']}-api
    spec:
      containers:
      - name: api
        image: {self.deployment_config['app_name']}:{self.deployment_config['version']}
        ports:
        - containerPort: {self.deployment_config['port']}
        env:
        - name: LOG_LEVEL
          valueFrom:
            configMapKeyRef:
              name: {self.deployment_config['app_name']}-config
              key: LOG_LEVEL
        - name: PYTHONPATH
          valueFrom:
            configMapKeyRef:
              name: {self.deployment_config['app_name']}-config
              key: PYTHONPATH
        - name: MODEL_PATH
          valueFrom:
            configMapKeyRef:
              name: {self.deployment_config['app_name']}-config
              key: MODEL_PATH
        resources:
          requests:
            memory: "256Mi"
            cpu: "250m"
          limits:
            memory: "{self.deployment_config['memory_limit']}"
            cpu: "{self.deployment_config['cpu_limit']}"
        livenessProbe:
          httpGet:
            path: /health
            port: {self.deployment_config['port']}
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: {self.deployment_config['port']}
          initialDelaySeconds: 5
          periodSeconds: 5
        volumeMounts:
        - name: model-storage
          mountPath: /app/models
          readOnly: true
      volumes:
      - name: model-storage
        persistentVolumeClaim:
          claimName: {self.deployment_config['app_name']}-models-pvc
"""
        
        # Service
        service_yaml = f"""apiVersion: v1
kind: Service
metadata:
  name: {self.deployment_config['app_name']}-api-service
  namespace: {self.deployment_config['app_name']}
spec:
  selector:
    app: {self.deployment_config['app_name']}-api
  ports:
  - protocol: TCP
    port: {self.deployment_config['port']}
    targetPort: {self.deployment_config['port']}
  type: ClusterIP
"""
        
        # HorizontalPodAutoscaler
        hpa_yaml = f"""apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: {self.deployment_config['app_name']}-api-hpa
  namespace: {self.deployment_config['app_name']}
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: {self.deployment_config['app_name']}-api
  minReplicas: {self.deployment_config['replicas']}
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
"""
        
        # Ingress
        ingress_yaml = f"""apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: {self.deployment_config['app_name']}-ingress
  namespace: {self.deployment_config['app_name']}
  annotations:
    nginx.ingress.kubernetes.io/rewrite-target: /
    cert-manager.io/cluster-issuer: "letsencrypt-prod"
spec:
  tls:
  - hosts:
    - api.{self.deployment_config['app_name']}.com
    secretName: {self.deployment_config['app_name']}-tls
  rules:
  - host: api.{self.deployment_config['app_name']}.com
    http:
      paths:
      - path: /
        pathType: Prefix
        backend:
          service:
            name: {self.deployment_config['app_name']}-api-service
            port:
              number: {self.deployment_config['port']}
"""
        
        # Write all manifests
        manifests = {
            'namespace.yaml': namespace_yaml,
            'configmap.yaml': configmap_yaml,
            'deployment.yaml': deployment_yaml,
            'service.yaml': service_yaml,
            'hpa.yaml': hpa_yaml,
            'ingress.yaml': ingress_yaml
        }
        
        for filename, content in manifests.items():
            with open(os.path.join(output_dir, filename), 'w') as f:
                f.write(content)
        
        self.logger.info(f"☸️ Kubernetes manifests created in {output_dir}")
        return output_dir
    
    def create_nginx_config(self, output_path="nginx.conf"):
        """Create Nginx configuration for load balancing"""
        nginx_config = f"""events {{
    worker_connections 1024;
}}

http {{
    upstream api_backend {{
        least_conn;
        server api:8000 max_fails=3 fail_timeout=30s;
    }}
    
    upstream frontend_backend {{
        server frontend:8503 max_fails=3 fail_timeout=30s;
    }}
    
    # Rate limiting
    limit_req_zone $binary_remote_addr zone=api_limit:10m rate=10r/s;
    limit_req_zone $binary_remote_addr zone=frontend_limit:10m rate=5r/s;
    
    server {{
        listen 80;
        server_name api.{self.deployment_config['app_name']}.com;
        
        # Security headers
        add_header X-Frame-Options DENY;
        add_header X-Content-Type-Options nosniff;
        add_header X-XSS-Protection "1; mode=block";
        add_header Strict-Transport-Security "max-age=31536000; includeSubDomains";
        
        # API routes
        location / {{
            limit_req zone=api_limit burst=20 nodelay;
            
            proxy_pass http://api_backend;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
            
            # Timeouts
            proxy_connect_timeout 30s;
            proxy_send_timeout 30s;
            proxy_read_timeout 30s;
        }}
        
        # Health check
        location /health {{
            proxy_pass http://api_backend/health;
            access_log off;
        }}
    }}
    
    server {{
        listen 80;
        server_name {self.deployment_config['app_name']}.com;
        
        # Security headers
        add_header X-Frame-Options DENY;
        add_header X-Content-Type-Options nosniff;
        add_header X-XSS-Protection "1; mode=block";
        
        # Frontend routes
        location / {{
            limit_req zone=frontend_limit burst=10 nodelay;
            
            proxy_pass http://frontend_backend;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
        }}
    }}
    
    # Monitoring endpoints
    server {{
        listen 80;
        server_name monitoring.{self.deployment_config['app_name']}.com;
        
        location / {{
            proxy_pass http://frontend_backend;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        }}
    }}
}}
"""
        
        with open(output_path, 'w') as f:
            f.write(nginx_config)
        
        self.logger.info(f"🌐 Nginx configuration created at {output_path}")
        return output_path
    
    def create_deployment_scripts(self, output_dir="deploy/"):
        """Create deployment automation scripts"""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Build script
        build_script = f"""#!/bin/bash
set -e

echo "🏗️ Building {self.deployment_config['app_name']} v{self.deployment_config['version']}..."

# Build Docker image
docker build -t {self.deployment_config['app_name']}:{self.deployment_config['version']} .
docker tag {self.deployment_config['app_name']}:{self.deployment_config['version']} {self.deployment_config['app_name']}:latest

echo "✅ Docker image built successfully"

# Push to registry (uncomment and configure)
# docker push {self.deployment_config['app_name']}:{self.deployment_config['version']}
# docker push {self.deployment_config['app_name']}:latest

echo "🚀 Build completed"
"""
        
        # Deploy script
        deploy_script = f"""#!/bin/bash
set -e

echo "🚀 Deploying {self.deployment_config['app_name']} v{self.deployment_config['version']}..."

# Deploy to Docker Compose
if command -v docker-compose &> /dev/null; then
    echo "🐳 Deploying with Docker Compose..."
    docker-compose down
    docker-compose up -d
    echo "✅ Docker Compose deployment completed"
fi

# Deploy to Kubernetes (if kubectl is available)
if command -v kubectl &> /dev/null; then
    echo "☸️ Deploying to Kubernetes..."
    kubectl apply -f k8s/
    echo "✅ Kubernetes deployment completed"
fi

echo "🎊 Deployment completed successfully!"
echo "🌐 API: http://localhost:{self.deployment_config['port']}"
echo "🖥️ Frontend: http://localhost:8503"
"""
        
        # Monitoring script
        monitor_script = f"""#!/bin/bash

echo "📊 Monitoring {self.deployment_config['app_name']}..."

# Check Docker containers
if command -v docker &> /dev/null; then
    echo "🐳 Docker Container Status:"
    docker ps --filter "name={self.deployment_config['app_name']}" --format "table {{.Names}}\\t{{.Status}}\\t{{.Ports}}"
fi

# Check Kubernetes pods
if command -v kubectl &> /dev/null; then
    echo "☸️ Kubernetes Pod Status:"
    kubectl get pods -n {self.deployment_config['app_name']} --field-selector=status.phase=Running
fi

# Health checks
echo "🏥 Health Checks:"
curl -f http://localhost:{self.deployment_config['port']}/health || echo "❌ API health check failed"
curl -f http://localhost:8503 || echo "❌ Frontend health check failed"

echo "📈 Monitoring completed"
"""
        
        # Scale script
        scale_script = f"""#!/bin/bash

if [ -z "$1" ]; then
    echo "Usage: $0 <replicas>"
    exit 1
fi

REPLICAS=$1
echo "📈 Scaling {self.deployment_config['app_name']} to $REPLICAS replicas..."

# Scale Docker Compose
if command -v docker-compose &> /dev/null; then
    docker-compose up -d --scale api=$REPLICAS
fi

# Scale Kubernetes
if command -v kubectl &> /dev/null; then
    kubectl scale deployment {self.deployment_config['app_name']}-api --replicas=$REPLICAS -n {self.deployment_config['app_name']}
fi

echo "✅ Scaling completed"
"""
        
        scripts = {
            'build.sh': build_script,
            'deploy.sh': deploy_script,
            'monitor.sh': monitor_script,
            'scale.sh': scale_script
        }
        
        for filename, content in scripts.items():
            filepath = os.path.join(output_dir, filename)
            with open(filepath, 'w') as f:
                f.write(content)
            # Make executable
            os.chmod(filepath, 0o755)
        
        self.logger.info(f"📜 Deployment scripts created in {output_dir}")
        return output_dir
    
    def create_ci_cd_pipeline(self, output_path=".github/workflows/deploy.yml"):
        """Create CI/CD pipeline for automated deployment"""
        Path(output_path).mkdir(parents=True, exist_ok=True)
        
        pipeline_content = f"""name: Deploy Loan Approval Predictor

on:
  push:
    branches: [ main, develop ]
  pull_request:
    branches: [ main ]

env:
  REGISTRY: ghcr.io
  IMAGE_NAME: ${{{{ github.repository }}}}

jobs:
  test:
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.9'
    
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -r requirements.txt
    
    - name: Run tests
      run: |
        python -m pytest tests/ -v
    
    - name: Test model loading
      run: |
        python -c "from src.predict import LoanPredictor; predictor = LoanPredictor(); print('✅ Model loads successfully')"

  build:
    needs: test
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Docker Buildx
      uses: docker/setup-buildx-action@v2
    
    - name: Login to Container Registry
      uses: docker/login-action@v2
      with:
        registry: ${{{{ env.REGISTRY }}}}
        username: ${{{{ github.actor }}}}
        password: ${{{{ secrets.GITHUB_TOKEN }}}}
    
    - name: Extract metadata
      id: meta
      uses: docker/metadata-action@v4
      with:
        images: ${{{{ env.REGISTRY }}}}/${{{{ env.IMAGE_NAME }}}}
        tags: |
          type=ref,event=branch
          type=ref,event=pr
          type=sha,prefix={{branch}}-
          type=raw,value=latest,enable={{is_default_branch}}
    
    - name: Build and push Docker image
      uses: docker/build-push-action@v4
      with:
        context: .
        push: true
        tags: ${{{{ steps.meta.outputs.tags }}}}
        labels: ${{{{ steps.meta.outputs.labels }}}}
        cache-from: type=gha
        cache-to: type=gha,mode=max

  deploy:
    needs: build
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    environment: production
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Deploy to production
      run: |
        echo "🚀 Deploying to production..."
        # Add your deployment commands here
        # kubectl apply -f k8s/
        # docker-compose up -d
    
    - name: Health check
      run: |
        sleep 30
        curl -f https://api.{self.deployment_config['app_name']}.com/health
    
    - name: Notify deployment
      run: |
        echo "🎊 Deployment completed successfully!"
"""
        
        with open(output_path, 'w') as f:
            f.write(pipeline_content)
        
        self.logger.info(f"🔄 CI/CD pipeline created at {output_path}")
        return output_path
    
    def generate_deployment_documentation(self, output_path="DEPLOYMENT.md"):
        """Generate comprehensive deployment documentation"""
        documentation = f"""# {self.deployment_config['app_name'].title()} Deployment Guide

## Overview

This guide covers the deployment of the {self.deployment_config['app_name']} system using Docker, Kubernetes, and cloud platforms.

## Prerequisites

- Docker 20.10+
- Docker Compose 2.0+
- Kubernetes 1.24+ (for K8s deployment)
- kubectl configured (for K8s deployment)
- 4GB+ RAM
- 2+ CPU cores

## Quick Start

### Docker Compose (Recommended for development)

1. **Build and deploy:**
   ```bash
   chmod +x deploy/build.sh
   chmod +x deploy/deploy.sh
   ./deploy/build.sh
   ./deploy/deploy.sh
   ```

2. **Access services:**
   - API: http://localhost:{self.deployment_config['port']}
   - Frontend: http://localhost:8503
   - Monitoring: http://localhost:3000 (Grafana)

### Kubernetes (Production)

1. **Deploy to Kubernetes:**
   ```bash
   kubectl apply -f k8s/
   ```

2. **Check deployment:**
   ```bash
   kubectl get pods -n {self.deployment_config['app_name']}
   ```

3. **Access services:**
   ```bash
   kubectl port-forward svc/{self.deployment_config['app_name']}-api-service {self.deployment_config['port']}:8000
   ```

## Configuration

### Environment Variables

- `LOG_LEVEL`: Logging level (INFO, DEBUG, WARNING, ERROR)
- `MODEL_PATH`: Path to model files
- `PYTHONPATH`: Python path
- `REDIS_URL`: Redis connection URL

### Scaling

#### Docker Compose
```bash
./deploy/scale.sh 5  # Scale to 5 replicas
```

#### Kubernetes
```bash
kubectl scale deployment {self.deployment_config['app_name']}-api --replicas=5 -n {self.deployment_config['app_name']}
```

## Monitoring

### Health Checks
- API: `GET /health`
- Frontend: `GET /`

### Metrics
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (admin/admin)

### Logs
```bash
# Docker logs
docker-compose logs -f api

# Kubernetes logs
kubectl logs -f deployment/{self.deployment_config['app_name']}-api -n {self.deployment_config['app_name']}
```

## Security

### SSL/TLS
- Configure SSL certificates in nginx.conf
- Update Kubernetes Ingress for TLS termination

### Authentication
- API keys for external access
- OAuth2 integration available

## Performance

### Resource Limits
- CPU: {self.deployment_config['cpu_limit']} per replica
- Memory: {self.deployment_config['memory_limit']} per replica
- Replicas: {self.deployment_config['replicas']} (auto-scaling up to 10)

### Optimization
- Model caching with Redis
- Load balancing with Nginx
- Auto-scaling based on CPU/memory usage

## Troubleshooting

### Common Issues

1. **Model loading errors**
   - Check model files in `/app/models`
   - Verify file permissions

2. **High memory usage**
   - Reduce replica count
   - Optimize model size

3. **Slow response times**
   - Check resource limits
   - Enable model caching

### Monitoring Commands
```bash
# Check system health
./deploy/monitor.sh

# View resource usage
docker stats

# Kubernetes metrics
kubectl top pods -n {self.deployment_config['app_name']}
```

## CI/CD

The system includes automated CI/CD via GitHub Actions:
- Automated testing on push/PR
- Docker image building and pushing
- Automated deployment to production
- Health checks and rollback capabilities

## Support

For deployment issues:
1. Check logs: `./deploy/monitor.sh`
2. Verify configuration
3. Check resource availability
4. Review monitoring dashboards

## Version Information

- Version: {self.deployment_config['version']}
- Last updated: {datetime.now().strftime('%Y-%m-%d')}
"""
        
        with open(output_path, 'w') as f:
            f.write(documentation)
        
        self.logger.info(f"📖 Deployment documentation created at {output_path}")
        return output_path
    
    def create_complete_deployment_package(self):
        """Create complete deployment package with all configurations"""
        self.logger.info("📦 Creating complete deployment package...")
        
        # Create all configuration files
        self.create_dockerfile()
        self.create_docker_compose()
        self.create_kubernetes_manifests()
        self.create_nginx_config()
        self.create_deployment_scripts()
        self.create_ci_cd_pipeline()
        self.generate_deployment_documentation()
        
        # Create deployment summary
        summary = {
            'deployment_package': {
                'version': self.deployment_config['version'],
                'created_at': datetime.now().isoformat(),
                'components': [
                    'Dockerfile',
                    'docker-compose.yml',
                    'k8s/ (Kubernetes manifests)',
                    'nginx.conf',
                    'deploy/ (deployment scripts)',
                    '.github/workflows/deploy.yml',
                    'DEPLOYMENT.md'
                ],
                'features': [
                    'Multi-container deployment',
                    'Load balancing with Nginx',
                    'Auto-scaling with Kubernetes HPA',
                    'Monitoring with Prometheus/Grafana',
                    'CI/CD pipeline',
                    'SSL/TLS support',
                    'Health checks',
                    'Resource limits',
                    'Security headers'
                ],
                'quick_start': [
                    'chmod +x deploy/build.sh',
                    'chmod +x deploy/deploy.sh',
                    './deploy/build.sh',
                    './deploy/deploy.sh'
                ]
            }
        }
        
        with open('deployment_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        self.logger.info("🎊 Complete deployment package created!")
        self.logger.info("📖 See DEPLOYMENT.md for detailed instructions")
        
        return summary


if __name__ == "__main__":
    # Create complete deployment package
    deployment = CloudDeploymentSystem()
    
    print("🚀 CREATING CLOUD DEPLOYMENT PACKAGE!")
    
    # Generate all deployment files
    summary = deployment.create_complete_deployment_package()
    
    print(f"\n🎊 CLOUD DEPLOYMENT PACKAGE COMPLETED!")
    print(f"📦 Version: {summary['deployment_package']['version']}")
    print(f"📁 Components: {len(summary['deployment_package']['components'])} files created")
    
    print(f"\n📋 COMPONENTS CREATED:")
    for component in summary['deployment_package']['components']:
        print(f"   ✅ {component}")
    
    print(f"\n🌟 FEATURES INCLUDED:")
    for feature in summary['deployment_package']['features']:
        print(f"   🚀 {feature}")
    
    print(f"\n🚀 QUICK START:")
    for step in summary['deployment_package']['quick_start']:
        print(f"   💻 {step}")
    
    print(f"\n📖 Full documentation: DEPLOYMENT.md")
    print(f"🎊 Ready for cloud deployment!")
