# 🐳 **Docker Deployment Guide**

Deploy the Loan Approval Predictor using Docker containers.

## 🚀 **Quick Start**

```bash
# Build and run all services
docker-compose up

# Production deployment
docker-compose -f docker-compose.production.yml up -d
```

## 📋 **Services**

- **API Server**: FastAPI backend (port 8000)
- **Frontend**: Streamlit dashboard (port 8501)
- **Database**: PostgreSQL (optional)
- **Redis**: Caching (optional)

## 🔧 **Configuration**

Edit `.env` file before deployment:

```env
# Database
DATABASE_URL=postgresql://user:pass@localhost/dbname

# Redis
REDIS_URL=redis://localhost:6379

# Security
SECRET_KEY=your-secret-key-here
ENVIRONMENT=production
```

## 🌐 **Access Points**

- **Frontend**: http://localhost:8501
- **API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs

## 📊 **Production Tips**

- Use `docker-compose.production.yml` for production
- Set strong `SECRET_KEY`
- Configure database persistence
- Enable SSL/TLS termination
- Set up monitoring and logging

## 🔍 **Health Checks**

```bash
# Check service status
docker-compose ps

# View logs
docker-compose logs -f

# Restart services
docker-compose restart
```

## 🚨 **Troubleshooting**

**Port conflicts?** Change ports in docker-compose.yml

**Permission errors?** Check Docker permissions

**Memory issues?** Increase Docker memory limits
