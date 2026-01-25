# F1 Prediction System - Docker Deployment Guide

## 🐳 Docker Deployment Options

### Option 1: Quick Deployment (Recommended)
```bash
# Navigate to f1 prediction directory
cd "f1 prediction"

# Deploy with Docker Compose (easiest)
docker-compose up -d

# Check if running
docker-compose ps

# View logs
docker-compose logs -f

# Stop deployment
docker-compose down
```

### Option 2: Manual Docker Build
```bash
# Build the Docker image
docker build -t f1-prediction:latest .

# Run the container
docker run -d \
  -p 5000:5000 \
  --name f1-prediction \
  -e FLASK_ENV=production \
  f1-prediction:latest

# Check if running
docker ps

# View logs
docker logs f1-prediction

# Stop container
docker stop f1-prediction
docker rm f1-prediction
```

### Option 3: Automated Deployment Script
```bash
# Use the deployment script
python deploy.py --docker
```

## 🔧 Configuration Options

### Environment Variables
Create a `.env` file for custom configuration:
```bash
FLASK_ENV=production
SECRET_KEY=your-secret-key-here
LOG_LEVEL=INFO
RATE_LIMIT=30
```

### Custom Port
To run on a different port, modify `docker-compose.yml`:
```yaml
ports:
  - "8080:5000"  # Run on port 8080 instead of 5000
```

## 🚀 Access Your Application

Once deployed, access your F1 prediction system at:
- **Web Interface**: http://localhost:5000
- **API Documentation**: http://localhost:5000/api/info
- **Health Check**: http://localhost:5000/health

## 📊 Monitoring

### Check Container Status
```bash
# View running containers
docker ps

# Check container health
docker inspect f1-prediction | grep Health

# View resource usage
docker stats f1-prediction
```

### View Logs
```bash
# Real-time logs
docker-compose logs -f

# Last 100 lines
docker-compose logs --tail=100

# Specific service logs
docker-compose logs f1-prediction
```

## 🛠️ Troubleshooting

### Common Issues

**1. Port Already in Use**
```bash
# Check what's using port 5000
netstat -ano | findstr :5000

# Use different port in docker-compose.yml
ports:
  - "5001:5000"
```

**2. Container Won't Start**
```bash
# Check container logs
docker-compose logs f1-prediction

# Check if model files exist
docker-compose exec f1-prediction ls -la *.pkl
```

**3. Permission Issues**
```bash
# Rebuild with no cache
docker-compose build --no-cache

# Remove all containers and rebuild
docker-compose down
docker-compose up -d --build
```

## 🔄 Updates and Maintenance

### Update the Application
```bash
# Pull latest changes
git pull

# Rebuild and restart
docker-compose down
docker-compose up -d --build
```

### Backup Model Files
```bash
# Copy model files from container
docker cp f1-prediction_f1-prediction_1:/app/production_model.pkl ./backup/
docker cp f1-prediction_f1-prediction_1:/app/production_scaler.pkl ./backup/
```

### Scale the Application
```bash
# Run multiple instances
docker-compose up -d --scale f1-prediction=3
```

## 🌐 Production Deployment

### With Nginx Reverse Proxy
The `docker-compose.yml` includes an optional Nginx service:
```bash
# Enable Nginx (uncomment in docker-compose.yml)
docker-compose up -d nginx

# Access via http://localhost (port 80)
```

### With SSL/HTTPS
Add SSL certificates and modify Nginx configuration:
```bash
# Place certificates in ./ssl/
# Update nginx.conf for HTTPS
```

## 📈 Performance Optimization

### Resource Limits
Modify `docker-compose.yml` to set resource limits:
```yaml
services:
  f1-prediction:
    deploy:
      resources:
        limits:
          memory: 1G
          cpus: '0.5'
        reservations:
          memory: 512M
          cpus: '0.25'
```

### Health Checks
The container includes automatic health checks:
```yaml
healthcheck:
  test: ["CMD", "curl", "-f", "http://localhost:5000/health"]
  interval: 30s
  timeout: 10s
  retries: 3
```

## 🎯 Next Steps

1. **Deploy**: `docker-compose up -d`
2. **Test**: Open http://localhost:5000
3. **Monitor**: `docker-compose logs -f`
4. **Scale**: Add load balancer for production
5. **Secure**: Add SSL certificates and security headers