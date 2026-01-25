#!/usr/bin/env python3
"""
Quick Docker Deployment Script for F1 Prediction System
Simple alternative to docker-compose for immediate deployment
"""

import subprocess
import sys
import time
import os

def run_command(cmd, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"Error: {e.stderr}")
        return False

def check_docker():
    """Check if Docker is running"""
    print("🐳 Checking Docker...")
    try:
        subprocess.run(["docker", "--version"], check=True, capture_output=True)
        subprocess.run(["docker", "ps"], check=True, capture_output=True)
        print("✅ Docker is running")
        return True
    except subprocess.CalledProcessError:
        print("❌ Docker is not running. Please start Docker Desktop.")
        return False

def build_image():
    """Build Docker image"""
    return run_command(
        "docker build -t f1-prediction:latest .",
        "Building Docker image"
    )

def run_container():
    """Run Docker container"""
    # Stop existing container if running
    subprocess.run(["docker", "stop", "f1-prediction"], capture_output=True)
    subprocess.run(["docker", "rm", "f1-prediction"], capture_output=True)
    
    # Run new container
    cmd = """docker run -d \
        --name f1-prediction \
        -p 5000:5000 \
        -e FLASK_ENV=production \
        -e SECRET_KEY=f1-prediction-secret-2024 \
        f1-prediction:latest"""
    
    return run_command(cmd, "Starting F1 Prediction container")

def check_health():
    """Check if the application is healthy"""
    print("🔍 Checking application health...")
    
    for i in range(30):  # Wait up to 30 seconds
        try:
            import requests
            response = requests.get("http://localhost:5000/health", timeout=5)
            if response.status_code == 200:
                print("✅ Application is healthy and ready!")
                return True
        except:
            pass
        
        print(f"⏳ Waiting for application to start... ({i+1}/30)")
        time.sleep(1)
    
    print("⚠️ Application may not be fully ready yet. Check logs with: docker logs f1-prediction")
    return False

def show_info():
    """Show deployment information"""
    print("\n" + "="*60)
    print("🎉 F1 PREDICTION SYSTEM DEPLOYED!")
    print("="*60)
    print("🌐 Web Interface: http://localhost:5000")
    print("📊 API Documentation: http://localhost:5000/api/info")
    print("❤️ Health Check: http://localhost:5000/health")
    print("\n📋 Useful Commands:")
    print("• View logs: docker logs f1-prediction")
    print("• Stop container: docker stop f1-prediction")
    print("• Remove container: docker rm f1-prediction")
    print("• View running containers: docker ps")
    print("="*60)

def main():
    """Main deployment function"""
    print("🚀 F1 Prediction System - Quick Docker Deployment")
    print("="*60)
    
    # Check prerequisites
    if not check_docker():
        sys.exit(1)
    
    # Build and deploy
    steps = [
        ("Docker image build", build_image),
        ("Container deployment", run_container),
    ]
    
    for step_name, step_func in steps:
        if not step_func():
            print(f"\n❌ Deployment failed at: {step_name}")
            sys.exit(1)
    
    # Check health (optional)
    check_health()
    
    # Show information
    show_info()

if __name__ == "__main__":
    main()