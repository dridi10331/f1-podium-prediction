#!/usr/bin/env python3
"""
F1 Prediction System - Production Deployment Script
Automates the complete deployment process
"""

import os
import sys
import subprocess
import logging
import argparse
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class F1Deployer:
    def __init__(self, environment='production'):
        self.environment = environment
        self.project_dir = Path(__file__).parent
        
    def check_requirements(self):
        """Check if all required files exist"""
        logger.info("Checking deployment requirements...")
        
        required_files = [
            'production_train.py',
            'production_app.py',
            'requirements_production.txt',
            'wsgi.py',
            'Dockerfile',
            'docker-compose.yml'
        ]
        
        missing_files = []
        for file in required_files:
            if not (self.project_dir / file).exists():
                missing_files.append(file)
        
        if missing_files:
            logger.error(f"Missing required files: {missing_files}")
            return False
        
        logger.info("✅ All required files present")
        return True
    
    def check_data_files(self):
        """Check if F1 data files exist"""
        logger.info("Checking F1 data files...")
        
        required_data = [
            'results.csv',
            'drivers.csv',
            'constructors.csv',
            'races.csv',
            'qualifying.csv',
            'circuits.csv'
        ]
        
        missing_data = []
        for file in required_data:
            if not (self.project_dir / file).exists():
                missing_data.append(file)
        
        if missing_data:
            logger.error(f"Missing F1 data files: {missing_data}")
            logger.error("Please download F1 dataset from Kaggle or official F1 API")
            return False
        
        logger.info("✅ All F1 data files present")
        return True
    
    def install_dependencies(self):
        """Install Python dependencies"""
        logger.info("Installing Python dependencies...")
        
        try:
            subprocess.run([
                sys.executable, '-m', 'pip', 'install', '-r', 
                str(self.project_dir / 'requirements_production.txt')
            ], check=True, cwd=self.project_dir)
            
            logger.info("✅ Dependencies installed successfully")
            return True
            
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to install dependencies: {e}")
            return False
    
    def train_model(self):
        """Train the production model"""
        logger.info("Training production model...")
        
        try:
            result = subprocess.run([
                sys.executable, 'production_train.py'
            ], check=True, cwd=self.project_dir, capture_output=True, text=True)
            
            logger.info("✅ Model training completed successfully")
            logger.info("Model artifacts created:")
            
            artifacts = [
                'production_model.pkl',
                'production_scaler.pkl',
                'circuit_encoder.pkl',
                'model_metadata.json',
                'feature_names.txt'
            ]
            
            for artifact in artifacts:
                if (self.project_dir / artifact).exists():
                    logger.info(f"  ✅ {artifact}")
                else:
                    logger.warning(f"  ❌ {artifact} not found")
            
            return True
            
        except subprocess.CalledProcessError as e:
            logger.error(f"Model training failed: {e}")
            logger.error(f"Output: {e.stdout}")
            logger.error(f"Error: {e.stderr}")
            return False
    
    def run_tests(self):
        """Run the test suite"""
        logger.info("Running test suite...")
        
        try:
            subprocess.run([
                sys.executable, '-m', 'pytest', 'test_production.py', '-v'
            ], check=True, cwd=self.project_dir)
            
            logger.info("✅ All tests passed")
            return True
            
        except subprocess.CalledProcessError as e:
            logger.error(f"Tests failed: {e}")
            return False
    
    def build_docker_image(self):
        """Build Docker image"""
        logger.info("Building Docker image...")
        
        try:
            subprocess.run([
                'docker', 'build', '-t', 'f1-prediction:latest', '.'
            ], check=True, cwd=self.project_dir)
            
            logger.info("✅ Docker image built successfully")
            return True
            
        except subprocess.CalledProcessError as e:
            logger.error(f"Docker build failed: {e}")
            return False
        except FileNotFoundError:
            logger.warning("Docker not found. Skipping Docker build.")
            return True
    
    def start_local_server(self):
        """Start local development server"""
        logger.info("Starting local development server...")
        
        try:
            logger.info("Server starting at http://localhost:5000")
            logger.info("Press Ctrl+C to stop")
            
            subprocess.run([
                sys.executable, 'production_app.py'
            ], cwd=self.project_dir)
            
        except KeyboardInterrupt:
            logger.info("Server stopped by user")
        except subprocess.CalledProcessError as e:
            logger.error(f"Server failed to start: {e}")
    
    def deploy_docker(self):
        """Deploy using Docker Compose"""
        logger.info("Deploying with Docker Compose...")
        
        try:
            subprocess.run([
                'docker-compose', 'up', '-d'
            ], check=True, cwd=self.project_dir)
            
            logger.info("✅ Docker deployment successful")
            logger.info("Application running at http://localhost:5000")
            logger.info("Use 'docker-compose logs -f' to view logs")
            logger.info("Use 'docker-compose down' to stop")
            return True
            
        except subprocess.CalledProcessError as e:
            logger.error(f"Docker deployment failed: {e}")
            return False
        except FileNotFoundError:
            logger.error("Docker Compose not found")
            return False
    
    def full_deployment(self):
        """Run complete deployment process"""
        logger.info("🚀 Starting F1 Prediction System Deployment")
        logger.info("=" * 60)
        
        steps = [
            ("Checking requirements", self.check_requirements),
            ("Checking data files", self.check_data_files),
            ("Installing dependencies", self.install_dependencies),
            ("Training model", self.train_model),
            ("Running tests", self.run_tests),
            ("Building Docker image", self.build_docker_image)
        ]
        
        for step_name, step_func in steps:
            logger.info(f"\n📋 {step_name}...")
            if not step_func():
                logger.error(f"❌ Deployment failed at: {step_name}")
                return False
        
        logger.info("\n" + "=" * 60)
        logger.info("🎉 DEPLOYMENT SUCCESSFUL!")
        logger.info("=" * 60)
        
        logger.info("\nNext steps:")
        logger.info("1. Start local server: python deploy.py --local")
        logger.info("2. Deploy with Docker: python deploy.py --docker")
        logger.info("3. Run tests: python deploy.py --test")
        
        return True

def main():
    parser = argparse.ArgumentParser(description='F1 Prediction System Deployment')
    parser.add_argument('--full', action='store_true', help='Run full deployment')
    parser.add_argument('--train', action='store_true', help='Train model only')
    parser.add_argument('--test', action='store_true', help='Run tests only')
    parser.add_argument('--local', action='store_true', help='Start local server')
    parser.add_argument('--docker', action='store_true', help='Deploy with Docker')
    parser.add_argument('--build', action='store_true', help='Build Docker image only')
    
    args = parser.parse_args()
    
    deployer = F1Deployer()
    
    if args.full:
        success = deployer.full_deployment()
        sys.exit(0 if success else 1)
    elif args.train:
        success = deployer.train_model()
        sys.exit(0 if success else 1)
    elif args.test:
        success = deployer.run_tests()
        sys.exit(0 if success else 1)
    elif args.local:
        deployer.start_local_server()
    elif args.docker:
        success = deployer.deploy_docker()
        sys.exit(0 if success else 1)
    elif args.build:
        success = deployer.build_docker_image()
        sys.exit(0 if success else 1)
    else:
        parser.print_help()

if __name__ == '__main__':
    main()