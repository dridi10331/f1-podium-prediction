"""
Production Configuration for F1 Prediction System
Environment-specific settings and deployment configurations
"""

import os
from datetime import timedelta

class Config:
    """Base configuration"""
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'f1-prediction-secret-key-change-in-production'
    
    # Model settings
    MODEL_PATH = 'production_model.pkl'
    SCALER_PATH = 'production_scaler.pkl'
    ENCODER_PATH = 'circuit_encoder.pkl'
    
    # API settings
    MAX_BATCH_SIZE = 100
    REQUEST_TIMEOUT = 30  # seconds
    
    # Logging
    LOG_LEVEL = 'INFO'
    LOG_FILE = 'f1_api.log'
    
    # Rate limiting (requests per minute)
    RATE_LIMIT = 60
    
    # Health check settings
    HEALTH_CHECK_INTERVAL = 30  # seconds

class DevelopmentConfig(Config):
    """Development configuration"""
    DEBUG = True
    LOG_LEVEL = 'DEBUG'

class ProductionConfig(Config):
    """Production configuration"""
    DEBUG = False
    
    # Security settings
    SESSION_COOKIE_SECURE = True
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'
    
    # Performance settings
    SEND_FILE_MAX_AGE_DEFAULT = timedelta(hours=1)
    
    # Stricter rate limiting in production
    RATE_LIMIT = 30

class TestingConfig(Config):
    """Testing configuration"""
    TESTING = True
    DEBUG = True

# Configuration mapping
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}