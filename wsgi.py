"""
WSGI entry point for production deployment
Use with Gunicorn: gunicorn --bind 0.0.0.0:5000 wsgi:app
"""

import os
from production_app import app
from production_config import config

# Set configuration based on environment
config_name = os.environ.get('FLASK_ENV', 'production')
app.config.from_object(config[config_name])

if __name__ == "__main__":
    app.run()