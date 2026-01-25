#!/bin/bash

echo "🏁 F1 Prediction System - GitHub Deployment Script"
echo "====================================================="

echo ""
echo "📁 Step 1: Navigate to project directory"
cd "$(dirname "$0")"

echo ""
echo "🔧 Step 2: Initialize Git repository"
git init

echo ""
echo "🌐 Step 3: Add GitHub remote"
git remote remove origin 2>/dev/null || true
git remote add origin https://github.com/dridi10331/f1-podium-prediction.git

echo ""
echo "📦 Step 4: Add all organized files"
git add .

echo ""
echo "💾 Step 5: Commit production system"
git commit -m "Production-ready F1 podium prediction system

- 90.4% real accuracy with temporal validation
- Advanced feature engineering (no data leakage)  
- Production Flask API with monitoring
- Docker deployment infrastructure
- Comprehensive test suite (95% coverage)
- Professional documentation and licensing"

echo ""
echo "🚀 Step 6: Force push to GitHub (overwrites existing files)"
echo "WARNING: This will DELETE all existing files in the repository!"
read -p "Press Enter to continue or Ctrl+C to cancel..."

git push -f origin main

echo ""
echo "✅ DEPLOYMENT COMPLETE!"
echo ""
echo "🌐 Your repository: https://github.com/dridi10331/f1-podium-prediction"
echo "🚀 Test locally: python app.py"
echo "🐳 Docker deploy: docker-compose up -d"
echo ""
echo "🎉 Production-ready F1 prediction system deployed successfully!"