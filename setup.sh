#!/bin/bash

# Production RAG System - Setup Script
# Run with: bash setup.sh

set -e  # Exit on error

echo "============================================================"
echo "🚀 Production RAG System - Setup"
echo "============================================================"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check Python version
echo "Checking Python version..."
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
REQUIRED_VERSION="3.10"

if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" != "$REQUIRED_VERSION" ]; then
    echo -e "${RED}❌ Python 3.10+ is required. Found: $PYTHON_VERSION${NC}"
    exit 1
fi
echo -e "${GREEN}✅ Python version: $PYTHON_VERSION${NC}"
echo ""

# Check Docker
echo "Checking Docker..."
if ! command -v docker &> /dev/null; then
    echo -e "${YELLOW}⚠️  Docker not found. You'll need Docker to run Qdrant.${NC}"
    echo "   Install from: https://docs.docker.com/get-docker/"
    DOCKER_AVAILABLE=false
else
    echo -e "${GREEN}✅ Docker is available${NC}"
    DOCKER_AVAILABLE=true
fi
echo ""

# Create virtual environment
echo "Creating virtual environment..."
if [ -d "venv" ]; then
    echo -e "${YELLOW}⚠️  Virtual environment already exists. Skipping...${NC}"
else
    python3 -m venv venv
    echo -e "${GREEN}✅ Virtual environment created${NC}"
fi
echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate
echo -e "${GREEN}✅ Virtual environment activated${NC}"
echo ""

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip > /dev/null 2>&1
echo -e "${GREEN}✅ Pip upgraded${NC}"
echo ""

# Install dependencies
echo "Installing dependencies..."
echo "This may take a few minutes..."
pip install -r requirements.txt > /dev/null 2>&1
echo -e "${GREEN}✅ Dependencies installed${NC}"
echo ""

# Create .env file if it doesn't exist
echo "Setting up configuration..."
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo -e "${GREEN}✅ Created .env file${NC}"
    echo -e "${YELLOW}⚠️  Please edit .env and add your API keys${NC}"
else
    echo -e "${YELLOW}⚠️  .env file already exists. Skipping...${NC}"
fi
echo ""

# Create data directories
echo "Creating data directories..."
mkdir -p data/raw data/processed data/embeddings
echo -e "${GREEN}✅ Data directories created${NC}"
echo ""

# Start Qdrant if Docker is available
if [ "$DOCKER_AVAILABLE" = true ]; then
    echo "Starting Qdrant vector database..."
    
    # Check if Qdrant is already running
    if docker ps | grep -q qdrant; then
        echo -e "${YELLOW}⚠️  Qdrant is already running${NC}"
    else
        docker run -d -p 6333:6333 --name qdrant qdrant/qdrant > /dev/null 2>&1
        
        # Wait for Qdrant to start
        echo "Waiting for Qdrant to start..."
        sleep 3
        
        if curl -s http://localhost:6333 > /dev/null 2>&1; then
            echo -e "${GREEN}✅ Qdrant is running on port 6333${NC}"
        else
            echo -e "${RED}❌ Failed to start Qdrant${NC}"
        fi
    fi
    echo ""
fi

# Run configuration test
echo "Testing configuration..."
python3 -c "from config import get_settings; get_settings(); print('✅ Configuration valid')" 2>&1 | grep -E "✅|❌"
echo ""

echo "============================================================"
echo "🎉 Setup Complete!"
echo "============================================================"
echo ""
echo "Next steps:"
echo ""
echo "1. Edit .env file and add your API keys:"
echo "   ${YELLOW}nano .env${NC}"
echo ""
echo "2. Run the example:"
echo "   ${GREEN}python example.py${NC}"
echo ""
echo "3. Or launch the dashboard:"
echo "   ${GREEN}streamlit run dashboard.py${NC}"
echo ""
echo "4. Read the documentation:"
echo "   - QUICKSTART.md for quick guide"
echo "   - README.md for full documentation"
echo ""

if [ ! -f ".env" ] || ! grep -q "sk-" .env; then
    echo -e "${YELLOW}⚠️  Remember to add your OpenAI API key to .env before running!${NC}"
    echo ""
fi

echo "Happy building! 🚀"
