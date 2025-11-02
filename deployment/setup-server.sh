#!/bin/bash

# Server Setup Script for Rifle Posture MLOps
# Run this once on a new server to set everything up

set -e

echo "========================================================================"
echo "🔧 Setting up server for Rifle Posture MLOps"
echo "========================================================================"

# Update system
echo "📦 Updating system packages..."
sudo apt-get update
sudo apt-get upgrade -y

# Install Python and dependencies
echo "🐍 Installing Python and dependencies..."
sudo apt-get install -y python3.11 python3.11-venv python3-pip git curl nginx

# Create mlops user
echo "👤 Creating mlops user..."
if ! id -u mlops > /dev/null 2>&1; then
    sudo useradd -m -s /bin/bash mlops
    echo "mlops ALL=(ALL) NOPASSWD: /bin/systemctl restart posture-api, /bin/systemctl restart mlflow, /bin/systemctl reload posture-api, /bin/systemctl status posture-api, /bin/systemctl status mlflow" | sudo tee /etc/sudoers.d/mlops
fi

# Create project directory
echo "📁 Creating project directory..."
sudo mkdir -p /opt/rifle-posture-mlops
sudo chown -R mlops:mlops /opt/rifle-posture-mlops

# Clone repository
echo "📥 Cloning repository..."
cd /opt/rifle-posture-mlops
if [ ! -d ".git" ]; then
    sudo -u mlops git clone https://github.com/yourusername/rifle-posture-mlops.git .
fi

# Create virtual environment
echo "🐍 Creating virtual environment..."
sudo -u mlops python3.11 -m venv venv
sudo -u mlops ./venv/bin/pip install --upgrade pip

# Install dependencies
echo "📦 Installing Python packages..."
sudo -u mlops ./venv/bin/pip install -r requirements.txt

# Create directories
echo "📁 Creating necessary directories..."
sudo -u mlops mkdir -p logs mlruns models configs

# Install systemd services
echo "⚙️ Installing systemd services..."
sudo cp deployment/systemd/mlflow.service /etc/systemd/system/
sudo cp deployment/systemd/posture-api.service /etc/systemd/system/

# Reload systemd
sudo systemctl daemon-reload

# Enable and start services
echo "🚀 Starting services..."
sudo systemctl enable mlflow posture-api
sudo systemctl start mlflow
sleep 5
sudo systemctl start posture-api

# Configure nginx (optional)
echo "🌐 Configuring nginx..."
sudo tee /etc/nginx/sites-available/rifle-posture <<EOF
server {
    listen 80;
    server_name _;

    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
    }

    location /mlflow {
        proxy_pass http://localhost:5000;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
    }
}
EOF

sudo ln -sf /etc/nginx/sites-available/rifle-posture /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl restart nginx

# Setup firewall
echo "🔥 Configuring firewall..."
sudo ufw allow 22/tcp
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp
sudo ufw allow 8000/tcp
sudo ufw allow 5000/tcp
echo "y" | sudo ufw enable

# Check service status
echo ""
echo "========================================================================"
echo "✅ Server setup complete!"
echo "========================================================================"
echo ""
echo "Service Status:"
sudo systemctl status mlflow --no-pager | head -n 5
sudo systemctl status posture-api --no-pager | head -n 5
echo ""
echo "Access your services:"
echo "  • API:    http://$(hostname -I | awk '{print $1}'):8000"
echo "  • MLflow: http://$(hostname -I | awk '{print $1}'):5000"
echo "========================================================================"