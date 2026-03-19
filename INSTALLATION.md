# 🔧 **Installation Guide**

Detailed installation instructions for different environments.

## 📋 **System Requirements**

- Python 3.8+ (recommended 3.10)
- 4GB+ RAM
- 2GB+ disk space
- Git

## 🐍 **Python Installation**

### **Option 1: pip (Recommended)**
```bash
# Create virtual environment
python -m venv loan_env

# Activate
# Windows:
loan_env\Scripts\activate
# Mac/Linux:
source loan_env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### **Option 2: conda**
```bash
# Create environment
conda create -n loan_env python=3.10

# Activate
conda activate loan_env

# Install dependencies
pip install -r requirements.txt
```

### **Option 3: Docker**
```bash
# Pull and run
docker-compose up
```

## 📦 **Dependencies**

### **Core Libraries**
- fastapi - API framework
- streamlit - Frontend dashboard
- pandas - Data processing
- scikit-learn - Machine learning
- numpy - Numerical computing
- pydantic - Data validation

### **Development Tools**
- pytest - Testing framework
- uvicorn - ASGI server
- python-multipart - File uploads
- python-dotenv - Environment variables

## 🔧 **Post-Installation Setup**

### **1. Environment Variables**
```bash
cp .env.example .env
# Edit .env with your settings
```

### **2. Train Model**
```bash
python train_model.py
```

### **3. Generate Sample Data (Optional)**
```bash
python generate_sample_data.py
```

### **4. Run Tests**
```bash
python run_tests.py
```

## 🚀 **Verify Installation**

```bash
# Start API server
python -m uvicorn api.production_app:app --reload

# Start frontend (new terminal)
python -m streamlit run frontend/ultra_modern_dashboard.py

# Run tests
python run_tests.py
```

## 🔍 **Troubleshooting**

### **Common Issues**

**Import Error: No module named 'src'**
```bash
# Add src to Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
```

**Port already in use**
```bash
# Kill process on port
# Windows:
netstat -ano | findstr :8000
taskkill /PID <PID> /F
# Mac/Linux:
lsof -ti:8000 | xargs kill -9
```

**Permission denied**
```bash
# Use sudo or fix permissions
chmod +x scripts/*.sh
```

### **Platform-Specific**

**Windows:**
- Use PowerShell or Git Bash
- Install Visual Studio Build Tools for some packages

**Mac:**
- Install Xcode Command Line Tools
- Use Homebrew for Python management

**Linux:**
- Install build-essential
- Update package manager first

## 📞 **Need Help?**

Check the troubleshooting section in README.md or create an issue on GitHub.
