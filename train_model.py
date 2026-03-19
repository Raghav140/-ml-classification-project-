# 🏋️ **Model Training Script**

This script trains the loan approval model and saves it for production use.

## 🚀 **Usage**

```bash
python train_model.py
```

## 📋 **Requirements**

- Ensure you have training data in `data/` directory
- Install requirements: `pip install -r requirements.txt`

## 📊 **Output**

- Trained model saved to `models/best_model.pkl`
- Model metadata saved to `models/best_model_metadata.pkl`
- Preprocessing objects saved to `models/`

## 🎯 **Features**

- Data preprocessing and feature engineering
- Model training with cross-validation
- Performance evaluation
- Model persistence for production
