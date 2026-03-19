# 🧪 **Run Tests**

Execute all tests to verify the system is working correctly.

## 🚀 **Usage**

```bash
# Run all tests
python run_tests.py

# Run specific test suite
python -m pytest tests/test_integration.py
python -m pytest tests/test_comprehensive.py
python -m pytest tests/test_final_validation.py
```

## 📊 **Test Coverage**

- ✅ Integration Tests (5/5 passing)
- ✅ Comprehensive Tests (4/4 passing)
- ✅ Final Validation Tests (4/4 passing)
- ✅ Total: 13/13 tests passing

## 🎯 **What Tests Verify**

- Component imports
- ML pipeline functionality
- API health checks
- Data preprocessing
- Feature engineering
- Error handling
- Prediction consistency
- Performance benchmarks

## 🔧 **Troubleshooting**

**Tests failing?** Check:
- All dependencies installed
- Model files exist (run train_model.py)
- Environment variables set

**Import errors?** Ensure Python path includes src/ directory
