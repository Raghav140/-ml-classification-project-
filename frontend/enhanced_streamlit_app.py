"""
🏦 Enhanced Streamlit Frontend for Loan Approval Predictor
Professional, feature-rich UI with advanced analytics and beautiful design
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
import requests
import json
import time
from datetime import datetime, timedelta
import sys
import os
from typing import Dict, List, Tuple, Any
import base64
from io import BytesIO

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# Import enhanced modules
try:
    from predict import LoanPredictor
    from business_rules_engine import BusinessRulesEngine
    from model_evaluation import ModelEvaluator
    from realistic_data_generator import RealisticDataGenerator
except ImportError as e:
    st.warning(f"⚠️ Some modules not available: {e}")

# Import SHAP explainability components
try:
    from components.shap_explainability import (
        SHAPStreamlitComponents, 
        render_shap_explainability,
        render_mini_shap_explanation
    )
    SHAP_AVAILABLE = True
except ImportError as e:
    st.warning(f"⚠️ SHAP explainability not available: {e}")
    SHAP_AVAILABLE = False

# Import professional dashboard
try:
    from professional_dashboard import ProfessionalLoanDashboard
    PROFESSIONAL_DASHBOARD_AVAILABLE = True
except ImportError as e:
    st.warning(f"⚠️ Professional dashboard not available: {e}")
    PROFESSIONAL_DASHBOARD_AVAILABLE = False

# Enhanced page configuration
st.set_page_config(
    page_title="Loan Approval Predictor - Enterprise Edition",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': None,
        'Report a bug': None,
        'About': """
        ## Loan Approval Predictor - Enterprise Edition
        **Version**: 2.0.0
        **Advanced ML-Powered Loan Decision System**
        
        Features:
        - 🤖 Multiple ML algorithms
        - 🏦 Banking industry business rules
        - 📊 Advanced analytics and visualizations
        - 🧪 Real-time risk assessment
        - 📈 Model explainability
        """
    }
)

# Enhanced custom CSS with modern design
def set_enhanced_css():
    """Apply enhanced custom CSS styling"""
    st.markdown("""
    <style>
        /* Import modern fonts */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
        
        /* Global styles */
        .stApp {
            font-family: 'Inter', sans-serif;
        }
        
        /* Header styles */
        .main-header {
            font-size: 3.5rem;
            font-weight: 800;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-bottom: 0.5rem;
            animation: gradientShift 3s ease infinite;
        }
        
        @keyframes gradientShift {
            0%, 100% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
        }
        
        .sub-header {
            font-size: 1.3rem;
            color: #64748b;
            text-align: center;
            margin-bottom: 2rem;
            font-weight: 400;
        }
        
        /* Card styles */
        .metric-card {
            background: white;
            padding: 2rem;
            border-radius: 16px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
            border-left: 5px solid #667eea;
            margin: 1rem 0;
            transition: all 0.3s ease;
            position: relative;
            overflow: hidden;
        }
        
        .metric-card::before {
            content: '';
            position: absolute;
            top: 0;
            left: -100%;
            width: 100%;
            height: 100%;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
            transition: left 0.5s;
        }
        
        .metric-card:hover::before {
            left: 100%;
        }
        
        .metric-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.15);
        }
        
        .success-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 2.5rem;
            border-radius: 20px;
            text-align: center;
            box-shadow: 0 15px 35px rgba(102, 126, 234, 0.3);
            position: relative;
            overflow: hidden;
        }
        
        .success-card::after {
            content: '✅';
            position: absolute;
            top: -20px;
            right: -20px;
            font-size: 100px;
            opacity: 0.1;
        }
        
        .error-card {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            padding: 2.5rem;
            border-radius: 20px;
            text-align: center;
            box-shadow: 0 15px 35px rgba(245, 87, 108, 0.3);
            position: relative;
            overflow: hidden;
        }
        
        .error-card::after {
            content: '❌';
            position: absolute;
            top: -20px;
            right: -20px;
            font-size: 100px;
            opacity: 0.1;
        }
        
        .warning-card {
            background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
            color: white;
            padding: 2rem;
            border-radius: 16px;
            text-align: center;
            box-shadow: 0 10px 25px rgba(250, 112, 154, 0.3);
        }
        
        .info-card {
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
            color: white;
            padding: 2rem;
            border-radius: 16px;
            margin: 1rem 0;
            position: relative;
            overflow: hidden;
        }
        
        .info-card::after {
            content: 'ℹ️';
            position: absolute;
            top: 10px;
            right: 15px;
            font-size: 24px;
            opacity: 0.7;
        }
        
        /* Button styles */
        .stButton > button {
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 0.75rem 2.5rem;
            font-weight: 600;
            border-radius: 12px;
            transition: all 0.3s ease;
            font-size: 1rem;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
        }
        
        .stButton > button:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
        }
        
        .stButton > button:active {
            transform: translateY(-1px);
        }
        
        /* Input field styles */
        .stSelectbox > div > div > select,
        .stSlider > div > div > div > div,
        .stNumberInput > div > div > input,
        .stTextInput > div > div > input {
            border-radius: 10px;
            border: 2px solid #e2e8f0;
            transition: all 0.3s ease;
        }
        
        .stSelectbox > div > div > select:focus,
        .stSlider > div > div > div > div:focus,
        .stNumberInput > div > div > input:focus,
        .stTextInput > div > div > input:focus {
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        }
        
        /* Sidebar styles */
        .css-1d391kg {
            background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
        }
        
        .sidebar-content {
            padding: 2rem 1rem;
        }
        
        /* Tab styles */
        .stTabs [data-baseweb="tab-list"] {
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            border-radius: 12px;
            padding: 0.5rem;
        }
        
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 0.5rem 1rem;
            font-weight: 500;
        }
        
        /* Progress bar styles */
        .stProgress > div > div > div > div {
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        }
        
        /* Expander styles */
        .streamlit-expanderHeader {
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            border-radius: 8px;
            color: white;
            font-weight: 600;
        }
        
        /* Dataframe styles */
        .stDataFrame {
            border-radius: 12px;
            overflow: hidden;
        }
        
        /* Chart container */
        .chart-container {
            background: white;
            padding: 2rem;
            border-radius: 16px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
            margin: 1rem 0;
        }
        
        /* Loading animation */
        .loading-spinner {
            display: flex;
            justify-content: center;
            align-items: center;
            height: 100px;
        }
        
        .loading-spinner::after {
            content: '';
            width: 40px;
            height: 40px;
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        /* Responsive design */
        @media (max-width: 768px) {
            .main-header {
                font-size: 2.5rem;
            }
            
            .metric-card {
                padding: 1.5rem;
            }
        }
    </style>
    """, unsafe_allow_html=True)

# Initialize enhanced session state
def init_session_state():
    """Initialize enhanced session state variables"""
    if 'predictor' not in st.session_state:
        st.session_state.predictor = None
    if 'business_rules' not in st.session_state:
        st.session_state.business_rules = None
    if 'prediction_history' not in st.session_state:
        st.session_state.prediction_history = []
    if 'current_applicant' not in st.session_state:
        st.session_state.current_applicant = {}
    if 'analytics_data' not in st.session_state:
        st.session_state.analytics_data = {}
    if 'model_performance' not in st.session_state:
        st.session_state.model_performance = {}
    if 'shap_components' not in st.session_state:
        st.session_state.shap_components = None
    if 'page_views' not in st.session_state:
        st.session_state.page_views = 0
    if 'last_prediction_time' not in st.session_state:
        st.session_state.last_prediction_time = None

# Load models with enhanced error handling
@st.cache_resource(show_spinner="🤖 Loading ML models...")
def load_enhanced_models():
    """Load enhanced prediction models"""
    models = {}
    
    try:
        # Load main predictor
        predictor = LoanPredictor()
        predictor.load_model_and_components()
        models['predictor'] = predictor
    except Exception as e:
        st.warning(f"⚠️ Main predictor not available: {e}")
    
    try:
        # Load business rules engine
        models['business_rules'] = BusinessRulesEngine()
    except Exception as e:
        st.warning(f"⚠️ Business rules engine not available: {e}")
    
    try:
        # Load model evaluator
        models['evaluator'] = ModelEvaluator()
    except Exception as e:
        st.warning(f"⚠️ Model evaluator not available: {e}")
    
    try:
        # Load data generator
        models['data_generator'] = RealisticDataGenerator(1000)
    except Exception as e:
        st.warning(f"⚠️ Data generator not available: {e}")
    
    return models

# Enhanced input form with validation
def create_enhanced_input_form():
    """Create enhanced input form with validation"""
    st.markdown("### 📝 Applicant Information")
    st.markdown("Fill in the applicant details to get a loan approval prediction.")
    
    # Create columns for better layout
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Personal Information
        st.markdown("#### 👤 Personal Information")
        gender = st.selectbox(
            "Gender",
            options=["Male", "Female"],
            index=0,
            help="Select the applicant's gender"
        )
        
        married = st.selectbox(
            "Marital Status",
            options=["Yes", "No"],
            index=0,
            help="Select the applicant's marital status"
        )
        
        dependents = st.selectbox(
            "Number of Dependents",
            options=["0", "1", "2", "3+"],
            index=0,
            help="Number of people financially dependent on the applicant"
        )
        
        education = st.selectbox(
            "Education Level",
            options=["Graduate", "Not Graduate"],
            index=0,
            help="Highest education level completed"
        )
    
    with col2:
        # Financial Information
        st.markdown("#### 💰 Financial Information")
        applicant_income = st.number_input(
            "Applicant Monthly Income ($)",
            min_value=0,
            max_value=100000,
            value=5000,
            step=100,
            help="Monthly income of the primary applicant"
        )
        
        coapplicant_income = st.number_input(
            "Coapplicant Monthly Income ($)",
            min_value=0,
            max_value=100000,
            value=2000,
            step=100,
            help="Monthly income of the coapplicant (if any)"
        )
        
        loan_amount = st.number_input(
            "Loan Amount ($)",
            min_value=1000,
            max_value=1000000,
            value=200000,
            step=1000,
            help="Total loan amount requested"
        )
        
        loan_term = st.selectbox(
            "Loan Term (months)",
            options=[60, 120, 180, 240, 300, 360],
            index=5,
            help="Duration of the loan in months"
        )
    
    with col3:
        # Additional Information
        st.markdown("#### 🏠 Additional Information")
        self_employed = st.selectbox(
            "Self Employed",
            options=["No", "Yes"],
            index=0,
            help="Is the applicant self-employed?"
        )
        
        credit_history = st.selectbox(
            "Credit History",
            options=[1, 0],
            index=0,
            format_func=lambda x: "Good" if x == 1 else "Poor",
            help="Does the applicant have a good credit history?"
        )
        
        property_area = st.selectbox(
            "Property Area",
            options=["Urban", "Semiurban", "Rural"],
            index=0,
            help="Location of the property"
        )
    
    # Calculate financial metrics
    total_income = applicant_income + coapplicant_income
    monthly_payment = calculate_monthly_payment(loan_amount, loan_term)
    dti_ratio = monthly_payment / total_income if total_income > 0 else 1.0
    lti_ratio = loan_amount / (total_income * 12) if total_income > 0 else 10.0
    
    # Display financial metrics
    st.markdown("#### 📊 Financial Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Total Monthly Income",
            f"${total_income:,.0f}",
            delta=None,
            help="Combined monthly income of applicant and coapplicant"
        )
    
    with col2:
        st.metric(
            "Estimated Monthly Payment",
            f"${monthly_payment:,.0f}",
            delta=None,
            help="Estimated monthly loan payment"
        )
    
    with col3:
        dti_color = "normal" if dti_ratio < 0.43 else "inverse"
        st.metric(
            "DTI Ratio",
            f"{dti_ratio:.1%}",
            delta=None,
            delta_color=dti_color,
            help="Debt-to-Income ratio (lower is better)"
        )
    
    with col4:
        lti_color = "normal" if lti_ratio < 2.5 else "inverse"
        st.metric(
            "LTI Ratio",
            f"{lti_ratio:.1f}x",
            delta=None,
            delta_color=lti_color,
            help="Loan-to-Income ratio (lower is better)"
        )
    
    # Validation warnings
    if dti_ratio > 0.43:
        st.warning("⚠️ High DTI ratio detected! This may affect loan approval chances.")
    
    if lti_ratio > 4.0:
        st.error("❌ Very high LTI ratio! Consider reducing loan amount or increasing income.")
    
    return {
        'Gender': gender,
        'Married': married,
        'Dependents': dependents,
        'Education': education,
        'Self_Employed': self_employed,
        'ApplicantIncome': applicant_income,
        'CoapplicantIncome': coapplicant_income,
        'LoanAmount': loan_amount,
        'Loan_Amount_Term': loan_term,
        'Credit_History': credit_history,
        'Property_Area': property_area,
        'total_income': total_income,
        'monthly_payment': monthly_payment,
        'dti_ratio': dti_ratio,
        'lti_ratio': lti_ratio
    }

def calculate_monthly_payment(loan_amount: float, loan_term: int) -> float:
    """Calculate estimated monthly payment"""
    annual_rate = 0.10  # 10% annual interest rate
    monthly_rate = annual_rate / 12
    
    if monthly_rate == 0:
        return loan_amount / loan_term
    
    monthly_payment = (loan_amount * monthly_rate * 
                      (1 + monthly_rate) ** loan_term) / ((1 + monthly_rate) ** loan_term - 1)
    
    return monthly_payment

# Enhanced prediction with business rules
def make_enhanced_prediction(applicant_data: Dict, models: Dict) -> Dict:
    """Make enhanced prediction with business rules integration"""
    result = {
        'prediction': None,
        'probability': None,
        'business_rules_result': None,
        'explanation': [],
        'risk_factors': [],
        'recommendations': [],
        'confidence': 0.0
    }
    
    # Business Rules Evaluation
    if 'business_rules' in models:
        try:
            business_result = models['business_rules'].evaluate_applicant(applicant_data)
            result['business_rules_result'] = business_result
            
            # Get detailed risk assessment
            risk_assessment = models['business_rules'].get_risk_assessment(applicant_data)
            
            # If business rules give a clear decision, use it
            if business_result.decision.value in ['auto_approve', 'auto_reject']:
                result['prediction'] = business_result.approved
                result['probability'] = 0.95 if business_result.approved else 0.05
                result['confidence'] = business_result.confidence
                result['explanation'] = [business_result.reason]
                result['risk_factors'] = identify_risk_factors(applicant_data)
                result['recommendations'] = generate_recommendations(applicant_data, result)
                result['risk_assessment'] = risk_assessment
                return result
        except Exception as e:
            st.error(f"❌ Business rules error: {e}")
    
    # ML Model Prediction
    if 'predictor' in models:
        try:
            # Convert to DataFrame
            df = pd.DataFrame([applicant_data])
            
            # Make prediction
            prediction = models['predictor'].predict_single(df)
            result['prediction'] = prediction['prediction'][0]
            result['probability'] = prediction['probability'][0]
            result['confidence'] = abs(result['probability'] - 0.5) * 2
            
            # Generate explanation
            result['explanation'] = generate_ml_explanation(applicant_data, result)
            result['risk_factors'] = identify_risk_factors(applicant_data)
            result['recommendations'] = generate_recommendations(applicant_data, result)
            
        except Exception as e:
            st.error(f"❌ ML prediction error: {e}")
    
    return result

def generate_ml_explanation(applicant_data: Dict, result: Dict) -> List[str]:
    """Generate explanation for ML prediction"""
    explanations = []
    
    if result['probability'] > 0.7:
        explanations.append("Strong approval indicators detected")
    elif result['probability'] > 0.5:
        explanations.append("Moderate approval likelihood")
    else:
        explanations.append("Low approval probability")
    
    # Add specific factors
    if applicant_data['Credit_History'] == 1:
        explanations.append("Good credit history supports approval")
    else:
        explanations.append("Poor credit history is a concern")
    
    if applicant_data['dti_ratio'] < 0.3:
        explanations.append("Healthy debt-to-income ratio")
    elif applicant_data['dti_ratio'] > 0.5:
        explanations.append("High debt-to-income ratio is concerning")
    
    return explanations

def identify_risk_factors(applicant_data: Dict) -> List[str]:
    """Identify risk factors for the applicant"""
    risk_factors = []
    
    if applicant_data['Credit_History'] == 0:
        risk_factors.append("Poor credit history")
    
    if applicant_data['dti_ratio'] > 0.43:
        risk_factors.append("High debt-to-income ratio")
    
    if applicant_data['lti_ratio'] > 4.0:
        risk_factors.append("Very high loan-to-income ratio")
    
    if applicant_data['Self_Employed'] == "Yes":
        risk_factors.append("Self-employment income variability")
    
    if applicant_data['Education'] == "Not Graduate":
        risk_factors.append("Lower education level")
    
    if applicant_data['total_income'] < 3000:
        risk_factors.append("Low total income")
    
    return risk_factors

def generate_recommendations(applicant_data: Dict, result: Dict) -> List[str]:
    """Generate personalized recommendations"""
    recommendations = []
    
    if result['probability'] < 0.5:
        recommendations.append("Consider improving credit score before reapplying")
        recommendations.append("Reduce existing debt to improve DTI ratio")
        
        if applicant_data['total_income'] < 5000:
            recommendations.append("Consider adding a coapplicant with higher income")
        
        if applicant_data['LoanAmount'] > 300000:
            recommendations.append("Consider applying for a smaller loan amount")
    
    if applicant_data['dti_ratio'] > 0.3:
        recommendations.append("Work on reducing monthly debt payments")
    
    if applicant_data['Credit_History'] == 0:
        recommendations.append("Build a positive credit history")
    
    if result['probability'] > 0.7:
        recommendations.append("Maintain good credit standing")
        recommendations.append("Consider competitive interest rates")
        recommendations.append("Review loan terms carefully")
    
    return recommendations

# Enhanced result display
def display_enhanced_results(result: Dict, applicant_data: Dict):
    """Display enhanced prediction results"""
    
    # Result card
    if result['prediction']:
        st.markdown("""
        <div class="success-card">
            <h2>🎉 LOAN APPROVED!</h2>
            <p style="font-size: 1.2rem; margin: 1rem 0;">
                Congratulations! Your loan application has been approved.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="error-card">
            <h2>❌ LOAN NOT APPROVED</h2>
            <p style="font-size: 1.2rem; margin: 1rem 0;">
                Unfortunately, your loan application could not be approved at this time.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Detailed metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h4>📊 Approval Probability</h4>
            <h2 style="color: #667eea; margin: 0;">{:.1%}</h2>
            <p style="color: #64748b; margin: 0;">Confidence Level</p>
        </div>
        """.format(result['probability']), unsafe_allow_html=True)
    
    with col2:
        confidence_color = "#667eea" if result['confidence'] > 0.7 else "#f59e0b"
        st.markdown("""
        <div class="metric-card">
            <h4>🎯 Prediction Confidence</h4>
            <h2 style="color: {}; margin: 0;">{:.1%}</h2>
            <p style="color: #64748b; margin: 0;">Model Confidence</p>
        </div>
        """.format(confidence_color, result['confidence']), unsafe_allow_html=True)
    
    with col3:
        decision_method = "Business Rules" if result['business_rules_result'] else "ML Model"
        st.markdown("""
        <div class="metric-card">
            <h4>🤖 Decision Method</h4>
            <h2 style="color: #764ba2; margin: 0;">{}</h2>
            <p style="color: #64748b; margin: 0;">Analysis Type</p>
        </div>
        """.format(decision_method), unsafe_allow_html=True)
    
    # Explanations and recommendations
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📋 Explanation")
        for explanation in result['explanation']:
            st.markdown(f"• {explanation}")
        
        if result['risk_factors']:
            st.markdown("#### ⚠️ Risk Factors")
            for factor in result['risk_factors']:
                st.markdown(f"• {factor}")
    
    with col2:
        if result['recommendations']:
            st.markdown("#### 💡 Recommendations")
            for rec in result['recommendations']:
                st.markdown(f"• {rec}")
        
        # Add SHAP explanation if available
        if SHAP_AVAILABLE and applicant_data:
            st.markdown("#### 🔍 Key Factors")
            try:
                render_mini_shap_explanation(
                    applicant_data, 
                    api_base_url="http://localhost:8000"
                )
            except Exception as e:
                st.info("📊 Detailed explanation available in the Explainability tab")
    
    # Business rules details (if available)
    if result['business_rules_result'] and result.get('risk_assessment'):
        with st.expander("🔍 Business Rules Analysis"):
            rules_result = result['business_rules_result']
            risk_data = result['risk_assessment']
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Decision Details**")
                st.write(f"Decision: {rules_result.decision.value}")
                st.write(f"Approved: {rules_result.approved}")
                st.write(f"Confidence: {rules_result.confidence:.1%}")
            
            with col2:
                st.markdown("**Risk Assessment**")
                st.write(f"Risk Score: {risk_data['risk_score']:.1f}")
                st.write(f"Risk Level: {risk_data['risk_level']}")
                st.write(f"Credit Category: {risk_data['credit_category']}")
                st.write(f"DTI Category: {risk_data['dti_category']}")

# Analytics dashboard
def create_analytics_dashboard(models: Dict):
    """Create comprehensive analytics dashboard"""
    st.markdown("## 📊 Analytics Dashboard")
    
    # Generate sample data for analytics
    if 'data_generator' in models:
        try:
            sample_data = models['data_generator'].generate_realistic_dataset()
            
            # Create tabs for different analytics
            tab1, tab2, tab3, tab4 = st.tabs(["📈 Overview", "🎯 Risk Analysis", "💰 Financial Metrics", "📋 Model Performance"])
            
            with tab1:
                create_overview_analytics(sample_data)
            
            with tab2:
                create_risk_analysis(sample_data)
            
            with tab3:
                create_financial_analytics(sample_data)
            
            with tab4:
                create_model_performance_analytics()
                
        except Exception as e:
            st.error(f"❌ Error generating analytics: {e}")

def create_overview_analytics(data: pd.DataFrame):
    """Create overview analytics"""
    st.markdown("### 📈 Application Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        approval_rate = data['Loan_Status'].mean() * 100
        st.metric("Approval Rate", f"{approval_rate:.1f}%", delta=None)
    
    with col2:
        avg_income = data['ApplicantIncome'].mean()
        st.metric("Avg Income", f"${avg_income:,.0f}", delta=None)
    
    with col3:
        avg_loan = data['LoanAmount'].mean() * 1000
        st.metric("Avg Loan", f"${avg_loan:,.0f}", delta=None)
    
    with col4:
        good_credit = (data['Credit_History'] == 1).mean() * 100
        st.metric("Good Credit", f"{good_credit:.1f}%", delta=None)
    
    # Approval by category
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.histogram(data, x='Education', color='Loan_Status', 
                         title="Approval by Education Level",
                         barmode='group')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.histogram(data, x='Property_Area', color='Loan_Status',
                         title="Approval by Property Area",
                         barmode='group')
        st.plotly_chart(fig, use_container_width=True)

def create_risk_analysis(data: pd.DataFrame):
    """Create risk analysis visualizations"""
    st.markdown("### 🎯 Risk Analysis")
    
    # Risk factors distribution
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.histogram(data, x='Credit_History', color='Loan_Status',
                         title="Credit History Impact",
                         barmode='group')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Create risk score
        data['RiskScore'] = np.where(data['Credit_History'] == 0, 1, 0)
        fig = px.histogram(data, x='RiskScore', color='Loan_Status',
                         title="Risk Distribution",
                         barmode='group')
        st.plotly_chart(fig, use_container_width=True)
    
    # Income vs Loan Amount scatter
    fig = px.scatter(data, x='ApplicantIncome', y='LoanAmount', 
                     color='Loan_Status', size='CoapplicantIncome',
                     title="Income vs Loan Amount Analysis",
                     hover_data=['Education', 'Property_Area'])
    st.plotly_chart(fig, use_container_width=True)

def create_financial_analytics(data: pd.DataFrame):
    """Create financial metrics analysis"""
    st.markdown("### 💰 Financial Metrics")
    
    # Calculate financial ratios
    data['TotalIncome'] = data['ApplicantIncome'] + data['CoapplicantIncome']
    data['DTI'] = (data['LoanAmount'] * 1000 * 0.1 / 12) / data['TotalIncome']
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.histogram(data, x='TotalIncome', color='Loan_Status',
                         title="Total Income Distribution",
                         nbins=30)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.histogram(data, x='DTI', color='Loan_Status',
                         title="DTI Ratio Distribution",
                         nbins=30)
        st.plotly_chart(fig, use_container_width=True)
    
    # Financial correlations
    numeric_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
    corr_matrix = data[numeric_cols].corr()
    
    fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                    title="Financial Metrics Correlation")
    st.plotly_chart(fig, use_container_width=True)

def create_model_performance_analytics():
    """Create model performance analytics"""
    st.markdown("### 📋 Model Performance")
    
    # Sample performance metrics
    metrics = {
        'Accuracy': [0.85, 0.87, 0.83, 0.86],
        'Precision': [0.82, 0.84, 0.80, 0.83],
        'Recall': [0.88, 0.90, 0.86, 0.89],
        'F1 Score': [0.85, 0.87, 0.83, 0.86]
    }
    
    models = ['Logistic Regression', 'Random Forest', 'XGBoost', 'LightGBM']
    
    fig = go.Figure()
    
    for metric, values in metrics.items():
        fig.add_trace(go.Bar(
            name=metric,
            x=models,
            y=values,
            text=[f'{v:.3f}' for v in values],
            textposition='auto'
        ))
    
    fig.update_layout(
        title="Model Performance Comparison",
        xaxis_title="Models",
        yaxis_title="Score",
        barmode='group',
        height=500
    )
    
    st.plotly_chart(fig, use_container_width=True)

# Prediction history
def display_prediction_history():
    """Display prediction history"""
    if not st.session_state.prediction_history:
        st.info("No prediction history yet. Make a prediction to see it here.")
        return
    
    st.markdown("## 📜 Prediction History")
    
    # Convert history to DataFrame
    history_df = pd.DataFrame(st.session_state.prediction_history)
    
    # Summary statistics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        total_predictions = len(history_df)
        st.metric("Total Predictions", total_predictions)
    
    with col2:
        approval_rate = history_df['prediction'].mean() * 100
        st.metric("Approval Rate", f"{approval_rate:.1f}%")
    
    with col3:
        avg_probability = history_df['probability'].mean()
        st.metric("Avg Probability", f"{avg_probability:.1%}")
    
    # Detailed history table
    st.markdown("### Detailed History")
    
    # Format the data for display
    display_df = history_df.copy()
    display_df['timestamp'] = pd.to_datetime(display_df['timestamp']).dt.strftime('%Y-%m-%d %H:%M')
    display_df['prediction'] = display_df['prediction'].map({True: '✅ Approved', False: '❌ Rejected'})
    display_df['probability'] = display_df['probability'].apply(lambda x: f"{x:.1%}")
    display_df['confidence'] = display_df['confidence'].apply(lambda x: f"{x:.1%}")
    
    st.dataframe(display_df, use_container_width=True)
    
    # Download history
    csv = display_df.to_csv(index=False)
    st.download_button(
        label="📥 Download History",
        data=csv,
        file_name=f"prediction_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )

# Main application
def main():
    """Main enhanced application"""
    # Dashboard selection sidebar
    st.sidebar.markdown("### 🎨 Dashboard Selection")
    
    dashboard_type = st.sidebar.radio(
        "Choose Dashboard Type:",
        ["Enhanced Dashboard", "Professional Dashboard"],
        index=0,
        help="Select between the enhanced dashboard or the new professional dashboard"
    )
    
    # If professional dashboard is selected, run it
    if dashboard_type == "Professional Dashboard" and PROFESSIONAL_DASHBOARD_AVAILABLE:
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 🚀 Professional Dashboard")
        st.sidebar.info("Experience our new professional dashboard with advanced features:")
        st.sidebar.markdown("""
        • 🎯 Step-by-step application wizard
        • 📊 Interactive probability gauges
        • ⚠️ Risk score visualization
        • 🔍 Advanced SHAP explanations
        • 📈 Comprehensive analytics
        • 🎨 Modern UI/UX design
        """)
        
        professional_dashboard = ProfessionalLoanDashboard()
        professional_dashboard.run()
        return
    
    # Continue with enhanced dashboard
    if dashboard_type == "Professional Dashboard" and not PROFESSIONAL_DASHBOARD_AVAILABLE:
        st.sidebar.error("Professional dashboard is not available. Using enhanced dashboard instead.")
    
    # Apply enhanced CSS
    set_enhanced_css()
    
    # Initialize session state
    init_session_state()
    
    # Load models
    models = load_enhanced_models()
    
    # Header
    st.markdown('<h1 class="main-header">🏦 Loan Approval Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Enterprise-Grade ML-Powered Loan Decision System</p>', unsafe_allow_html=True)
    
    # Navigation
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["🏠 Home", "📊 Analytics", "🔍 Explainability", "📜 History", "⚙️ Settings"])
    
    with tab1:
        # Main prediction interface
        st.markdown("## 🎯 Loan Application")
        
        # Input form
        applicant_data = create_enhanced_input_form()
        
        # Prediction button
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            if st.button("🚀 Get Loan Prediction", type="primary", use_container_width=True):
                with st.spinner("🤖 Analyzing application..."):
                    # Make prediction
                    result = make_enhanced_prediction(applicant_data, models)
                    
                    # Store in session state
                    st.session_state.current_applicant = applicant_data
                    st.session_state.last_prediction_time = datetime.now()
                    
                    # Add to history
                    history_entry = {
                        'timestamp': datetime.now().isoformat(),
                        'prediction': result['prediction'],
                        'probability': result['probability'],
                        'confidence': result['confidence'],
                        'applicant_income': applicant_data['ApplicantIncome'],
                        'loan_amount': applicant_data['LoanAmount'],
                        'credit_history': applicant_data['Credit_History']
                    }
                    st.session_state.prediction_history.append(history_entry)
                    
                    # Display results
                    display_enhanced_results(result, applicant_data)
        
        # Recent predictions
        if st.session_state.prediction_history:
            st.markdown("### 🔄 Recent Predictions")
            recent = st.session_state.prediction_history[-3:]
            for i, pred in enumerate(reversed(recent)):
                status = "✅ Approved" if pred['prediction'] else "❌ Rejected"
                st.markdown(f"**{pred['timestamp'][-8:]}** - {status} ({pred['probability']:.1%})")
    
    with tab2:
        # Analytics dashboard
        create_analytics_dashboard(models)
    
    with tab3:
        # SHAP Explainability
        if SHAP_AVAILABLE:
            # Initialize SHAP components if not already done
            if st.session_state.shap_components is None:
                st.session_state.shap_components = SHAPStreamlitComponents()
            
            # Get current applicant data if available
            current_applicant = st.session_state.get('current_applicant', {})
            
            # Render explainability tab
            render_shap_explainability(
                api_base_url="http://localhost:8000",
                applicant_data=current_applicant if current_applicant else None
            )
        else:
            st.error("🔍 SHAP explainability is not available. Please install SHAP with: pip install shap")
            st.info("SHAP (SHapley Additive exPlanations) is required for model explainability features.")
    
    with tab4:
        # Prediction history
        display_prediction_history()
    
    with tab5:
        # Settings
        st.markdown("## ⚙️ Settings")
        
        st.markdown("### 🤖 Model Information")
        
        if 'predictor' in models:
            st.success("✅ Main ML Model: Loaded")
        else:
            st.error("❌ Main ML Model: Not Available")
        
        if 'business_rules' in models:
            st.success("✅ Business Rules Engine: Loaded")
        else:
            st.error("❌ Business Rules Engine: Not Available")
        
        if 'evaluator' in models:
            st.success("✅ Model Evaluator: Loaded")
        else:
            st.error("❌ Model Evaluator: Not Available")
        
        st.markdown("### 🔍 Explainability Status")
        
        if SHAP_AVAILABLE:
            st.success("✅ SHAP Explainability: Available")
            st.info("🔍 Model explanations are available in the Explainability tab")
        else:
            st.error("❌ SHAP Explainability: Not Available")
            st.code("pip install shap")
        
        st.markdown("### 📊 System Statistics")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Predictions", len(st.session_state.prediction_history))
        
        with col2:
            if st.session_state.prediction_history:
                approval_rate = sum(1 for p in st.session_state.prediction_history if p['prediction']) / len(st.session_state.prediction_history)
                st.metric("Approval Rate", f"{approval_rate:.1%}")
            else:
                st.metric("Approval Rate", "N/A")
        
        with col3:
            if st.session_state.last_prediction_time:
                last_pred = st.session_state.last_prediction_time.strftime('%Y-%m-%d %H:%M:%S')
                st.metric("Last Prediction", last_pred)
            else:
                st.metric("Last Prediction", "Never")
        
        # Clear history button
        if st.button("🗑️ Clear Prediction History", type="secondary"):
            st.session_state.prediction_history = []
            st.success("✅ History cleared successfully!")
            st.experimental_rerun()

if __name__ == "__main__":
    main()
