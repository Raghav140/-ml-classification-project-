"""
Professional Streamlit Dashboard for Loan Approval Predictor
Enterprise-grade UI with advanced visualizations and user experience
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import requests
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Import dashboard components
from dashboard_components import ProfessionalDashboardComponents
from components.shap_explainability import SHAPStreamlitComponents

# Import application modules
try:
    from predict import LoanPredictor
    from business_rules_engine import BusinessRulesEngine
    from model_evaluation import ModelEvaluator
except ImportError as e:
    st.warning(f"⚠️ Some modules not available: {e}")


class ProfessionalLoanDashboard:
    """Professional loan approval dashboard with advanced features"""
    
    def __init__(self):
        self.api_base_url = "http://localhost:8000"
        self.dashboard = ProfessionalDashboardComponents(self.api_base_url)
        self.shap_components = SHAPStreamlitComponents(self.api_base_url) if SHAPStreamlitComponents else None
        
        # Initialize session state
        self.init_session_state()
        
        # Custom CSS for professional styling
        self.apply_professional_styling()
    
    def init_session_state(self):
        """Initialize enhanced session state variables"""
        if 'current_step' not in st.session_state:
            st.session_state.current_step = 1
        if 'form_data' not in st.session_state:
            st.session_state.form_data = {}
        if 'prediction_result' not in st.session_state:
            st.session_state.prediction_result = None
        if 'explanation_data' not in st.session_state:
            st.session_state.explanation_data = None
        if 'analytics_data' not in st.session_state:
            st.session_state.analytics_data = self.generate_mock_analytics_data()
        if 'show_explanation' not in st.session_state:
            st.session_state.show_explanation = False
        if 'application_history' not in st.session_state:
            st.session_state.application_history = []
    
    def apply_professional_styling(self):
        """Apply professional CSS styling"""
        st.markdown("""
        <style>
        /* Professional Dashboard Styling */
        .main-header {
            font-size: 2.5rem;
            font-weight: 700;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 2rem;
            text-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        
        .sub-header {
            font-size: 1.8rem;
            font-weight: 600;
            color: #343a40;
            margin-bottom: 1.5rem;
            border-bottom: 2px solid #1f77b4;
            padding-bottom: 0.5rem;
        }
        
        .metric-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 1.5rem;
            border-radius: 15px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.1);
            margin: 1rem 0;
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }
        
        .metric-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 12px 40px rgba(0,0,0,0.15);
        }
        
        .success-card {
            background: linear-gradient(135deg, #2ca02c 0%, #27ae60 100%);
            color: white;
            padding: 2rem;
            border-radius: 20px;
            text-align: center;
            box-shadow: 0 10px 30px rgba(44, 160, 44, 0.3);
            margin: 1rem 0;
        }
        
        .warning-card {
            background: linear-gradient(135deg, #ff7f0e 0%, #f39c12 100%);
            color: white;
            padding: 2rem;
            border-radius: 20px;
            text-align: center;
            box-shadow: 0 10px 30px rgba(255, 127, 14, 0.3);
            margin: 1rem 0;
        }
        
        .danger-card {
            background: linear-gradient(135deg, #d62728 0%, #e74c3c 100%);
            color: white;
            padding: 2rem;
            border-radius: 20px;
            text-align: center;
            box-shadow: 0 10px 30px rgba(214, 39, 40, 0.3);
            margin: 1rem 0;
        }
        
        .info-card {
            background: linear-gradient(135deg, #17a2b8 0%, #3498db 100%);
            color: white;
            padding: 1.5rem;
            border-radius: 15px;
            box-shadow: 0 8px 25px rgba(23, 162, 184, 0.3);
            margin: 1rem 0;
        }
        
        .step-card {
            background: white;
            border: 2px solid #e9ecef;
            border-radius: 15px;
            padding: 1.5rem;
            margin: 1rem 0;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            transition: all 0.3s ease;
        }
        
        .step-card:hover {
            border-color: #1f77b4;
            box-shadow: 0 6px 20px rgba(31, 119, 180, 0.2);
        }
        
        .feature-card {
            background: white;
            border-left: 5px solid #1f77b4;
            padding: 1.5rem;
            margin: 1rem 0;
            border-radius: 0 10px 10px 0;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        }
        
        .positive-feature {
            border-left-color: #2ca02c;
        }
        
        .negative-feature {
            border-left-color: #d62728;
        }
        
        /* Streamlit specific improvements */
        .stSelectbox > div > div > select,
        .stSlider > div > div > div > div,
        .stNumberInput > div > div > input,
        .stTextInput > div > div > input {
            border-radius: 10px;
            border: 2px solid #e9ecef;
            transition: all 0.3s ease;
        }
        
        .stSelectbox > div > div > select:focus,
        .stSlider > div > div > div > div:focus,
        .stNumberInput > div > div > input:focus,
        .stTextInput > div > div > input:focus {
            border-color: #1f77b4;
            box-shadow: 0 0 0 3px rgba(31, 119, 180, 0.1);
        }
        
        .stButton > button {
            background: linear-gradient(135deg, #1f77b4 0%, #667eea 100%);
            color: white;
            border: none;
            padding: 0.75rem 2rem;
            font-weight: 600;
            border-radius: 10px;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(31, 119, 180, 0.3);
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(31, 119, 180, 0.4);
        }
        
        .stTabs [data-baseweb="tab-list"] {
            background-color: #f8f9fa;
            border-radius: 10px;
            padding: 0.5rem;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 0.75rem 1.5rem;
            font-weight: 600;
            transition: all 0.3s ease;
        }
        
        /* Responsive design */
        @media (max-width: 768px) {
            .main-header {
                font-size: 2rem;
            }
            
            .sub-header {
                font-size: 1.5rem;
            }
            
            .metric-card {
                padding: 1rem;
            }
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
            border-top: 4px solid #1f77b4;
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        </style>
        """, unsafe_allow_html=True)
    
    def generate_mock_analytics_data(self) -> Dict[str, Any]:
        """Generate mock analytics data for demonstration"""
        return {
            'total_applications': 1250,
            'new_applications_today': 45,
            'approval_rate': 0.73,
            'approval_rate_change': 0.02,
            'avg_processing_time': 1.2,
            'processing_time_change': -0.1,
            'model_accuracy': 0.91,
            'accuracy_change': 0.01,
            'feature_importance': [
                {'feature': 'Credit_History', 'importance': 0.25},
                {'feature': 'ApplicantIncome', 'importance': 0.18},
                {'feature': 'LoanAmount', 'importance': 0.15},
                {'feature': 'Loan_Amount_Term', 'importance': 0.12},
                {'feature': 'Property_Area', 'importance': 0.10},
                {'feature': 'Education', 'importance': 0.08},
                {'feature': 'Self_Employed', 'importance': 0.06},
                {'feature': 'Gender', 'importance': 0.04},
                {'feature': 'Married', 'importance': 0.02}
            ]
        }
    
    def render_header(self):
        """Render professional header"""
        st.markdown('<h1 class="main-header">🏦 Professional Loan Approval Dashboard</h1>', unsafe_allow_html=True)
        st.markdown('<p style="text-align: center; color: #6c757d; font-size: 1.1rem; margin-bottom: 2rem;">Enterprise-Grade AI-Powered Loan Decision System</p>', unsafe_allow_html=True)
    
    def render_application_wizard(self):
        """Render the loan application wizard"""
        st.markdown('<h2 class="sub-header">📋 Loan Application Wizard</h2>', unsafe_allow_html=True)
        
        # Render stepper
        self.dashboard.render_loan_application_stepper(st.session_state.current_step)
        
        # Render step content
        st.session_state.form_data = self.dashboard.render_application_step_content(
            st.session_state.current_step, 
            st.session_state.form_data
        )
        
        # Navigation buttons
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col1:
            if st.session_state.current_step > 1:
                if st.button("⬅️ Previous", type="secondary", use_container_width=True):
                    st.session_state.current_step -= 1
                    st.rerun()
        
        with col3:
            if st.session_state.current_step < 4:
                if st.button("Next ➡️", type="primary", use_container_width=True):
                    # Validate current step
                    if self.validate_current_step():
                        st.session_state.current_step += 1
                        st.rerun()
                    else:
                        st.error("Please fill in all required fields correctly.")
            else:
                # Submit application
                if st.button("🚀 Submit Application", type="primary", use_container_width=True):
                    if self.validate_application():
                        self.submit_application()
                    else:
                        st.error("Please complete all required fields and agree to terms.")
    
    def validate_current_step(self) -> bool:
        """Validate the current application step"""
        step = st.session_state.current_step
        form_data = st.session_state.form_data
        
        if step == 1:
            required_fields = ['full_name', 'email', 'phone', 'date_of_birth', 'gender', 'marital_status', 'education', 'dependents']
            return all(form_data.get(field) for field in required_fields)
        
        elif step == 2:
            required_fields = ['employment_status', 'years_employed', 'annual_income', 'credit_score']
            return all(form_data.get(field) for field in required_fields)
        
        elif step == 3:
            required_fields = ['loan_type', 'loan_amount', 'loan_term', 'loan_purpose']
            return all(form_data.get(field) for field in required_fields)
        
        elif step == 4:
            return form_data.get('agree_terms', False) and form_data.get('agree_privacy', False)
        
        return False
    
    def validate_application(self) -> bool:
        """Validate the complete application"""
        return self.validate_current_step()
    
    def submit_application(self):
        """Submit the loan application and get prediction"""
        with st.spinner("🤖 Processing your application..."):
            try:
                # Convert form data to API format
                api_data = self.convert_form_to_api_format(st.session_state.form_data)
                
                # Make prediction request
                response = requests.post(
                    f"{self.api_base_url}/predict/explained",
                    json=api_data,
                    timeout=30
                )
                
                if response.status_code == 200:
                    result = response.json()
                    st.session_state.prediction_result = result
                    st.session_state.explanation_data = result
                    st.session_state.show_explanation = True
                    
                    # Add to history
                    history_entry = {
                        'timestamp': datetime.now().isoformat(),
                        'prediction': result['prediction'],
                        'approved': result['approved'],
                        'confidence': result['confidence'],
                        'probability': result['prediction_probability']
                    }
                    st.session_state.application_history.append(history_entry)
                    
                    st.success("🎉 Application processed successfully!")
                    st.rerun()
                else:
                    st.error(f"❌ Error processing application: {response.status_code}")
                    
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
    
    def convert_form_to_api_format(self, form_data: Dict[str, Any]) -> Dict[str, Any]:
        """Convert form data to API format"""
        # Map form fields to API fields
        api_data = {
            'ApplicantIncome': form_data.get('annual_income', 0) / 12,  # Convert to monthly
            'CoapplicantIncome': form_data.get('additional_income', 0) / 12,
            'LoanAmount': form_data.get('loan_amount', 0) / 1000,  # Convert to thousands
            'Loan_Amount_Term': form_data.get('loan_term', 360),
            'Credit_History': 1 if form_data.get('credit_score', 0) >= 650 else 0,
            'Gender': form_data.get('gender', 'Male'),
            'Married': 'Yes' if form_data.get('marital_status') in ['Married'] else 'No',
            'Education': 'Graduate' if form_data.get('education') in ['Bachelor\'s Degree', 'Master\'s Degree', 'PhD'] else 'Not Graduate',
            'Self_Employed': 'Yes' if form_data.get('employment_status') == 'Self-Employed' else 'No',
            'Property_Area': 'Urban',  # Default value
            'Dependents': str(min(form_data.get('dependents', 0), 3)) if form_data.get('dependents', 0) < 3 else '3+'
        }
        
        return api_data
    
    def render_prediction_results(self):
        """Render prediction results with professional visualizations"""
        if not st.session_state.prediction_result:
            return
        
        result = st.session_state.prediction_result
        
        st.markdown('<h2 class="sub-header">📊 Prediction Results</h2>', unsafe_allow_html=True)
        
        # Decision card
        if result['approved']:
            st.markdown("""
            <div class="success-card">
                <h2 style="margin: 0; font-size: 2rem;">🎉 LOAN APPROVED!</h2>
                <p style="font-size: 1.2rem; margin: 1rem 0;">
                    Congratulations! Your loan application has been approved based on our comprehensive analysis.
                </p>
                <p style="font-size: 1rem; opacity: 0.9;">
                    Approval Probability: {:.1%} | Confidence: {:.1%}
                </p>
            </div>
            """.format(result['prediction_probability'], result['confidence']), unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="danger-card">
                <h2 style="margin: 0; font-size: 2rem;">❌ LOAN NOT APPROVED</h2>
                <p style="font-size: 1.2rem; margin: 1rem 0;">
                    Unfortunately, we cannot approve your loan application at this time.
                </p>
                <p style="font-size: 1rem; opacity: 0.9;">
                    Approval Probability: {:.1%} | Confidence: {:.1%}
                </p>
            </div>
            """.format(result['prediction_probability'], result['confidence']), unsafe_allow_html=True)
        
        # Key metrics row
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Probability gauge
            prob_gauge = self.dashboard.render_probability_gauge(
                result['prediction_probability'], 
                "Approval Probability"
            )
            st.plotly_chart(prob_gauge, use_container_width=True)
        
        with col2:
            # Risk score gauge (mock calculation)
            risk_score = max(0, min(100, (1 - result['prediction_probability']) * 100))
            risk_gauge = self.dashboard.render_risk_score_gauge(
                risk_score,
                "Risk Score"
            )
            st.plotly_chart(risk_gauge, use_container_width=True)
        
        with col3:
            # Credit score meter (mock calculation based on form data)
            credit_score = st.session_state.form_data.get('credit_score', 700)
            credit_meter = self.dashboard.render_credit_score_meter(
                credit_score,
                "Credit Score"
            )
            st.plotly_chart(credit_meter, use_container_width=True)
        
        # Detailed metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Model", result['model_name'])
        
        with col2:
            st.metric("F1 Score", f"{result['model_f1_score']:.3f}")
        
        with col3:
            st.metric("Processing Time", f"{result.get('processing_time', 0):.3f}s")
        
        with col4:
            st.metric("Request ID", result.get('request_id', 'N/A')[:8] + '...')
        
        # SHAP explanation toggle
        if st.session_state.explanation_data:
            show_details = st.checkbox("🔍 Show Detailed Explanation", value=True)
            
            if show_details:
                self.render_shap_explanation()
    
    def render_shap_explanation(self):
        """Render SHAP explanation charts"""
        if not st.session_state.explanation_data:
            return
        
        st.markdown('<h3 class="sub-header">🔍 Model Explanation</h3>', unsafe_allow_html=True)
        
        explanation_data = st.session_state.explanation_data
        
        # Waterfall chart
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("#### 📊 Feature Impact Analysis")
            waterfall_chart = self.dashboard.render_shap_waterfall_chart(explanation_data)
            st.plotly_chart(waterfall_chart, use_container_width=True)
        
        with col2:
            st.markdown("#### 📈 Key Factors")
            
            # Top positive factors
            if explanation_data.get('top_positive_factors'):
                st.markdown("**✅ Factors Supporting Approval:**")
                for factor in explanation_data['top_positive_factors'][:5]:
                    st.markdown(f"""
                    <div class="feature-card positive-feature">
                        <strong>{factor['feature']}</strong><br>
                        Impact: +{factor['shap_value']:.3f}<br>
                        <small>Value: {factor['value']}</small>
                    </div>
                    """, unsafe_allow_html=True)
            
            # Top negative factors
            if explanation_data.get('top_negative_factors'):
                st.markdown("**❌ Factors Against Approval:**")
                for factor in explanation_data['top_negative_factors'][:5]:
                    st.markdown(f"""
                    <div class="feature-card negative-feature">
                        <strong>{factor['feature']}</strong><br>
                        Impact: {factor['shap_value']:.3f}<br>
                        <small>Value: {factor['value']}</small>
                    </div>
                    """, unsafe_allow_html=True)
        
        # Feature contributions table
        if explanation_data.get('feature_contributions'):
            st.markdown("#### 📋 All Feature Contributions")
            
            contributions = explanation_data['feature_contributions']
            df = pd.DataFrame(contributions)
            
            # Style the dataframe
            def highlight_impact(val):
                color = 'background-color: #d4edda' if val > 0 else 'background-color: #f8d7da'
                return color
            
            styled_df = df.style.applymap(highlight_impact, subset=['shap_value'])
            st.dataframe(styled_df, use_container_width=True)
    
    def render_analytics_dashboard(self):
        """Render comprehensive analytics dashboard"""
        st.markdown('<h2 class="sub-header">📊 Analytics Dashboard</h2>', unsafe_allow_html=True)
        
        # Render analytics components
        self.dashboard.render_analytics_dashboard(st.session_state.analytics_data)
        
        # Additional analytics sections
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🏆 Top Features")
            if st.session_state.analytics_data.get('feature_importance'):
                importance_chart = self.dashboard.render_feature_importance_chart(
                    st.session_state.analytics_data['feature_importance']
                )
                st.plotly_chart(importance_chart, use_container_width=True)
        
        with col2:
            st.markdown("#### 📈 Application History")
            if st.session_state.application_history:
                history_df = pd.DataFrame(st.session_state.application_history)
                history_df['timestamp'] = pd.to_datetime(history_df['timestamp'])
                
                # Create approval trend chart
                fig = go.Figure()
                
                # Group by date and count
                daily_stats = history_df.groupby(history_df['timestamp'].dt.date).agg({
                    'prediction': 'count',
                    'approved': 'sum'
                }).reset_index()
                
                fig.add_trace(go.Scatter(
                    x=daily_stats['timestamp'],
                    y=daily_stats['prediction'],
                    mode='lines+markers',
                    name='Total Applications',
                    line=dict(color='#1f77b4')
                ))
                
                fig.add_trace(go.Scatter(
                    x=daily_stats['timestamp'],
                    y=daily_stats['approved'],
                    mode='lines+markers',
                    name='Approved',
                    line=dict(color='#2ca02c')
                ))
                
                fig.update_layout(
                    title="Application Trends",
                    xaxis_title="Date",
                    yaxis_title="Count",
                    height=400,
                    font={'color': '#343a40'},
                    paper_bgcolor='white',
                    plot_bgcolor='white'
                )
                
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No application history available yet.")
    
    def render_model_performance(self):
        """Render model performance dashboard"""
        st.markdown('<h2 class="sub-header">🤖 Model Performance</h2>', unsafe_allow_html=True)
        
        # Mock performance data
        performance_data = {
            'accuracy': 0.91,
            'precision': 0.89,
            'recall': 0.93,
            'f1_score': 0.91,
            'auc_roc': 0.95
        }
        
        # Performance charts
        performance_chart = self.dashboard.render_model_performance_metrics(performance_data)
        st.plotly_chart(performance_chart, use_container_width=True)
        
        # Performance metrics table
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Accuracy", f"{performance_data['accuracy']:.1%}")
            st.metric("Precision", f"{performance_data['precision']:.1%}")
        
        with col2:
            st.metric("Recall", f"{performance_data['recall']:.1%}")
            st.metric("F1 Score", f"{performance_data['f1_score']:.1%}")
        
        with col3:
            st.metric("AUC-ROC", f"{performance_data['auc_roc']:.1%}")
            st.metric("Model Type", "Random Forest")
    
    def render_settings(self):
        """Render settings page"""
        st.markdown('<h2 class="sub-header">⚙️ Settings</h2>', unsafe_allow_html=True)
        
        # API Configuration
        st.markdown("#### 🔌 API Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            api_url = st.text_input(
                "API Base URL",
                value=self.api_base_url,
                help="Base URL for the prediction API"
            )
            
            if st.button("🔄 Test Connection"):
                try:
                    response = requests.get(f"{api_url}/health", timeout=5)
                    if response.status_code == 200:
                        st.success("✅ API connection successful!")
                    else:
                        st.error(f"❌ API returned status {response.status_code}")
                except Exception as e:
                    st.error(f"❌ Connection failed: {str(e)}")
        
        with col2:
            timeout = st.number_input(
                "Request Timeout (seconds)",
                min_value=5,
                max_value=60,
                value=30,
                help="Timeout for API requests"
            )
        
        # Display Settings
        st.markdown("#### 🎨 Display Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            show_explanations = st.checkbox(
                "Show SHAP Explanations by Default",
                value=True,
                help="Display model explanations with predictions"
            )
            
            show_analytics = st.checkbox(
                "Show Analytics Dashboard",
                value=True,
                help="Display analytics and performance metrics"
            )
        
        with col2:
            dark_mode = st.checkbox(
                "Dark Mode (Coming Soon)",
                value=False,
                help="Enable dark theme (under development)"
            )
            
            auto_refresh = st.checkbox(
                "Auto-refresh Analytics",
                value=False,
                help="Automatically refresh analytics data"
            )
        
        # Data Management
        st.markdown("#### 💾 Data Management")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🗑️ Clear History", type="secondary"):
                st.session_state.application_history = []
                st.success("Application history cleared!")
        
        with col2:
            if st.button("📥 Export Data", type="secondary"):
                if st.session_state.application_history:
                    df = pd.DataFrame(st.session_state.application_history)
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="Download CSV",
                        data=csv,
                        file_name=f"application_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                else:
                    st.warning("No data to export")
        
        with col3:
            if st.button("🔄 Reset Application", type="secondary"):
                st.session_state.current_step = 1
                st.session_state.form_data = {}
                st.session_state.prediction_result = None
                st.session_state.explanation_data = None
                st.session_state.show_explanation = False
                st.success("Application reset!")
                st.rerun()
    
    def run(self):
        """Run the professional dashboard"""
        # Render header
        self.render_header()
        
        # Create navigation tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "🏠 Application", 
            "📊 Results", 
            "📈 Analytics", 
            "🤖 Performance", 
            "⚙️ Settings"
        ])
        
        with tab1:
            # Application wizard
            if not st.session_state.prediction_result:
                self.render_application_wizard()
            else:
                st.info("You have already submitted an application. Go to the Results tab to view your prediction.")
                if st.button("🔄 Start New Application"):
                    # Reset for new application
                    st.session_state.current_step = 1
                    st.session_state.form_data = {}
                    st.session_state.prediction_result = None
                    st.session_state.explanation_data = None
                    st.session_state.show_explanation = False
                    st.rerun()
        
        with tab2:
            # Prediction results
            if st.session_state.prediction_result:
                self.render_prediction_results()
            else:
                st.info("No prediction results available yet. Please submit an application first.")
        
        with tab3:
            # Analytics dashboard
            self.render_analytics_dashboard()
        
        with tab4:
            # Model performance
            self.render_model_performance()
        
        with tab5:
            # Settings
            self.render_settings()


# Main execution
def main():
    """Main function to run the professional dashboard"""
    # Page configuration
    st.set_page_config(
        page_title="Professional Loan Approval Dashboard",
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Initialize and run dashboard
    dashboard = ProfessionalLoanDashboard()
    dashboard.run()


if __name__ == "__main__":
    main()
