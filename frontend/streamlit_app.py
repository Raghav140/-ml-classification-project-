"""
Streamlit Frontend for Loan Approval Predictor
Beautiful and modern UI for loan approval predictions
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
from datetime import datetime
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from predict import LoanPredictor

# Page configuration
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful styling
def set_custom_css():
    """Apply custom CSS styling"""
    st.markdown("""
    <style>
        .main-header {
            font-size: 3rem;
            font-weight: 700;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-bottom: 1rem;
        }
        
        .sub-header {
            font-size: 1.2rem;
            color: #64748b;
            text-align: center;
            margin-bottom: 2rem;
        }
        
        .metric-card {
            background: white;
            padding: 1.5rem;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            border-left: 4px solid #667eea;
            margin: 1rem 0;
        }
        
        .success-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 2rem;
            border-radius: 15px;
            text-align: center;
            box-shadow: 0 10px 25px rgba(102, 126, 234, 0.3);
        }
        
        .error-card {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            padding: 2rem;
            border-radius: 15px;
            text-align: center;
            box-shadow: 0 10px 25px rgba(245, 87, 108, 0.3);
        }
        
        .info-card {
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
            color: white;
            padding: 1.5rem;
            border-radius: 10px;
            margin: 1rem 0;
        }
        
        .stButton > button {
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 0.5rem 2rem;
            font-weight: 600;
            border-radius: 8px;
            transition: all 0.3s ease;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }
        
        .feature-importance {
            background: white;
            padding: 1.5rem;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
        
        .prediction-result {
            animation: fadeIn 0.5s ease-in;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .sidebar .sidebar-content {
            background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
        }
        
        .stSelectbox > div > div > select,
        .stSlider > div > div > div > div,
        .stNumberInput > div > div > input {
            border-radius: 8px;
        }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
if 'predictor' not in st.session_state:
    st.session_state.predictor = None
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []

# Load model
@st.cache_resource
def load_model():
    """Load the prediction model"""
    try:
        predictor = LoanPredictor()
        predictor.load_model_and_components()
        return predictor
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None

# Helper functions
def create_gauge_chart(value, title, color_scheme):
    """Create a gauge chart for metrics"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = value,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': title},
        delta = {'reference': 50},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': color_scheme},
            'steps': [
                {'range': [0, 50], 'color': "lightgray"},
                {'range': [50, 80], 'color': "yellow"},
                {'range': [80, 100], 'color': "lightgreen"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        font=dict(color="darkblue", family="Arial")
    )
    
    return fig

def create_prediction_probability_chart(prob_approved, prob_rejected):
    """Create a probability chart"""
    fig = go.Figure(data=[
        go.Bar(
            name='Approved',
            x=['Probability'],
            y=[prob_approved],
            marker_color='#10b981',
            text=[f'{prob_approved:.1%}'],
            textposition='auto'
        ),
        go.Bar(
            name='Rejected',
            x=['Probability'],
            y=[prob_rejected],
            marker_color='#ef4444',
            text=[f'{prob_rejected:.1%}'],
            textposition='auto'
        )
    ])
    
    fig.update_layout(
        title='Prediction Probabilities',
        xaxis_title='Outcome',
        yaxis_title='Probability',
        barmode='stack',
        height=400,
        showlegend=True
    )
    
    return fig

def create_feature_importance_chart(feature_importance):
    """Create feature importance chart"""
    if feature_importance is None:
        return None
    
    # Get top 10 features
    top_features = feature_importance.head(10)
    
    fig = go.Figure(data=[
        go.Bar(
            x=top_features['importance'],
            y=top_features['feature'],
            orientation='h',
            marker=dict(
                color=top_features['importance'],
                colorscale='Viridis',
                showscale=True
            ),
            text=top_features['importance'].round(3),
            textposition='auto'
        )
    ])
    
    fig.update_layout(
        title='Top 10 Feature Importance',
        xaxis_title='Importance Score',
        yaxis_title='Features',
        height=500,
        yaxis={'categoryorder': 'total ascending'}
    )
    
    return fig

# Main application
def main():
    """Main application function"""
    set_custom_css()
    
    # Header
    st.markdown('<h1 class="main-header">🏦 Loan Approval Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Advanced Machine Learning System for Loan Application Assessment</p>', unsafe_allow_html=True)
    
    # Load model
    if st.session_state.predictor is None:
        with st.spinner("🔄 Loading ML model..."):
            st.session_state.predictor = load_model()
    
    if st.session_state.predictor is None:
        st.error("❌ Unable to load model. Please check the model files.")
        return
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 📊 Application Information")
        
        # Applicant Information
        st.markdown("### 👤 Personal Details")
        
        gender = st.selectbox(
            "Gender",
            options=["Male", "Female"],
            help="Select applicant's gender"
        )
        
        married = st.selectbox(
            "Marital Status",
            options=["Yes", "No"],
            help="Select marital status"
        )
        
        dependents = st.selectbox(
            "Number of Dependents",
            options=["0", "1", "2", "3+"],
            help="Number of people financially dependent on the applicant"
        )
        
        education = st.selectbox(
            "Education Level",
            options=["Graduate", "Not Graduate"],
            help="Highest education level completed"
        )
        
        self_employed = st.selectbox(
            "Self-Employed",
            options=["Yes", "No"],
            help="Is the applicant self-employed?"
        )
        
        # Financial Information
        st.markdown("### 💰 Financial Details")
        
        applicant_income = st.slider(
            "Applicant Monthly Income ($)",
            min_value=0,
            max_value=50000,
            value=5000,
            step=100,
            help="Monthly income of the primary applicant"
        )
        
        coapplicant_income = st.slider(
            "Co-applicant Monthly Income ($)",
            min_value=0,
            max_value=50000,
            value=2000,
            step=100,
            help="Monthly income of the co-applicant (if any)"
        )
        
        loan_amount = st.slider(
            "Loan Amount ($K)",
            min_value=10,
            max_value=1000,
            value=150,
            step=10,
            help="Requested loan amount in thousands of dollars"
        )
        
        loan_term = st.selectbox(
            "Loan Term (months)",
            options=[120, 180, 240, 360, 480],
            index=3,
            help="Duration of the loan in months"
        )
        
        # Credit and Property Information
        st.markdown("### 🏠 Credit & Property")
        
        credit_history = st.selectbox(
            "Credit History",
            options=[1, 0],
            format_func=lambda x: "Good (1)" if x == 1 else "Bad (0)",
            help="Credit history score (1 = good, 0 = bad)"
        )
        
        property_area = st.selectbox(
            "Property Area",
            options=["Urban", "Semiurban", "Rural"],
            help="Location of the property"
        )
        
        # Prediction Button
        st.markdown("---")
        predict_button = st.button(
            "🔮 Predict Loan Approval",
            type="primary",
            use_container_width=True
        )
    
    # Main content area
    if predict_button:
        # Prepare input data
        input_data = {
            'ApplicantIncome': applicant_income,
            'CoapplicantIncome': coapplicant_income,
            'LoanAmount': loan_amount,
            'Loan_Amount_Term': loan_term,
            'Credit_History': credit_history,
            'Gender': gender,
            'Married': married,
            'Education': education,
            'Self_Employed': self_employed,
            'Property_Area': property_area,
            'Dependents': dependents
        }
        
        # Make prediction
        with st.spinner("🤖 Analyzing application..."):
            try:
                result = st.session_state.predictor.predict_single(input_data)
                
                # Add to history
                result['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                result['input_data'] = input_data
                st.session_state.prediction_history.append(result)
                
                # Display results
                display_prediction_result(result)
                
            except Exception as e:
                st.error(f"❌ Prediction failed: {e}")
    
    # Display model information
    display_model_info()
    
    # Display prediction history
    if st.session_state.prediction_history:
        display_prediction_history()

def display_prediction_result(result):
    """Display prediction results with beautiful styling"""
    st.markdown("---")
    st.markdown("## 🎯 Prediction Results")
    
    # Create columns for layout
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if result['approved']:
            st.markdown("""
            <div class="success-card prediction-result">
                <h2>✅ LOAN APPROVED!</h2>
                <p style="font-size: 1.2rem; margin: 1rem 0;">
                    Congratulations! Your loan application has been approved.
                </p>
                <p style="font-size: 1rem; opacity: 0.9;">
                    Confidence: {:.1%}
                </p>
            </div>
            """.format(result['confidence']), unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="error-card prediction-result">
                <h2>❌ LOAN REJECTED</h2>
                <p style="font-size: 1.2rem; margin: 1rem 0;">
                    Unfortunately, your loan application has been rejected.
                </p>
                <p style="font-size: 1rem; opacity: 0.9;">
                    Confidence: {:.1%}
                </p>
            </div>
            """.format(result['confidence']), unsafe_allow_html=True)
    
    with col2:
        # Model information
        st.markdown("""
        <div class="metric-card">
            <h4>🤖 Model Information</h4>
            <p><strong>Model:</strong> {}</p>
            <p><strong>F1 Score:</strong> {:.4f}</p>
        </div>
        """.format(result['model_name'], result['model_f1_score']), unsafe_allow_html=True)
    
    # Probability chart
    if result['probability']:
        prob_approved = result['probability']['approved']
        prob_rejected = result['probability']['rejected']
        
        st.markdown("### 📊 Prediction Probabilities")
        fig = create_prediction_probability_chart(prob_approved, prob_rejected)
        st.plotly_chart(fig, use_container_width=True)
        
        # Confidence gauge
        col1, col2, col3 = st.columns(3)
        
        with col1:
            fig_confidence = create_gauge_chart(
                result['confidence'] * 100,
                "Confidence",
                "#667eea"
            )
            st.plotly_chart(fig_confidence, use_container_width=True)
        
        with col2:
            fig_approval = create_gauge_chart(
                prob_approved * 100,
                "Approval Probability",
                "#10b981"
            )
            st.plotly_chart(fig_approval, use_container_width=True)
        
        with col3:
            fig_rejection = create_gauge_chart(
                prob_rejected * 100,
                "Rejection Probability",
                "#ef4444"
            )
            st.plotly_chart(fig_rejection, use_container_width=True)

def display_model_info():
    """Display model information and feature importance"""
    st.markdown("---")
    st.markdown("## 📈 Model Insights")
    
    # Get model info
    if st.session_state.predictor:
        model_info = st.session_state.predictor.get_model_info()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Model Type",
                model_info['model_type'],
                help="Type of machine learning algorithm"
            )
        
        with col2:
            st.metric(
                "Features",
                model_info['number_of_features'],
                help="Number of features used for prediction"
            )
        
        with col3:
            st.metric(
                "F1 Score",
                f"{model_info['training_f1_score']:.4f}",
                help="Model's F1 score during training"
            )
        
        with col4:
            st.metric(
                "CV Score",
                f"{model_info['cv_mean_f1_score']:.4f} ± {model_info['cv_std_f1_score']:.4f}",
                help="Cross-validation score"
            )
        
        # Feature importance
        try:
            # Try to get feature importance if available
            if hasattr(st.session_state.predictor.model, 'feature_importances_'):
                importances = st.session_state.predictor.model.feature_importances_
                feature_names = st.session_state.predictor.feature_names
                
                feature_importance = pd.DataFrame({
                    'feature': feature_names,
                    'importance': importances
                }).sort_values('importance', ascending=False)
                
                st.markdown("### 🏆 Feature Importance")
                fig = create_feature_importance_chart(feature_importance)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
        except:
            pass

def display_prediction_history():
    """Display prediction history"""
    st.markdown("---")
    st.markdown("## 📜 Prediction History")
    
    if not st.session_state.prediction_history:
        st.info("No predictions yet. Make your first prediction above!")
        return
    
    # Convert to DataFrame
    history_df = pd.DataFrame(st.session_state.prediction_history)
    
    # Summary statistics
    total_predictions = len(history_df)
    approved_count = history_df['approved'].sum()
    approval_rate = (approved_count / total_predictions) * 100
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Predictions", total_predictions)
    
    with col2:
        st.metric("Approved", approved_count)
    
    with col3:
        st.metric("Approval Rate", f"{approval_rate:.1f}%")
    
    # Detailed history
    st.markdown("### 📊 Detailed History")
    
    # Prepare display data
    display_data = []
    for i, pred in enumerate(st.session_state.prediction_history):
        display_data.append({
            '#': i + 1,
            'Timestamp': pred['timestamp'],
            'Income': f"${pred['input_data']['ApplicantIncome']:,}",
            'Loan Amount': f"${pred['input_data']['LoanAmount']:,}",
            'Credit History': pred['input_data']['Credit_History'],
            'Result': '✅ Approved' if pred['approved'] else '❌ Rejected',
            'Confidence': f"{pred['confidence']:.1%}"
        })
    
    history_display_df = pd.DataFrame(display_data)
    st.dataframe(history_display_df, use_container_width=True)
    
    # Download history
    csv = history_display_df.to_csv(index=False)
    st.download_button(
        label="📥 Download History",
        data=csv,
        file_name=f"prediction_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )

# Footer
def display_footer():
    """Display application footer"""
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #64748b; padding: 2rem 0;'>
        <p>🏦 Loan Approval Predictor | Built with ❤️ using Machine Learning</p>
        <p>Powered by Streamlit & Scikit-Learn</p>
    </div>
    """, unsafe_allow_html=True)

# Run the application
if __name__ == "__main__":
    main()
    display_footer()
