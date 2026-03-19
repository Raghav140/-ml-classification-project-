"""
Professional dashboard components for Loan Approval Predictor
Advanced visualizations and interactive elements for enterprise-grade UI
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
from typing import Dict, List, Any, Optional, Tuple
import time
from datetime import datetime, timedelta
import json

# Import SHAP components
try:
    from components.shap_explainability import SHAPStreamlitComponents
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


class ProfessionalDashboardComponents:
    """Professional dashboard components with advanced visualizations"""
    
    def __init__(self, api_base_url: str = "http://localhost:8000"):
        self.api_base_url = api_base_url
        self.shap_components = SHAPStreamlitComponents(api_base_url) if SHAP_AVAILABLE else None
        
        # Professional color scheme
        self.colors = {
            'primary': '#1f77b4',
            'secondary': '#ff7f0e', 
            'success': '#2ca02c',
            'danger': '#d62728',
            'warning': '#ff7f0e',
            'info': '#17a2b8',
            'light': '#f8f9fa',
            'dark': '#343a40',
            'gradient_start': '#667eea',
            'gradient_end': '#764ba2'
        }
    
    def render_probability_gauge(self, probability: float, title: str = "Approval Probability") -> go.Figure:
        """Render a professional probability gauge chart"""
        
        # Determine color based on probability
        if probability >= 0.7:
            color = self.colors['success']
            status = "High"
        elif probability >= 0.4:
            color = self.colors['warning']
            status = "Medium"
        else:
            color = self.colors['danger']
            status = "Low"
        
        # Create gauge figure
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = probability * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': title, 'font': {'size': 24, 'color': self.colors['dark']}},
            delta = {'reference': 50},
            gauge = {
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': self.colors['dark']},
                'bar': {'color': color, 'thickness': 0.3},
                'bgcolor': 'white',
                'borderwidth': 2,
                'bordercolor': self.colors['light'],
                'steps': [
                    {'range': [0, 40], 'color': self.colors['danger']},
                    {'range': [40, 70], 'color': self.colors['warning']},
                    {'range': [70, 100], 'color': self.colors['success']}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            },
            number = {
                'font': {'size': 40, 'color': self.colors['dark']},
                'suffix': "%"
            }
        ))
        
        # Update layout
        fig.update_layout(
            height=400,
            font={'color': self.colors['dark'], 'family': 'Arial, sans-serif'},
            paper_bgcolor='white',
            plot_bgcolor='white',
            margin=dict(l=20, r=20, t=60, b=20)
        )
        
        return fig
    
    def render_risk_score_gauge(self, risk_score: float, title: str = "Risk Score") -> go.Figure:
        """Render a professional risk score gauge"""
        
        # Determine risk level and color
        if risk_score <= 30:
            color = self.colors['success']
            level = "Low Risk"
        elif risk_score <= 60:
            color = self.colors['warning']
            level = "Medium Risk"
        else:
            color = self.colors['danger']
            level = "High Risk"
        
        # Create gauge figure
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = risk_score,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': f"{title}<br><span style='font-size:0.8em;color:gray'>{level}</span>", 
                    'font': {'size': 20, 'color': self.colors['dark']}},
            gauge = {
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': self.colors['dark']},
                'bar': {'color': color, 'thickness': 0.3},
                'bgcolor': 'white',
                'borderwidth': 2,
                'bordercolor': self.colors['light'],
                'steps': [
                    {'range': [0, 30], 'color': self.colors['success']},
                    {'range': [30, 60], 'color': self.colors['warning']},
                    {'range': [60, 100], 'color': self.colors['danger']}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 80
                }
            },
            number = {
                'font': {'size': 40, 'color': self.colors['dark']},
                'valueformat': ".0f"
            }
        ))
        
        # Update layout
        fig.update_layout(
            height=400,
            font={'color': self.colors['dark'], 'family': 'Arial, sans-serif'},
            paper_bgcolor='white',
            plot_bgcolor='white',
            margin=dict(l=20, r=20, t=80, b=20)
        )
        
        return fig
    
    def render_credit_score_meter(self, credit_score: int, title: str = "Credit Score") -> go.Figure:
        """Render a credit score meter visualization"""
        
        # Determine credit rating and color
        if credit_score >= 750:
            color = self.colors['success']
            rating = "Excellent"
        elif credit_score >= 700:
            color = '#2ca02c'
            rating = "Good"
        elif credit_score >= 650:
            color = self.colors['warning']
            rating = "Fair"
        elif credit_score >= 600:
            color = '#ff6b6b'
            rating = "Poor"
        else:
            color = self.colors['danger']
            rating = "Very Poor"
        
        # Create bullet chart
        fig = go.Figure(go.Indicator(
            mode = "number+gauge+delta",
            value = credit_score,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': f"{title}<br><span style='font-size:0.8em;color:gray'>{rating}</span>", 
                    'font': {'size': 20, 'color': self.colors['dark']}},
            delta = {'reference': 700},
            gauge = {
                'axis': {'range': [300, 850], 'tickwidth': 1, 'tickcolor': self.colors['dark']},
                'bar': {'color': color, 'thickness': 0.4},
                'bgcolor': 'white',
                'borderwidth': 2,
                'bordercolor': self.colors['light'],
                'steps': [
                    {'range': [300, 600], 'color': self.colors['danger']},
                    {'range': [600, 700], 'color': self.colors['warning']},
                    {'range': [700, 750], 'color': '#2ca02c'},
                    {'range': [750, 850], 'color': self.colors['success']}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 750
                }
            },
            number = {
                'font': {'size': 40, 'color': self.colors['dark']},
                'valueformat': ".0f"
            }
        ))
        
        # Update layout
        fig.update_layout(
            height=400,
            font={'color': self.colors['dark'], 'family': 'Arial, sans-serif'},
            paper_bgcolor='white',
            plot_bgcolor='white',
            margin=dict(l=20, r=20, t=80, b=20)
        )
        
        return fig
    
    def render_shap_waterfall_chart(self, explanation_data: Dict[str, Any]) -> go.Figure:
        """Render SHAP waterfall chart for feature explanations"""
        
        if not explanation_data or 'feature_contributions' not in explanation_data:
            # Return empty chart if no data
            fig = go.Figure()
            fig.add_annotation(
                text="No explanation data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color=self.colors['dark'])
            )
            return fig
        
        contributions = explanation_data['feature_contributions']
        base_value = explanation_data.get('base_value', 0.5)
        
        # Prepare data for waterfall
        features = []
        values = []
        colors = []
        
        # Add base value
        features.append('Base Value')
        values.append(base_value)
        colors.append(self.colors['info'])
        
        # Add contributions (sorted by absolute impact)
        sorted_contributions = sorted(contributions, key=lambda x: abs(x['shap_value']), reverse=True)
        
        for contrib in sorted_contributions[:10]:  # Top 10 features
            features.append(contrib['feature'])
            values.append(contrib['shap_value'])
            colors.append(self.colors['success'] if contrib['shap_value'] > 0 else self.colors['danger'])
        
        # Create waterfall chart
        fig = go.Figure()
        
        # Calculate cumulative values for waterfall
        cumulative = [base_value]
        for val in values[1:]:
            cumulative.append(cumulative[-1] + val)
        
        # Add bars
        for i, (feature, value, color) in enumerate(zip(features, values, colors)):
            fig.add_trace(go.Bar(
                x=[feature],
                y=[value],
                name=feature,
                marker_color=color,
                text=f"{value:+.3f}",
                textposition='outside',
                hovertemplate=f"<b>{feature}</b><br>Impact: {value:+.3f}<extra></extra>"
            ))
        
        # Add final prediction line
        final_value = cumulative[-1]
        fig.add_hline(
            y=final_value,
            line_dash="dash",
            line_color=self.colors['primary'],
            annotation_text=f"Final: {final_value:.3f}",
            annotation_position="top right"
        )
        
        # Update layout
        fig.update_layout(
            title="Feature Impact on Loan Decision",
            xaxis_title="Features",
            yaxis_title="SHAP Value Impact",
            height=500,
            showlegend=False,
            font={'color': self.colors['dark'], 'family': 'Arial, sans-serif'},
            paper_bgcolor='white',
            plot_bgcolor='white',
            margin=dict(l=50, r=50, t=50, b=100)
        )
        
        # Rotate x-axis labels
        fig.update_xaxes(tickangle=45)
        
        return fig
    
    def render_feature_importance_chart(self, importance_data: List[Dict[str, Any]]) -> go.Figure:
        """Render feature importance horizontal bar chart"""
        
        if not importance_data:
            # Return empty chart if no data
            fig = go.Figure()
            fig.add_annotation(
                text="No importance data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color=self.colors['dark'])
            )
            return fig
        
        # Prepare data
        df = pd.DataFrame(importance_data)
        
        # Create horizontal bar chart
        fig = go.Figure(data=[
            go.Bar(
                y=df['feature'],
                x=df['importance'],
                orientation='h',
                marker=dict(
                    color=df['importance'],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Importance")
                ),
                text=df['importance'].round(4),
                textposition='outside',
                hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>"
            )
        ])
        
        # Update layout
        fig.update_layout(
            title="Global Feature Importance",
            xaxis_title="Mean Absolute SHAP Value",
            yaxis_title="Features",
            height=max(400, len(df) * 30),
            font={'color': self.colors['dark'], 'family': 'Arial, sans-serif'},
            paper_bgcolor='white',
            plot_bgcolor='white',
            margin=dict(l=150, r=50, t=50, b=50),
            yaxis={'categoryorder': 'total ascending'}
        )
        
        return fig
    
    def render_model_performance_metrics(self, metrics_data: Dict[str, Any]) -> go.Figure:
        """Render model performance metrics dashboard"""
        
        # Create subplots for different metrics
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Accuracy Metrics', 'Precision-Recall', 'ROC Curve', 'Confusion Matrix'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Mock data for demonstration (replace with actual metrics)
        metrics = {
            'accuracy': 0.92,
            'precision': 0.89,
            'recall': 0.94,
            'f1_score': 0.91,
            'auc_roc': 0.95
        }
        
        # 1. Accuracy Metrics Bar Chart
        metric_names = list(metrics.keys())
        metric_values = list(metrics.values())
        
        fig.add_trace(
            go.Bar(
                x=metric_names,
                y=metric_values,
                name="Metrics",
                marker_color=self.colors['primary'],
                text=[f"{v:.2%}" for v in metric_values],
                textposition='outside'
            ),
            row=1, col=1
        )
        
        # 2. Precision-Recall Curve (mock data)
        precision = np.linspace(0.9, 0.5, 100)
        recall = np.linspace(0.5, 0.95, 100)
        
        fig.add_trace(
            go.Scatter(
                x=recall,
                y=precision,
                mode='lines',
                name='Precision-Recall',
                line=dict(color=self.colors['secondary'], width=2)
            ),
            row=1, col=2
        )
        
        # 3. ROC Curve (mock data)
        fpr = np.linspace(0, 1, 100)
        tpr = 1 - np.power(fpr, 2)
        
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode='lines',
                name='ROC Curve',
                line=dict(color=self.colors['success'], width=2)
            ),
            row=2, col=1
        )
        
        # Add diagonal line for ROC
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode='lines',
                name='Random Classifier',
                line=dict(color='gray', width=1, dash='dash')
            ),
            row=2, col=1
        )
        
        # 4. Confusion Matrix Heatmap (mock data)
        confusion_matrix = np.array([[85, 15], [10, 90]])
        
        fig.add_trace(
            go.Heatmap(
                z=confusion_matrix,
                x=['Predicted No', 'Predicted Yes'],
                y=['Actual No', 'Actual Yes'],
                colorscale='Blues',
                showscale=True,
                text=confusion_matrix,
                texttemplate="%{text}",
                textfont={"size": 12}
            ),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title="Model Performance Dashboard",
            height=800,
            font={'color': self.colors['dark'], 'family': 'Arial, sans-serif'},
            paper_bgcolor='white',
            plot_bgcolor='white',
            showlegend=False,
            margin=dict(l=50, r=50, t=80, b=50)
        )
        
        # Update subplot titles
        fig.update_xaxes(title_text="Metrics", row=1, col=1)
        fig.update_yaxes(title_text="Score", row=1, col=1)
        fig.update_xaxes(title_text="Recall", row=1, col=2)
        fig.update_yaxes(title_text="Precision", row=1, col=2)
        fig.update_xaxes(title_text="False Positive Rate", row=2, col=1)
        fig.update_yaxes(title_text="True Positive Rate", row=2, col=1)
        fig.update_xaxes(title_text="Predicted", row=2, col=2)
        fig.update_yaxes(title_text="Actual", row=2, col=2)
        
        return fig
    
    def render_loan_application_stepper(self, current_step: int = 1) -> None:
        """Render a professional loan application stepper interface"""
        
        steps = [
            {"title": "Personal Info", "icon": "👤", "description": "Basic personal information"},
            {"title": "Financial Details", "icon": "💰", "description": "Income and financial data"},
            {"title": "Loan Requirements", "icon": "🏠", "description": "Loan amount and terms"},
            {"title": "Review & Submit", "icon": "✅", "description": "Review and submit application"}
        ]
        
        st.markdown("### 📋 Loan Application Progress")
        
        # Create stepper columns
        cols = st.columns(len(steps))
        
        for i, (col, step) in enumerate(zip(cols, steps)):
            with col:
                # Determine step status
                if i < current_step:
                    status_color = self.colors['success']
                    status_icon = "✅"
                    border_style = "border: 2px solid {};".format(self.colors['success'])
                elif i == current_step:
                    status_color = self.colors['primary']
                    status_icon = "🔄"
                    border_style = "border: 2px solid {};".format(self.colors['primary'])
                else:
                    status_color = self.colors['light']
                    status_icon = "⏳"
                    border_style = "border: 2px solid {};".format(self.colors['light'])
                
                # Render step card
                st.markdown(f"""
                <div style="
                    padding: 20px;
                    border-radius: 10px;
                    text-align: center;
                    {border_style}
                    background-color: white;
                    margin: 5px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                ">
                    <div style="font-size: 24px; margin-bottom: 10px;">{step['icon']}</div>
                    <div style="font-weight: bold; color: {status_color}; margin-bottom: 5px;">
                        {status_icon} {step['title']}
                    </div>
                    <div style="font-size: 12px; color: gray;">
                        {step['description']}
                    </div>
                </div>
                """, unsafe_allow_html=True)
    
    def render_application_step_content(self, step: int, form_data: Dict[str, Any]) -> Dict[str, Any]:
        """Render content for each application step"""
        
        if step == 1:
            # Personal Information Step
            st.markdown("### 👤 Personal Information")
            st.markdown("Please provide your basic personal information.")
            
            col1, col2 = st.columns(2)
            
            with col1:
                form_data['full_name'] = st.text_input(
                    "Full Name *",
                    value=form_data.get('full_name', ''),
                    help="Enter your full legal name"
                )
                
                form_data['email'] = st.text_input(
                    "Email Address *",
                    value=form_data.get('email', ''),
                    help="We'll use this for application updates"
                )
                
                form_data['phone'] = st.text_input(
                    "Phone Number *",
                    value=form_data.get('phone', ''),
                    help="Include country code"
                )
                
                form_data['date_of_birth'] = st.date_input(
                    "Date of Birth *",
                    value=form_data.get('date_of_birth', datetime(1990, 1, 1)),
                    help="You must be at least 18 years old"
                )
            
            with col2:
                form_data['gender'] = st.selectbox(
                    "Gender *",
                    options=["Male", "Female", "Other"],
                    index=0 if form_data.get('gender') == "Male" else 
                          1 if form_data.get('gender') == "Female" else 2,
                    help="Select your gender"
                )
                
                form_data['marital_status'] = st.selectbox(
                    "Marital Status *",
                    options=["Single", "Married", "Divorced", "Widowed"],
                    index=0 if form_data.get('marital_status') == "Single" else
                          1 if form_data.get('marital_status') == "Married" else
                          2 if form_data.get('marital_status') == "Divorced" else 3,
                    help="Select your marital status"
                )
                
                form_data['education'] = st.selectbox(
                    "Education Level *",
                    options=["High School", "Bachelor's Degree", "Master's Degree", "PhD", "Other"],
                    index=0 if form_data.get('education') == "High School" else
                          1 if form_data.get('education') == "Bachelor's Degree" else
                          2 if form_data.get('education') == "Master's Degree" else
                          3 if form_data.get('education') == "PhD" else 4,
                    help="Select your highest education level"
                )
                
                form_data['dependents'] = st.number_input(
                    "Number of Dependents *",
                    min_value=0,
                    max_value=10,
                    value=form_data.get('dependents', 0),
                    help="Include children and other dependents"
                )
        
        elif step == 2:
            # Financial Details Step
            st.markdown("### 💰 Financial Details")
            st.markdown("Please provide your financial information.")
            
            col1, col2 = st.columns(2)
            
            with col1:
                form_data['employment_status'] = st.selectbox(
                    "Employment Status *",
                    options=["Employed", "Self-Employed", "Unemployed", "Student", "Retired"],
                    index=0 if form_data.get('employment_status') == "Employed" else
                          1 if form_data.get('employment_status') == "Self-Employed" else
                          2 if form_data.get('employment_status') == "Unemployed" else
                          3 if form_data.get('employment_status') == "Student" else 4,
                    help="Select your current employment status"
                )
                
                form_data['employer_name'] = st.text_input(
                    "Employer Name",
                    value=form_data.get('employer_name', ''),
                    help="Current employer (if applicable)"
                )
                
                form_data['years_employed'] = st.number_input(
                    "Years at Current Job *",
                    min_value=0,
                    max_value=50,
                    value=form_data.get('years_employed', 1),
                    help="How long have you been with your current employer?"
                )
                
                form_data['annual_income'] = st.number_input(
                    "Annual Income ($) *",
                    min_value=0,
                    max_value=1000000,
                    value=form_data.get('annual_income', 50000),
                    step=1000,
                    help="Your total annual income before taxes"
                )
            
            with col2:
                form_data['additional_income'] = st.number_input(
                    "Additional Annual Income ($)",
                    min_value=0,
                    max_value=500000,
                    value=form_data.get('additional_income', 0),
                    step=1000,
                    help="Income from other sources (investments, side business, etc.)"
                )
                
                form_data['monthly_expenses'] = st.number_input(
                    "Monthly Expenses ($)",
                    min_value=0,
                    max_value=50000,
                    value=form_data.get('monthly_expenses', 2000),
                    step=100,
                    help="Total monthly expenses including rent, utilities, etc."
                )
                
                form_data['credit_score'] = st.number_input(
                    "Credit Score *",
                    min_value=300,
                    max_value=850,
                    value=form_data.get('credit_score', 700),
                    help="Your current credit score (300-850)"
                )
                
                form_data['has_existing_loans'] = st.checkbox(
                    "Have existing loans?",
                    value=form_data.get('has_existing_loans', False),
                    help="Check if you have any existing loans"
                )
                
                if form_data.get('has_existing_loans'):
                    form_data['monthly_loan_payments'] = st.number_input(
                        "Monthly Loan Payments ($)",
                        min_value=0,
                        max_value=10000,
                        value=form_data.get('monthly_loan_payments', 0),
                        step=50,
                        help="Total monthly payments for existing loans"
                    )
        
        elif step == 3:
            # Loan Requirements Step
            st.markdown("### 🏠 Loan Requirements")
            st.markdown("Tell us about the loan you need.")
            
            col1, col2 = st.columns(2)
            
            with col1:
                form_data['loan_type'] = st.selectbox(
                    "Loan Type *",
                    options=["Home Loan", "Personal Loan", "Auto Loan", "Business Loan", "Education Loan"],
                    index=0 if form_data.get('loan_type') == "Home Loan" else
                          1 if form_data.get('loan_type') == "Personal Loan" else
                          2 if form_data.get('loan_type') == "Auto Loan" else
                          3 if form_data.get('loan_type') == "Business Loan" else 4,
                    help="Select the type of loan you need"
                )
                
                form_data['loan_amount'] = st.number_input(
                    "Loan Amount ($) *",
                    min_value=1000,
                    max_value=1000000,
                    value=form_data.get('loan_amount', 100000),
                    step=1000,
                    help="How much money do you need to borrow?"
                )
                
                form_data['loan_term'] = st.selectbox(
                    "Loan Term *",
                    options=[12, 24, 36, 48, 60, 120, 180, 240, 360],
                    index=4 if form_data.get('loan_term') == 60 else
                          2 if form_data.get('loan_term') == 36 else 0,
                    help="Loan repayment period in months"
                )
            
            with col2:
                form_data['loan_purpose'] = st.text_area(
                    "Loan Purpose *",
                    value=form_data.get('loan_purpose', ''),
                    help="Please describe why you need this loan",
                    height=100
                )
                
                form_data['collateral_available'] = st.checkbox(
                    "Have collateral?",
                    value=form_data.get('collateral_available', False),
                    help="Do you have collateral to secure this loan?"
                )
                
                if form_data.get('collateral_available'):
                    form_data['collateral_type'] = st.selectbox(
                        "Collateral Type",
                        options=["Real Estate", "Vehicle", "Investments", "Other"],
                        help="What type of collateral can you provide?"
                    )
                
                form_data['urgent_need'] = st.checkbox(
                    "Urgent need?",
                    value=form_data.get('urgent_need', False),
                    help="Do you need this loan urgently?"
                )
        
        elif step == 4:
            # Review and Submit Step
            st.markdown("### ✅ Review and Submit")
            st.markdown("Please review your application before submitting.")
            
            # Display summary
            st.markdown("#### 📋 Application Summary")
            
            # Personal Info Summary
            with st.expander("👤 Personal Information", expanded=True):
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Name:** {form_data.get('full_name', 'N/A')}")
                    st.write(f"**Email:** {form_data.get('email', 'N/A')}")
                    st.write(f"**Phone:** {form_data.get('phone', 'N/A')}")
                    st.write(f"**Date of Birth:** {form_data.get('date_of_birth', 'N/A')}")
                with col2:
                    st.write(f"**Gender:** {form_data.get('gender', 'N/A')}")
                    st.write(f"**Marital Status:** {form_data.get('marital_status', 'N/A')}")
                    st.write(f"**Education:** {form_data.get('education', 'N/A')}")
                    st.write(f"**Dependents:** {form_data.get('dependents', 'N/A')}")
            
            # Financial Summary
            with st.expander("💰 Financial Details", expanded=True):
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Employment:** {form_data.get('employment_status', 'N/A')}")
                    st.write(f"**Employer:** {form_data.get('employer_name', 'N/A')}")
                    st.write(f"**Years Employed:** {form_data.get('years_employed', 'N/A')}")
                    st.write(f"**Annual Income:** ${form_data.get('annual_income', 0):,}")
                with col2:
                    st.write(f"**Additional Income:** ${form_data.get('additional_income', 0):,}")
                    st.write(f"**Monthly Expenses:** ${form_data.get('monthly_expenses', 0):,}")
                    st.write(f"**Credit Score:** {form_data.get('credit_score', 'N/A')}")
                    if form_data.get('has_existing_loans'):
                        st.write(f"**Monthly Loan Payments:** ${form_data.get('monthly_loan_payments', 0):,}")
            
            # Loan Summary
            with st.expander("🏠 Loan Requirements", expanded=True):
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Loan Type:** {form_data.get('loan_type', 'N/A')}")
                    st.write(f"**Loan Amount:** ${form_data.get('loan_amount', 0):,}")
                    st.write(f"**Loan Term:** {form_data.get('loan_term', 'N/A')} months")
                with col2:
                    st.write(f"**Purpose:** {form_data.get('loan_purpose', 'N/A')}")
                    if form_data.get('collateral_available'):
                        st.write(f"**Collateral:** {form_data.get('collateral_type', 'N/A')}")
                    st.write(f"**Urgent:** {'Yes' if form_data.get('urgent_need') else 'No'}")
            
            # Terms and Conditions
            st.markdown("#### 📜 Terms and Conditions")
            
            agree_terms = st.checkbox(
                "I agree to the terms and conditions",
                help="Please read and agree to our terms and conditions"
            )
            
            agree_privacy = st.checkbox(
                "I agree to the privacy policy",
                help="Please read and agree to our privacy policy"
            )
            
            email_updates = st.checkbox(
                "I would like to receive email updates about my application",
                value=True
            )
            
            # Store agreement status
            form_data['agree_terms'] = agree_terms
            form_data['agree_privacy'] = agree_privacy
            form_data['email_updates'] = email_updates
        
        return form_data
    
    def render_analytics_dashboard(self, analytics_data: Dict[str, Any]) -> None:
        """Render comprehensive analytics dashboard"""
        
        st.markdown("### 📊 Analytics Dashboard")
        
        # Key Metrics Row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_applications = analytics_data.get('total_applications', 0)
            st.metric(
                "Total Applications",
                f"{total_applications:,}",
                delta=f"+{analytics_data.get('new_applications_today', 0)} today"
            )
        
        with col2:
            approval_rate = analytics_data.get('approval_rate', 0)
            st.metric(
                "Approval Rate",
                f"{approval_rate:.1%}",
                delta=f"{analytics_data.get('approval_rate_change', 0):.1%} from last week"
            )
        
        with col3:
            avg_processing_time = analytics_data.get('avg_processing_time', 0)
            st.metric(
                "Avg Processing Time",
                f"{avg_processing_time:.2f}s",
                delta=f"{analytics_data.get('processing_time_change', 0):.2f}s"
            )
        
        with col4:
            model_accuracy = analytics_data.get('model_accuracy', 0)
            st.metric(
                "Model Accuracy",
                f"{model_accuracy:.1%}",
                delta=f"{analytics_data.get('accuracy_change', 0):.1%}"
            )
        
        # Charts Row
        col1, col2 = st.columns(2)
        
        with col1:
            # Application Trends
            st.markdown("#### 📈 Application Trends")
            
            # Mock trend data
            dates = pd.date_range(start='2024-01-01', periods=30, freq='D')
            applications = np.random.randint(10, 50, 30)
            approvals = np.random.randint(5, 30, 30)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=dates,
                y=applications,
                mode='lines+markers',
                name='Total Applications',
                line=dict(color=self.colors['primary'])
            ))
            fig.add_trace(go.Scatter(
                x=dates,
                y=approvals,
                mode='lines+markers',
                name='Approved Applications',
                line=dict(color=self.colors['success'])
            ))
            
            fig.update_layout(
                title="Daily Application Volume",
                xaxis_title="Date",
                yaxis_title="Number of Applications",
                height=400,
                font={'color': self.colors['dark']},
                paper_bgcolor='white',
                plot_bgcolor='white'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Approval Rate by Loan Type
            st.markdown("#### 🏦 Approval Rate by Loan Type")
            
            # Mock data
            loan_types = ['Home Loan', 'Personal Loan', 'Auto Loan', 'Business Loan']
            approval_rates = [0.85, 0.72, 0.78, 0.65]
            
            fig = go.Figure(data=[
                go.Bar(
                    x=loan_types,
                    y=approval_rates,
                    marker_color=[self.colors['success'], self.colors['warning'], 
                                 self.colors['info'], self.colors['danger']],
                    text=[f"{rate:.1%}" for rate in approval_rates],
                    textposition='outside'
                )
            ])
            
            fig.update_layout(
                title="Approval Rate by Loan Type",
                xaxis_title="Loan Type",
                yaxis_title="Approval Rate",
                yaxis_tickformat='.1%',
                height=400,
                font={'color': self.colors['dark']},
                paper_bgcolor='white',
                plot_bgcolor='white'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Risk Distribution
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### ⚠️ Risk Score Distribution")
            
            # Mock risk score data
            risk_scores = np.random.normal(50, 20, 1000)
            risk_scores = np.clip(risk_scores, 0, 100)
            
            fig = go.Figure(data=[
                go.Histogram(
                    x=risk_scores,
                    nbinsx=20,
                    marker_color=self.colors['warning'],
                    opacity=0.7
                )
            ])
            
            fig.update_layout(
                title="Risk Score Distribution",
                xaxis_title="Risk Score",
                yaxis_title="Frequency",
                height=400,
                font={'color': self.colors['dark']},
                paper_bgcolor='white',
                plot_bgcolor='white'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("#### 💰 Loan Amount Distribution")
            
            # Mock loan amount data
            loan_amounts = np.random.lognormal(11, 0.5, 1000)
            loan_amounts = np.clip(loan_amounts, 1000, 1000000)
            
            fig = go.Figure(data=[
                go.Histogram(
                    x=loan_amounts,
                    nbinsx=20,
                    marker_color=self.colors['info'],
                    opacity=0.7
                )
            ])
            
            fig.update_layout(
                title="Loan Amount Distribution",
                xaxis_title="Loan Amount ($)",
                yaxis_title="Frequency",
                height=400,
                font={'color': self.colors['dark']},
                paper_bgcolor='white',
                plot_bgcolor='white'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Model Performance
        st.markdown("#### 🤖 Model Performance Metrics")
        
        # Render model performance chart
        performance_chart = self.render_model_performance_metrics(analytics_data)
        st.plotly_chart(performance_chart, use_container_width=True)


# Convenience functions for easy usage
def render_probability_gauge(probability: float, title: str = "Approval Probability") -> go.Figure:
    """Convenience function to render probability gauge"""
    dashboard = ProfessionalDashboardComponents()
    return dashboard.render_probability_gauge(probability, title)


def render_risk_score_gauge(risk_score: float, title: str = "Risk Score") -> go.Figure:
    """Convenience function to render risk score gauge"""
    dashboard = ProfessionalDashboardComponents()
    return dashboard.render_risk_score_gauge(risk_score, title)


def render_shap_waterfall_chart(explanation_data: Dict[str, Any]) -> go.Figure:
    """Convenience function to render SHAP waterfall chart"""
    dashboard = ProfessionalDashboardComponents()
    return dashboard.render_shap_waterfall_chart(explanation_data)


def render_analytics_dashboard(analytics_data: Dict[str, Any]) -> None:
    """Convenience function to render analytics dashboard"""
    dashboard = ProfessionalDashboardComponents()
    dashboard.render_analytics_dashboard(analytics_data)
