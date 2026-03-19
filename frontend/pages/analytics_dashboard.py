"""
📊 Advanced Analytics Dashboard Page
Comprehensive analytics and insights for loan approval system
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
import os
from datetime import datetime, timedelta
from typing import Dict, List, Any

# Add paths
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from components.ui_components import UIComponents, ChartComponents

def create_advanced_analytics():
    """Create comprehensive analytics dashboard"""
    
    st.markdown('<h1 style="color: #f8fafc; text-shadow: 0 2px 4px rgba(0, 0, 0, 0.5); text-align: center; font-weight: 700;">📊 Advanced Analytics Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color: #e2e8f0; text-shadow: 0 1px 2px rgba(0, 0, 0, 0.3); text-align: center; font-size: 1.1rem;">Comprehensive insights and performance metrics for loan approval system</p>', unsafe_allow_html=True)
    
    # Generate sample data
    data = generate_sample_analytics_data()
    
    # Create tabs for different analytics views
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Overview", "🎯 Risk Analysis", "💰 Financial Insights", 
        "🤖 Model Performance", "📋 Business Metrics"
    ])
    
    with tab1:
        create_overview_analytics(data)
    
    with tab2:
        create_risk_analytics(data)
    
    with tab3:
        create_financial_analytics(data)
    
    with tab4:
        create_model_performance_analytics(data)
    
    with tab5:
        create_business_metrics_analytics(data)

def generate_sample_analytics_data() -> pd.DataFrame:
    """Generate sample analytics data"""
    np.random.seed(42)
    
    n_samples = 1000
    
    data = {
        'ApplicationID': range(1, n_samples + 1),
        'Date': pd.date_range(start='2023-01-01', periods=n_samples, freq='H'),
        'ApplicantIncome': np.random.normal(5000, 2000, n_samples),
        'CoapplicantIncome': np.random.normal(2000, 1500, n_samples),
        'LoanAmount': np.random.normal(200000, 50000, n_samples),
        'Loan_Amount_Term': np.random.choice([60, 120, 180, 240, 300, 360], n_samples),
        'Credit_History': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
        'Gender': np.random.choice(['Male', 'Female'], n_samples),
        'Married': np.random.choice(['Yes', 'No'], n_samples, p=[0.6, 0.4]),
        'Dependents': np.random.choice(['0', '1', '2', '3+'], n_samples),
        'Education': np.random.choice(['Graduate', 'Not Graduate'], n_samples, p=[0.7, 0.3]),
        'Self_Employed': np.random.choice(['No', 'Yes'], n_samples, p=[0.8, 0.2]),
        'Property_Area': np.random.choice(['Urban', 'Semiurban', 'Rural'], n_samples),
        'Loan_Status': np.random.choice([0, 1], n_samples, p=[0.4, 0.6]),
        'ProcessingTime': np.random.normal(24, 8, n_samples),  # hours
        'RiskScore': np.random.uniform(0, 100, n_samples),
        'ApprovalProbability': np.random.uniform(0, 1, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Add calculated fields
    df['TotalIncome'] = df['ApplicantIncome'] + df['CoapplicantIncome']
    df['MonthlyPayment'] = (df['LoanAmount'] * 0.1 / 12) * (1 + 0.1/12) ** df['Loan_Amount_Term'] / ((1 + 0.1/12) ** df['Loan_Amount_Term'] - 1)
    df['DTI_Ratio'] = df['MonthlyPayment'] / df['TotalIncome']
    df['LTI_Ratio'] = df['LoanAmount'] / (df['TotalIncome'] * 12)
    
    # Make loan status correlated with credit history and DTI
    df['Loan_Status'] = np.where(
        (df['Credit_History'] == 1) & (df['DTI_Ratio'] < 0.43),
        np.random.choice([0, 1], n_samples, p=[0.2, 0.8]),
        np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    )
    
    return df

def create_overview_analytics(data: pd.DataFrame):
    """Create overview analytics"""
    st.markdown('<h2 style="color: #f8fafc; text-shadow: 0 2px 4px rgba(0, 0, 0, 0.5); text-align: center; font-weight: 700;">📈 System Overview</h2>', unsafe_allow_html=True)
    
    # Key Performance Indicators
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_apps = len(data)
        UIComponents.metric_card(
            title="Total Applications",
            value=f"{total_apps:,}",
            subtitle="All time",
            icon="📋",
            color="#667eea"
        )
    
    with col2:
        approval_rate = data['Loan_Status'].mean() * 100
        UIComponents.metric_card(
            title="Approval Rate",
            value=f"{approval_rate:.1f}%",
            subtitle="Last 30 days",
            icon="✅",
            color="#10b981",
            delta="+2.3%",
            delta_color="normal"
        )
    
    with col3:
        avg_processing = data['ProcessingTime'].mean()
        UIComponents.metric_card(
            title="Avg Processing Time",
            value=f"{avg_processing:.1f}h",
            subtitle="Per application",
            icon="⏱️",
            color="#f59e0b",
            delta="-1.2h",
            delta_color="normal"
        )
    
    with col4:
        avg_loan = data['LoanAmount'].mean()
        UIComponents.metric_card(
            title="Avg Loan Amount",
            value=f"${avg_loan:,.0f}",
            subtitle="Approved loans",
            icon="💰",
            color="#764ba2",
            delta="+$5,000",
            delta_color="normal"
        )
    
    # Application trends
    st.markdown("### 📊 Application Trends")
    
    # Daily applications
    daily_apps = data.groupby(data['Date'].dt.date).size().reset_index()
    daily_apps.columns = ['Date', 'Applications']
    
    ChartComponents.time_series_chart(
        daily_apps, 'Date', 'Applications',
        "Daily Application Volume"
    )
    
    # Approval funnel
    st.markdown("### 🎯 Application Funnel")
    
    funnel_data = {
        'Received': len(data),
        'Under Review': int(len(data) * 0.8),
        'Approved': len(data[data['Loan_Status'] == 1]),
        'Rejected': len(data[data['Loan_Status'] == 0])
    }
    
    ChartComponents.approval_funnel(funnel_data)
    
    # Geographic distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🌍 Geographic Distribution")
        
        geo_data = data.groupby('Property_Area').size().reset_index()
        geo_data.columns = ['Area', 'Count']
        
        fig = px.pie(
            geo_data, values='Count', names='Area',
            title="Applications by Property Area",
            color_discrete_sequence=['#667eea', '#764ba2', '#f093fb']
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 👥 Demographics")
        
        demo_data = data.groupby(['Gender', 'Education']).size().reset_index()
        demo_data.columns = ['Gender', 'Education', 'Count']
        
        fig = px.bar(
            demo_data, x='Education', y='Count', color='Gender',
            title="Applications by Gender and Education",
            barmode='group',
            color_discrete_map={'Male': '#667eea', 'Female': '#f093fb'}
        )
        st.plotly_chart(fig, use_container_width=True)

def create_risk_analytics(data: pd.DataFrame):
    """Create risk analysis"""
    st.markdown("## 🎯 Risk Analysis")
    
    # Risk distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Risk Score Distribution")
        
        fig = px.histogram(
            data, x='RiskScore', color='Loan_Status',
            title="Risk Score Distribution by Loan Status",
            nbins=30,
            color_discrete_map={0: '#ef4444', 1: '#10b981'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 🎯 Risk Assessment")
        
        avg_risk = data['RiskScore'].mean()
        UIComponents.risk_gauge(
            avg_risk,
            "Average Risk Score"
        )
    
    # Risk factors
    st.markdown("### ⚠️ Risk Factors Analysis")
    
    # Calculate DTI ratio if not present
    if 'DTI_Ratio' not in data.columns:
        data['DTI_Ratio'] = data['LoanAmount'] / (data['TotalIncome'] * 12)  # Annual loan to annual income
    
    # Create risk factors heatmap
    risk_factors = pd.DataFrame({
        'Credit History': data['Credit_History'],
        'High DTI': (data['DTI_Ratio'] > 0.43).astype(int),
        'Self Employed': data['Self_Employed'].isin(['Yes', 'Y']).astype(int),
        'Low Income': (data['TotalIncome'] < 3000).astype(int),
        'Large Loan': (data['LoanAmount'] > 300000).astype(int),
        'Rejected': data['Loan_Status']
    })
    
    correlation_matrix = risk_factors.corr()
    
    ChartComponents.risk_heatmap(
        correlation_matrix,
        "Risk Factors Correlation"
    )
    
    # Risk by category
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🏠 Risk by Property Area")
        
        area_risk = data.groupby('Property_Area')['RiskScore'].mean().reset_index()
        
        fig = px.bar(
            area_risk, x='Property_Area', y='RiskScore',
            title="Average Risk Score by Property Area",
            color='RiskScore',
            color_continuous_scale='RdYlGn_r'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 🎓 Risk by Education")
        
        edu_risk = data.groupby('Education')['RiskScore'].mean().reset_index()
        
        fig = px.bar(
            edu_risk, x='Education', y='RiskScore',
            title="Average Risk Score by Education",
            color='RiskScore',
            color_continuous_scale='RdYlGn_r'
        )
        st.plotly_chart(fig, use_container_width=True)

def create_financial_analytics(data: pd.DataFrame):
    """Create financial analytics"""
    st.markdown("## 💰 Financial Insights")
    
    # Financial metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_loan_volume = data['LoanAmount'].sum()
        UIComponents.metric_card(
            title="Total Loan Volume",
            value=f"${total_loan_volume:,.0f}",
            subtitle="All applications",
            icon="💵",
            color="#10b981"
        )
    
    with col2:
        avg_income = data['TotalIncome'].mean()
        UIComponents.metric_card(
            title="Avg Total Income",
            value=f"${avg_income:,.0f}",
            subtitle="Per applicant",
            icon="💼",
            color="#667eea"
        )
    
    with col3:
        avg_dti = data['DTI_Ratio'].mean()
        UIComponents.metric_card(
            title="Avg DTI Ratio",
            value=f"{avg_dti:.1%}",
            subtitle="Debt-to-income",
            icon="📊",
            color="#f59e0b"
        )
    
    with col4:
        high_value_loans = (data['LoanAmount'] > 300000).sum()
        UIComponents.metric_card(
            title="High Value Loans",
            value=f"{high_value_loans:,}",
            subtitle=">$300,000",
            icon="🏆",
            color="#764ba2"
        )
    
    # Income vs Loan analysis
    st.markdown("### 📈 Income vs Loan Analysis")
    
    fig = px.scatter(
        data, x='TotalIncome', y='LoanAmount',
        color='Loan_Status',
        size='RiskScore',
        hover_data=['ApplicantIncome', 'CoapplicantIncome', 'DTI_Ratio'],
        title="Income vs Loan Amount Analysis",
        color_discrete_map={0: '#ef4444', 1: '#10b981'},
        height=500
    )
    
    # Add reference lines
    fig.add_hline(y=300000, line_dash="dash", annotation_text="High Value Loan Threshold")
    fig.add_vline(x=5000, line_dash="dash", annotation_text="Avg Income Threshold")
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Financial ratios analysis
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 DTI Ratio Distribution")
        
        fig = px.histogram(
            data, x='DTI_Ratio', color='Loan_Status',
            title="DTI Ratio Distribution",
            nbins=30,
            color_discrete_map={0: '#ef4444', 1: '#10b981'}
        )
        fig.add_vline(x=0.43, line_dash="dash", annotation_text="DTI Threshold")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📈 LTI Ratio Distribution")
        
        fig = px.histogram(
            data, x='LTI_Ratio', color='Loan_Status',
            title="LTI Ratio Distribution",
            nbins=30,
            color_discrete_map={0: '#ef4444', 1: '#10b981'}
        )
        fig.add_vline(x=4.0, line_dash="dash", annotation_text="LTI Threshold")
        st.plotly_chart(fig, use_container_width=True)
    
    # Portfolio analysis
    st.markdown("### 🏦 Portfolio Analysis")
    
    portfolio_data = data[data['Loan_Status'] == 1].copy()
    
    if len(portfolio_data) > 0:
        # Loan amount distribution
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(
                portfolio_data, x='LoanAmount',
                title="Approved Loan Amount Distribution",
                nbins=30,
                color_discrete_sequence=['#10b981']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Monthly payment distribution
            fig = px.histogram(
                portfolio_data, x='MonthlyPayment',
                title="Monthly Payment Distribution",
                nbins=30,
                color_discrete_sequence=['#667eea']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Portfolio summary
        st.markdown("### 📊 Portfolio Summary")
        
        portfolio_summary = {
            'Total Loans': len(portfolio_data),
            'Total Value': portfolio_data['LoanAmount'].sum(),
            'Avg Loan Size': portfolio_data['LoanAmount'].mean(),
            'Avg Monthly Payment': portfolio_data['MonthlyPayment'].sum() / len(portfolio_data),
            'Total Monthly Revenue': portfolio_data['MonthlyPayment'].sum()
        }
        
        summary_df = pd.DataFrame(list(portfolio_summary.items()), columns=['Metric', 'Value'])
        summary_df['Value'] = summary_df['Value'].apply(lambda x: f"${x:,.0f}" if isinstance(x, (int, float)) and x > 1000 else f"{x:,.0f}")
        
        UIComponents.data_table_with_style(summary_df, "Portfolio Metrics")

def create_model_performance_analytics(data: pd.DataFrame):
    """Create model performance analytics"""
    st.markdown("## 🤖 Model Performance")
    
    # Generate synthetic model performance data
    models = ['Logistic Regression', 'Random Forest', 'XGBoost', 'LightGBM', 'Neural Network']
    
    metrics = {
        'Accuracy': np.random.uniform(0.75, 0.90, len(models)),
        'Precision': np.random.uniform(0.70, 0.88, len(models)),
        'Recall': np.random.uniform(0.72, 0.92, len(models)),
        'F1 Score': np.random.uniform(0.73, 0.89, len(models)),
        'ROC AUC': np.random.uniform(0.78, 0.94, len(models))
    }
    
    # Model comparison chart
    st.markdown("### 📊 Model Performance Comparison")
    
    fig = go.Figure()
    
    colors = ['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe']
    
    for i, (metric, values) in enumerate(metrics.items()):
        fig.add_trace(go.Bar(
            name=metric,
            x=models,
            y=values,
            text=[f"{v:.3f}" for v in values],
            textposition='auto',
            marker_color=colors[i % len(colors)]
        ))
    
    fig.update_layout(
        title="Model Performance Metrics Comparison",
        xaxis_title="Models",
        yaxis_title="Score",
        barmode='group',
        height=500,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance
    st.markdown("### 🎯 Feature Importance")
    
    feature_importance = {
        'Credit History': 0.25,
        'Applicant Income': 0.18,
        'Loan Amount': 0.15,
        'DTI Ratio': 0.12,
        'Loan Term': 0.10,
        'Coapplicant Income': 0.08,
        'Property Area': 0.06,
        'Education': 0.04,
        'Married': 0.02
    }
    
    UIComponents.feature_importance_chart(
        feature_importance,
        "Top Feature Importance"
    )
    
    # Prediction confidence analysis
    st.markdown("### 🎯 Prediction Confidence Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Confidence distribution
        fig = px.histogram(
            data, x='ApprovalProbability', color='Loan_Status',
            title="Prediction Confidence Distribution",
            nbins=30,
            color_discrete_map={0: '#ef4444', 1: '#10b981'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Confidence vs Accuracy
        confidence_bins = pd.cut(data['ApprovalProbability'], bins=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
        confidence_accuracy = data.groupby(confidence_bins)['Loan_Status'].mean()
        
        fig = px.bar(
            x=confidence_accuracy.index,
            y=confidence_accuracy.values,
            title="Confidence vs Actual Accuracy",
            color=confidence_accuracy.values,
            color_continuous_scale='RdYlGn'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Model performance over time
    st.markdown("### 📈 Model Performance Over Time")
    
    # Generate time series performance data
    dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='M')
    performance_over_time = pd.DataFrame({
        'Date': dates,
        'Accuracy': np.random.uniform(0.75, 0.90, len(dates)),
        'Precision': np.random.uniform(0.70, 0.88, len(dates)),
        'Recall': np.random.uniform(0.72, 0.92, len(dates))
    })
    
    ChartComponents.time_series_chart(
        performance_over_time, 'Date', 'Accuracy',
        "Model Accuracy Over Time"
    )

def create_business_metrics_analytics(data: pd.DataFrame):
    """Create business metrics analytics"""
    st.markdown("## 📋 Business Metrics")
    
    # Business KPIs
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        conversion_rate = data['Loan_Status'].mean() * 100
        UIComponents.metric_card(
            title="Conversion Rate",
            value=f"{conversion_rate:.1f}%",
            subtitle="Applications to approvals",
            icon="📈",
            color="#10b981",
            delta="+1.2%",
            delta_color="normal"
        )
    
    with col2:
        avg_processing_cost = 150  # Assumed cost per application
        total_cost = len(data) * avg_processing_cost
        UIComponents.metric_card(
            title="Processing Cost",
            value=f"${total_cost:,.0f}",
            subtitle="Total processing cost",
            icon="💸",
            color="#ef4444"
        )
    
    with col3:
        revenue_per_loan = 5000  # Assumed revenue per approved loan
        total_revenue = len(data[data['Loan_Status'] == 1]) * revenue_per_loan
        UIComponents.metric_card(
            title="Total Revenue",
            value=f"${total_revenue:,.0f}",
            subtitle="From approved loans",
            icon="💰",
            color="#10b981",
            delta="+$50,000",
            delta_color="normal"
        )
    
    with col4:
        roi = (total_revenue - total_cost) / total_cost * 100
        UIComponents.metric_card(
            title="ROI",
            value=f"{roi:.1f}%",
            subtitle="Return on investment",
            icon="📊",
            color="#667eea",
            delta="+5.2%",
            delta_color="normal"
        )
    
    # Customer segments
    st.markdown("### 👥 Customer Segmentation")
    
    # Create customer segments based on income and loan amount
    data['Income_Segment'] = pd.cut(
        data['TotalIncome'], 
        bins=[0, 3000, 6000, 10000, float('inf')],
        labels=['Low Income', 'Medium Income', 'High Income', 'Very High Income']
    )
    
    data['Loan_Segment'] = pd.cut(
        data['LoanAmount'],
        bins=[0, 100000, 200000, 300000, float('inf')],
        labels=['Small Loan', 'Medium Loan', 'Large Loan', 'Very Large Loan']
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Income segment analysis
        income_segment_data = data.groupby('Income_Segment').agg({
            'Loan_Status': ['count', 'mean'],
            'LoanAmount': 'mean'
        }).round(2)
        
        income_segment_data.columns = ['Count', 'Approval Rate', 'Avg Loan Amount']
        income_segment_data['Approval Rate'] = income_segment_data['Approval Rate'] * 100
        
        st.markdown("#### 💰 Income Segment Analysis")
        UIComponents.data_table_with_style(
            income_segment_data,
            height=300
        )
    
    with col2:
        # Loan segment analysis
        loan_segment_data = data.groupby('Loan_Segment').agg({
            'Loan_Status': ['count', 'mean'],
            'TotalIncome': 'mean'
        }).round(2)
        
        loan_segment_data.columns = ['Count', 'Approval Rate', 'Avg Income']
        loan_segment_data['Approval Rate'] = loan_segment_data['Approval Rate'] * 100
        
        st.markdown("#### 🏦 Loan Segment Analysis")
        UIComponents.data_table_with_style(
            loan_segment_data,
            height=300
        )
    
    # Processing efficiency
    st.markdown("### ⚡ Processing Efficiency")
    
    # Processing time analysis
    col1, col2 = st.columns(2)
    
    with col1:
        # Processing time distribution
        fig = px.histogram(
            data, x='ProcessingTime',
            title="Processing Time Distribution",
            nbins=30,
            color_discrete_sequence=['#667eea']
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Processing time by status
        processing_by_status = data.groupby('Loan_Status')['ProcessingTime'].mean()
        
        fig = px.bar(
            x=['Rejected', 'Approved'],
            y=processing_by_status.values,
            title="Avg Processing Time by Status",
            color=['#ef4444', '#10b981']
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Business recommendations
    st.markdown("### 💡 Business Insights & Recommendations")
    
    insights = [
        "📈 Applications from high-income customers have 85% approval rate",
        "💰 Large loans (>300k) require additional manual review",
        "⚡ Processing time can be reduced by 30% with automation",
        "🎯 Focus on medium-income segment for growth opportunities",
        "📊 Credit history remains the strongest predictor of approval",
        "🏆 Improve customer experience by reducing processing time to <12h"
    ]
    
    for insight in insights:
        UIComponents.alert_message(insight, "info", "💡")

def main():
    """Main function for analytics dashboard"""
    create_advanced_analytics()

if __name__ == "__main__":
    main()
