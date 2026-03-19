"""
📊 Real-Time Monitoring Dashboard
Live monitoring of loan approval system performance and metrics
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import json
from datetime import datetime, timedelta
import sys
import os
from typing import Dict, List, Any
import random

# Add paths
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'components'))

from components.ui_components import UIComponents, ChartComponents

def create_real_time_monitoring():
    """Create real-time monitoring dashboard"""
    
    st.markdown('<h1 style="color: #f8fafc; text-shadow: 0 2px 4px rgba(0, 0, 0, 0.5); text-align: center; font-weight: 700;">📊 Real-Time Monitoring Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color: #e2e8f0; text-shadow: 0 1px 2px rgba(0, 0, 0, 0.3); text-align: center; font-size: 1.1rem;">Live monitoring of loan approval system performance and key metrics</p>', unsafe_allow_html=True)
    
    # Auto-refresh controls
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col1:
        auto_refresh = st.checkbox("🔄 Auto Refresh", value=True)
    
    with col2:
        if auto_refresh:
            refresh_interval = st.slider("Refresh Interval (seconds)", 5, 60, 10)
    
    with col3:
        if st.button("🔄 Refresh Now", use_container_width=True):
            st.experimental_rerun()
    
    # Generate real-time data
    current_time = datetime.now()
    real_time_data = generate_real_time_data(current_time)
    
    # Key metrics display
    display_real_time_metrics(real_time_data)
    
    # Create monitoring sections
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Live Metrics", "🎯 Application Flow", "⚡ System Performance", 
        "🚨 Alerts", "📊 Historical Trends"
    ])
    
    with tab1:
        create_live_metrics_section(real_time_data)
    
    with tab2:
        create_application_flow_section(real_time_data)
    
    with tab3:
        create_system_performance_section(real_time_data)
    
    with tab4:
        create_alerts_section(real_time_data)
    
    with tab5:
        create_historical_trends_section(real_time_data)
    
    # Auto-refresh
    if auto_refresh:
        time.sleep(refresh_interval)
        st.experimental_rerun()

def generate_real_time_data(current_time: datetime) -> Dict:
    """Generate real-time monitoring data"""
    # Simulate real-time data with some randomness
    base_time = current_time - timedelta(hours=24)
    
    # Generate time series data
    timestamps = pd.date_range(start=base_time, end=current_time, freq='5min')
    
    # Application metrics
    applications_per_minute = np.random.poisson(2, len(timestamps))
    approval_rate = np.random.normal(0.65, 0.05, len(timestamps))
    approval_rate = np.clip(approval_rate, 0.4, 0.9)
    
    # System performance metrics
    response_time = np.random.normal(150, 30, len(timestamps))
    response_time = np.clip(response_time, 50, 500)
    
    cpu_usage = np.random.normal(45, 15, len(timestamps))
    cpu_usage = np.clip(cpu_usage, 10, 90)
    
    memory_usage = np.random.normal(60, 10, len(timestamps))
    memory_usage = np.clip(memory_usage, 30, 85)
    
    # Error rates
    error_rate = np.random.exponential(0.02, len(timestamps))
    error_rate = np.clip(error_rate, 0, 0.1)
    
    # Queue metrics
    queue_length = np.random.poisson(5, len(timestamps))
    queue_length = np.clip(queue_length, 0, 20)
    
    # Model confidence
    model_confidence = np.random.normal(0.75, 0.1, len(timestamps))
    model_confidence = np.clip(model_confidence, 0.5, 0.95)
    
    return {
        'timestamps': timestamps,
        'applications_per_minute': applications_per_minute,
        'approval_rate': approval_rate,
        'response_time': response_time,
        'cpu_usage': cpu_usage,
        'memory_usage': memory_usage,
        'error_rate': error_rate,
        'queue_length': queue_length,
        'model_confidence': model_confidence,
        'current_time': current_time,
        'total_today': np.sum(applications_per_minute),
        'approved_today': int(np.sum(applications_per_minute * approval_rate)),
        'avg_response_time': np.mean(response_time),
        'current_cpu': cpu_usage[-1],
        'current_memory': memory_usage[-1],
        'current_queue': queue_length[-1],
        'current_error_rate': error_rate[-1]
    }

def display_real_time_metrics(data: Dict):
    """Display real-time key metrics"""
    
    # Calculate current metrics
    current_approval_rate = data['approved_today'] / data['total_today'] if data['total_today'] > 0 else 0
    
    # Create metric cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        UIComponents.metric_card(
            title="Applications Today",
            value=f"{data['total_today']:,}",
            subtitle="Total received",
            icon="📋",
            color="#667eea"
        )
    
    with col2:
        UIComponents.metric_card(
            title="Approval Rate",
            value=f"{current_approval_rate:.1%}",
            subtitle="Today's rate",
            icon="✅",
            color="#10b981"
        )
    
    with col3:
        UIComponents.metric_card(
            title="Avg Response Time",
            value=f"{data['avg_response_time']:.0f}ms",
            subtitle="System response",
            icon="⚡",
            color="#f59e0b"
        )
    
    with col4:
        UIComponents.metric_card(
            title="System Health",
            value="Good",
            subtitle="Overall status",
            icon="🟢",
            color="#10b981"
        )
    
    # System performance indicators
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        cpu_color = "#10b981" if data['current_cpu'] < 70 else "#f59e0b" if data['current_cpu'] < 85 else "#ef4444"
        UIComponents.metric_card(
            title="CPU Usage",
            value=f"{data['current_cpu']:.1f}%",
            subtitle="Current usage",
            icon="💻",
            color=cpu_color
        )
    
    with col2:
        memory_color = "#10b981" if data['current_memory'] < 70 else "#f59e0b" if data['current_memory'] < 85 else "#ef4444"
        UIComponents.metric_card(
            title="Memory Usage",
            value=f"{data['current_memory']:.1f}%",
            subtitle="Current usage",
            icon="🧠",
            color=memory_color
        )
    
    with col3:
        queue_color = "#10b981" if data['current_queue'] < 10 else "#f59e0b" if data['current_queue'] < 15 else "#ef4444"
        UIComponents.metric_card(
            title="Queue Length",
            value=f"{data['current_queue']}",
            subtitle="Pending requests",
            icon="⏳",
            color=queue_color
        )
    
    with col4:
        error_color = "#10b981" if data['current_error_rate'] < 0.01 else "#f59e0b" if data['current_error_rate'] < 0.05 else "#ef4444"
        UIComponents.metric_card(
            title="Error Rate",
            value=f"{data['current_error_rate']:.2%}",
            subtitle="Current error rate",
            icon="🚨",
            color=error_color
        )

def create_live_metrics_section(data: Dict):
    """Create live metrics section"""
    st.markdown("## 📈 Live Application Metrics")
    
    # Application volume chart
    col1, col2 = st.columns(2)
    
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=data['timestamps'],
            y=data['applications_per_minute'],
            mode='lines+markers',
            name='Applications/min',
            line=dict(color='#667eea', width=2),
            marker=dict(size=4)
        ))
        
        fig.update_layout(
            title="Application Volume (Last 24 Hours)",
            xaxis_title="Time",
            yaxis_title="Applications per Minute",
            height=300,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=data['timestamps'],
            y=data['approval_rate'],
            mode='lines+markers',
            name='Approval Rate',
            line=dict(color='#10b981', width=2),
            marker=dict(size=4),
            fill='tonexty',
            fillcolor='rgba(16, 185, 129, 0.2)'
        ))
        
        fig.update_layout(
            title="Approval Rate (Last 24 Hours)",
            xaxis_title="Time",
            yaxis_title="Approval Rate",
            yaxis=dict(tickformat='.0%'),
            height=300,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Response time and error rate
    col1, col2 = st.columns(2)
    
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=data['timestamps'],
            y=data['response_time'],
            mode='lines+markers',
            name='Response Time',
            line=dict(color='#f59e0b', width=2),
            marker=dict(size=4)
        ))
        
        fig.add_hline(y=200, line_dash="dash", annotation_text="Target: 200ms")
        
        fig.update_layout(
            title="Response Time (Last 24 Hours)",
            xaxis_title="Time",
            yaxis_title="Response Time (ms)",
            height=300,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=data['timestamps'],
            y=data['error_rate'],
            mode='lines+markers',
            name='Error Rate',
            line=dict(color='#ef4444', width=2),
            marker=dict(size=4)
        ))
        
        fig.add_hline(y=0.05, line_dash="dash", annotation_text="Target: <5%")
        
        fig.update_layout(
            title="Error Rate (Last 24 Hours)",
            xaxis_title="Time",
            yaxis_title="Error Rate",
            yaxis=dict(tickformat='.1%'),
            height=300,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)

def create_application_flow_section(data: Dict):
    """Create application flow section"""
    st.markdown("## 🎯 Application Flow Analysis")
    
    # Funnel analysis
    st.markdown("### 📊 Application Funnel")
    
    funnel_data = {
        'Received': data['total_today'],
        'Processing': int(data['total_today'] * 0.8),
        'Under Review': int(data['total_today'] * 0.6),
        'Approved': data['approved_today'],
        'Rejected': data['total_today'] - data['approved_today']
    }
    
    ChartComponents.approval_funnel(funnel_data)
    
    # Processing stages
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### ⏱️ Processing Stages")
        
        # Simulate processing stages data
        stages = ['Received', 'Validation', 'Credit Check', 'Risk Assessment', 'Decision', 'Completed']
        stage_times = [5, 15, 30, 45, 10, 5]  # Average time in seconds
        
        fig = go.Figure(data=[
            go.Bar(
                x=stages,
                y=stage_times,
                marker_color=['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe', '#00f2fe'],
                text=[f"{t}s" for t in stage_times],
                textposition='auto'
            )
        ])
        
        fig.update_layout(
            title="Average Processing Time by Stage",
            xaxis_title="Processing Stage",
            yaxis_title="Time (seconds)",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📈 Queue Analysis")
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=data['timestamps'],
            y=data['queue_length'],
            mode='lines+markers',
            name='Queue Length',
            line=dict(color='#764ba2', width=2),
            marker=dict(size=4),
            fill='tonexty',
            fillcolor='rgba(118, 75, 162, 0.2)'
        ))
        
        fig.update_layout(
            title="Queue Length Over Time",
            xaxis_title="Time",
            yaxis_title="Number in Queue",
            height=400,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Model performance
    st.markdown("### 🤖 Model Performance")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=data['timestamps'],
            y=data['model_confidence'],
            mode='lines+markers',
            name='Model Confidence',
            line=dict(color='#667eea', width=2),
            marker=dict(size=4)
        ))
        
        fig.update_layout(
            title="Model Confidence Over Time",
            xaxis_title="Time",
            yaxis_title="Confidence Score",
            yaxis=dict(range=[0.5, 1.0]),
            height=300,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Model accuracy by confidence bucket
        confidence_buckets = pd.cut(data['model_confidence'], bins=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
        accuracy_by_confidence = np.random.uniform(0.6, 0.95, 5)  # Simulated accuracy
        
        fig = go.Figure(data=[
            go.Bar(
                x=confidence_buckets.categories,
                y=accuracy_by_confidence,
                marker_color=['#ef4444', '#f59e0b', '#667eea', '#10b981', '#059669'],
                text=[f"{a:.1%}" for a in accuracy_by_confidence],
                textposition='auto'
            )
        ])
        
        fig.update_layout(
            title="Model Accuracy by Confidence Level",
            xaxis_title="Confidence Bucket",
            yaxis_title="Accuracy",
            yaxis=dict(tickformat='.0%'),
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)

def create_system_performance_section(data: Dict):
    """Create system performance section"""
    st.markdown("## ⚡ System Performance")
    
    # Resource usage
    col1, col2 = st.columns(2)
    
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=data['timestamps'],
            y=data['cpu_usage'],
            mode='lines+markers',
            name='CPU Usage',
            line=dict(color='#667eea', width=2),
            marker=dict(size=4)
        ))
        
        fig.add_hline(y=80, line_dash="dash", annotation_text="Warning: 80%")
        fig.add_hline(y=90, line_dash="dash", annotation_text="Critical: 90%")
        
        fig.update_layout(
            title="CPU Usage (Last 24 Hours)",
            xaxis_title="Time",
            yaxis_title="CPU Usage (%)",
            yaxis=dict(range=[0, 100]),
            height=300,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=data['timestamps'],
            y=data['memory_usage'],
            mode='lines+markers',
            name='Memory Usage',
            line=dict(color='#764ba2', width=2),
            marker=dict(size=4)
        ))
        
        fig.add_hline(y=80, line_dash="dash", annotation_text="Warning: 80%")
        fig.add_hline(y=90, line_dash="dash", annotation_text="Critical: 90%")
        
        fig.update_layout(
            title="Memory Usage (Last 24 Hours)",
            xaxis_title="Time",
            yaxis_title="Memory Usage (%)",
            yaxis=dict(range=[0, 100]),
            height=300,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Performance metrics
    st.markdown("### 📊 Performance Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        # Calculate uptime (simulated)
        uptime = 99.9
        UIComponents.metric_card(
            title="System Uptime",
            value=f"{uptime:.1f}%",
            subtitle="Last 30 days",
            icon="⏰",
            color="#10b981"
        )
    
    with col2:
        # Calculate throughput
        throughput = data['total_today'] / 24  # per hour
        UIComponents.metric_card(
            title="Throughput",
            value=f"{throughput:.1f}/hr",
            subtitle="Applications processed",
            icon="🚀",
            color="#667eea"
        )
    
    with col3:
        # Calculate availability
        availability = 99.5
        UIComponents.metric_card(
            title="Availability",
            value=f"{availability:.1f}%",
            subtitle="Service availability",
            icon="✅",
            color="#10b981"
        )
    
    with col4:
        # Calculate SLA compliance
        sla_compliance = 98.2
        UIComponents.metric_card(
            title="SLA Compliance",
            value=f"{sla_compliance:.1f}%",
            subtitle="Service level agreement",
            icon="📋",
            color="#f59e0b"
        )
    
    # Detailed performance breakdown
    st.markdown("### 🔍 Detailed Performance Breakdown")
    
    # Create performance heatmap
    performance_data = {
        'Response Time': np.random.uniform(0.7, 0.95, 24),
        'Throughput': np.random.uniform(0.8, 0.98, 24),
        'Error Rate': np.random.uniform(0.9, 0.99, 24),
        'Resource Usage': np.random.uniform(0.6, 0.9, 24)
    }
    
    performance_df = pd.DataFrame(performance_data, index=[f"Hour {i}" for i in range(24)])
    
    ChartComponents.risk_heatmap(
        performance_df.T,
        "Performance Score by Hour (0-1)"
    )

def create_alerts_section(data: Dict):
    """Create alerts section"""
    st.markdown("## 🚨 System Alerts")
    
    # Generate alerts based on current metrics
    alerts = generate_alerts(data)
    
    if alerts:
        for alert in alerts:
            alert_type = alert['type']
            alert_message = alert['message']
            alert_time = alert['time']
            alert_icon = alert['icon']
            
            if alert_type == 'critical':
                UIComponents.alert_message(
                    f"🚨 **CRITICAL**: {alert_message} (Time: {alert_time})",
                    "error", alert_icon
                )
            elif alert_type == 'warning':
                UIComponents.alert_message(
                    f"⚠️ **WARNING**: {alert_message} (Time: {alert_time})",
                    "warning", alert_icon
                )
            else:
                UIComponents.alert_message(
                    f"ℹ️ **INFO**: {alert_message} (Time: {alert_time})",
                    "info", alert_icon
                )
    else:
        UIComponents.status_card(
            "All Systems Operational",
            "No alerts detected. All systems are functioning normally.",
            ["CPU usage normal", "Memory usage optimal", "Error rates low"],
            "✅", "#10b981"
        )
    
    # Alert statistics
    st.markdown("### 📊 Alert Statistics")
    
    # Generate alert history
    alert_history = generate_alert_history()
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Alert by type
        alert_counts = {
            'Critical': len([a for a in alert_history if a['type'] == 'critical']),
            'Warning': len([a for a in alert_history if a['type'] == 'warning']),
            'Info': len([a for a in alert_history if a['type'] == 'info'])
        }
        
        ChartComponents.comparison_chart(
            alert_counts,
            "Alerts by Type (Last 24 Hours)"
        )
    
    with col2:
        # Alert timeline
        alert_df = pd.DataFrame(alert_history)
        if not alert_df.empty:
            alert_df['time'] = pd.to_datetime(alert_df['time'])
            
            fig = px.scatter(
                alert_df, x='time', y='type',
                color='type',
                title="Alert Timeline",
                color_discrete_map={
                    'critical': '#ef4444',
                    'warning': '#f59e0b',
                    'info': '#667eea'
                }
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    # Alert configuration
    st.markdown("### ⚙️ Alert Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Alert Thresholds**")
        
        cpu_threshold = st.slider("CPU Alert Threshold (%)", 70, 95, 85)
        memory_threshold = st.slider("Memory Alert Threshold (%)", 70, 95, 85)
        response_time_threshold = st.slider("Response Time Alert (ms)", 200, 1000, 500)
        error_rate_threshold = st.slider("Error Rate Alert (%)", 1, 10, 5)
    
    with col2:
        st.markdown("**Notification Settings**")
        
        email_alerts = st.checkbox("Email Notifications", value=True)
        sms_alerts = st.checkbox("SMS Alerts", value=False)
        slack_alerts = st.checkbox("Slack Notifications", value=True)
        
        if st.button("💾 Save Alert Settings", use_container_width=True):
            st.success("✅ Alert settings saved!")

def create_historical_trends_section(data: Dict):
    """Create historical trends section"""
    st.markdown("## 📊 Historical Trends")
    
    # Generate historical data
    historical_data = generate_historical_data()
    
    # Application trends
    col1, col2 = st.columns(2)
    
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=historical_data['dates'],
            y=historical_data['daily_applications'],
            mode='lines+markers',
            name='Daily Applications',
            line=dict(color='#667eea', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=historical_data['dates'],
            y=historical_data['moving_avg'],
            mode='lines',
            name='7-Day Moving Average',
            line=dict(color='#764ba2', width=2, dash='dash')
        ))
        
        fig.update_layout(
            title="Application Volume Trend (Last 30 Days)",
            xaxis_title="Date",
            yaxis_title="Number of Applications",
            height=350
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=historical_data['dates'],
            y=historical_data['approval_rates'],
            mode='lines+markers',
            name='Approval Rate',
            line=dict(color='#10b981', width=2)
        ))
        
        fig.add_hline(y=0.65, line_dash="dash", annotation_text="Target: 65%")
        
        fig.update_layout(
            title="Approval Rate Trend (Last 30 Days)",
            xaxis_title="Date",
            yaxis_title="Approval Rate",
            yaxis=dict(tickformat='.0%'),
            height=350
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Performance trends
    st.markdown("### 📈 Performance Trends")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=historical_data['dates'],
            y=historical_data['avg_response_times'],
            mode='lines+markers',
            name='Avg Response Time',
            line=dict(color='#f59e0b', width=2)
        ))
        
        fig.update_layout(
            title="Response Time Trend (Last 30 Days)",
            xaxis_title="Date",
            yaxis_title="Response Time (ms)",
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=historical_data['dates'],
            y=historical_data['system_uptime'],
            mode='lines+markers',
            name='System Uptime',
            line=dict(color='#10b981', width=2)
        ))
        
        fig.update_layout(
            title="System Uptime Trend (Last 30 Days)",
            xaxis_title="Date",
            yaxis_title="Uptime (%)",
            yaxis=dict(range=[95, 100]),
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Summary statistics
    st.markdown("### 📋 Summary Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_applications = np.sum(historical_data['daily_applications'])
        UIComponents.metric_card(
            title="Total Applications (30d)",
            value=f"{total_applications:,}",
            subtitle="Last 30 days",
            icon="📋",
            color="#667eea"
        )
    
    with col2:
        avg_approval_rate = np.mean(historical_data['approval_rates'])
        UIComponents.metric_card(
            title="Avg Approval Rate",
            value=f"{avg_approval_rate:.1%}",
            subtitle="Last 30 days",
            icon="✅",
            color="#10b981"
        )
    
    with col3:
        avg_response_time = np.mean(historical_data['avg_response_times'])
        UIComponents.metric_card(
            title="Avg Response Time",
            value=f"{avg_response_time:.0f}ms",
            subtitle="Last 30 days",
            icon="⚡",
            color="#f59e0b"
        )
    
    with col4:
        avg_uptime = np.mean(historical_data['system_uptime'])
        UIComponents.metric_card(
            title="Avg Uptime",
            value=f"{avg_uptime:.2f}%",
            subtitle="Last 30 days",
            icon="🟢",
            color="#10b981"
        )

# Helper functions
def generate_alerts(data: Dict) -> List[Dict]:
    """Generate alerts based on current metrics"""
    alerts = []
    current_time = data['current_time'].strftime("%H:%M:%S")
    
    # CPU alerts
    if data['current_cpu'] > 90:
        alerts.append({
            'type': 'critical',
            'message': f"CPU usage is critically high at {data['current_cpu']:.1f}%",
            'time': current_time,
            'icon': '🔥'
        })
    elif data['current_cpu'] > 80:
        alerts.append({
            'type': 'warning',
            'message': f"CPU usage is high at {data['current_cpu']:.1f}%",
            'time': current_time,
            'icon': '⚠️'
        })
    
    # Memory alerts
    if data['current_memory'] > 90:
        alerts.append({
            'type': 'critical',
            'message': f"Memory usage is critically high at {data['current_memory']:.1f}%",
            'time': current_time,
            'icon': '🧠'
        })
    elif data['current_memory'] > 80:
        alerts.append({
            'type': 'warning',
            'message': f"Memory usage is high at {data['current_memory']:.1f}%",
            'time': current_time,
            'icon': '⚠️'
        })
    
    # Queue alerts
    if data['current_queue'] > 15:
        alerts.append({
            'type': 'critical',
            'message': f"Queue length is critically high at {data['current_queue']} items",
            'time': current_time,
            'icon': '⏳'
        })
    elif data['current_queue'] > 10:
        alerts.append({
            'type': 'warning',
            'message': f"Queue length is high at {data['current_queue']} items",
            'time': current_time,
            'icon': '⚠️'
        })
    
    # Error rate alerts
    if data['current_error_rate'] > 0.05:
        alerts.append({
            'type': 'critical',
            'message': f"Error rate is critically high at {data['current_error_rate']:.2%}",
            'time': current_time,
            'icon': '🚨'
        })
    elif data['current_error_rate'] > 0.02:
        alerts.append({
            'type': 'warning',
            'message': f"Error rate is elevated at {data['current_error_rate']:.2%}",
            'time': current_time,
            'icon': '⚠️'
        })
    
    # Response time alerts
    avg_response = data['avg_response_time']
    if avg_response > 500:
        alerts.append({
            'type': 'warning',
            'message': f"Average response time is high at {avg_response:.0f}ms",
            'time': current_time,
            'icon': '⏱️'
        })
    
    return alerts

def generate_alert_history() -> List[Dict]:
    """Generate alert history for the last 24 hours"""
    alerts = []
    current_time = datetime.now()
    
    # Generate random alerts
    for i in range(10):
        alert_time = current_time - timedelta(hours=random.randint(1, 24))
        alert_types = ['critical', 'warning', 'info']
        alert_type = random.choice(alert_types)
        
        messages = {
            'critical': [
                "CPU usage critically high",
                "Memory usage critically high",
                "Queue length critically high",
                "Error rate critically high"
            ],
            'warning': [
                "CPU usage elevated",
                "Memory usage elevated",
                "Queue length elevated",
                "Response time elevated"
            ],
            'info': [
                "System backup completed",
                "Performance optimization applied",
                "Cache cleared successfully"
            ]
        }
        
        alerts.append({
            'time': alert_time.strftime("%H:%M:%S"),
            'type': alert_type,
            'message': random.choice(messages[alert_type])
        })
    
    return sorted(alerts, key=lambda x: x['time'], reverse=True)

def generate_historical_data() -> Dict:
    """Generate historical data for the last 30 days"""
    dates = pd.date_range(start=datetime.now() - timedelta(days=30), end=datetime.now(), freq='D')
    
    # Generate realistic trends with some randomness
    base_applications = 100
    trend = np.linspace(0, 20, len(dates))  # Upward trend
    seasonal = 10 * np.sin(np.linspace(0, 4*np.pi, len(dates)))  # Seasonal pattern
    noise = np.random.normal(0, 15, len(dates))  # Random noise
    
    daily_applications = base_applications + trend + seasonal + noise
    daily_applications = np.clip(daily_applications, 50, 200).astype(int)
    
    # Approval rates with some correlation to volume
    base_approval_rate = 0.65
    approval_noise = np.random.normal(0, 0.05, len(dates))
    approval_rates = base_approval_rate - (daily_applications - np.mean(daily_applications)) / 1000 + approval_noise
    approval_rates = np.clip(approval_rates, 0.4, 0.9)
    
    # Response times
    base_response_time = 150
    response_noise = np.random.normal(0, 30, len(dates))
    avg_response_times = base_response_time + response_noise + (daily_applications - np.mean(daily_applications)) / 10
    avg_response_times = np.clip(avg_response_times, 50, 500)
    
    # System uptime (high with occasional dips)
    system_uptime = np.random.uniform(99.0, 99.9, len(dates))
    
    # Moving average
    moving_avg = pd.Series(daily_applications).rolling(window=7, center=True).mean().fillna(method='bfill').fillna(method='ffill')
    
    return {
        'dates': dates,
        'daily_applications': daily_applications,
        'moving_avg': moving_avg,
        'approval_rates': approval_rates,
        'avg_response_times': avg_response_times,
        'system_uptime': system_uptime
    }

def main():
    """Main function for real-time monitoring"""
    create_real_time_monitoring()

if __name__ == "__main__":
    main()
