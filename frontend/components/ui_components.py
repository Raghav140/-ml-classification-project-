"""
🎨 Enhanced UI Components for Streamlit Frontend
Reusable components for beautiful and interactive interfaces
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import time

class UIComponents:
    """Collection of enhanced UI components"""
    
    @staticmethod
    def metric_card(title: str, value: str, subtitle: str = None, 
                   color: str = "#667eea", icon: str = None, 
                   delta: str = None, delta_color: str = "normal"):
        """
        Create an enhanced metric card with modern styling
        
        Args:
            title: Card title
            value: Main value to display
            subtitle: Optional subtitle
            color: Theme color
            icon: Optional icon (emoji)
            delta: Optional delta value
            delta_color: Color for delta ("normal", "inverse", "off")
        """
        icon_html = f"<div style='font-size: 2rem; margin-bottom: 0.5rem;'>{icon}</div>" if icon else ""
        
        subtitle_html = f"<p style='color: #64748b; margin: 0.25rem 0;'>{subtitle}</p>" if subtitle else ""
        
        delta_html = f"<p style='color: {'#10b981' if delta_color == 'normal' else '#ef4444'}; margin: 0.25rem 0;'>{delta}</p>" if delta else ""
        
        st.markdown(f"""
        <div style="
            background: white;
            padding: 1.5rem;
            border-radius: 16px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
            border-left: 5px solid {color};
            margin: 1rem 0;
            transition: all 0.3s ease;
            text-align: center;
        ">
            {icon_html}
            <h4 style="color: #374151; margin: 0.5rem 0; font-weight: 600; text-align: center;">{title}</h4>
            <h2 style="color: {color}; margin: 0.5rem 0; font-size: 2rem; font-weight: 700; text-align: center;">{value}</h2>
            {subtitle_html}
            {delta_html}
        </div>
        """, unsafe_allow_html=True)
    
    @staticmethod
    def status_card(status: str, message: str, details: List[str] = None, 
                   icon: str = "ℹ️", color: str = "#4facfe"):
        """
        Create a status card with modern styling
        
        Args:
            status: Status title
            message: Main message
            details: Optional list of details
            icon: Status icon
            color: Theme color
        """
        details_html = ""
        if details:
            details_html = "<ul style='margin: 1rem 0; padding-left: 1.5rem;'>"
            for detail in details:
                details_html += f"<li style='margin: 0.5rem 0;'>{detail}</li>"
            details_html += "</ul>"
        
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, {color} 0%, {color}dd 100%);
            color: white;
            padding: 2rem;
            border-radius: 20px;
            text-align: center;
            box-shadow: 0 15px 35px rgba(0, 0, 0, 0.2);
            margin: 1rem 0;
            position: relative;
            overflow: hidden;
        ">
            <div style="font-size: 3rem; margin-bottom: 1rem; text-align: center;">{icon}</div>
            <h3 style="margin: 0.5rem 0; font-size: 1.5rem; font-weight: 700; text-align: center;">{status}</h3>
            <p style="font-size: 1.1rem; margin: 1rem 0; opacity: 0.95; text-align: center;">{message}</p>
            {details_html}
        </div>
        """, unsafe_allow_html=True)
    
    @staticmethod
    def progress_ring(percentage: float, title: str, color: str = "#667eea"):
        """
        Create a circular progress indicator
        
        Args:
            percentage: Progress percentage (0-100)
            title: Progress title
            color: Theme color
        """
        fig = go.Figure(data=[go.Pie(
            values=[percentage, 100 - percentage],
            hole=0.7,
            showlegend=False,
            textinfo='none',
            marker=dict(colors=[color, '#f3f4f6'])
        )])
        
        fig.add_annotation(
            text=f"{percentage:.0f}%",
            x=0.5, y=0.5,
            font_size=20,
            showarrow=False
        )
        
        fig.update_layout(
            title=dict(text=title, x=0.5, font=dict(size=14)),
            height=200,
            margin=dict(l=0, r=0, t=30, b=0),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    @staticmethod
    def comparison_chart(data: Dict[str, float], title: str, 
                        color: str = "#667eea"):
        """
        Create a comparison bar chart
        
        Args:
            data: Dictionary of labels and values
            title: Chart title
            color: Theme color
        """
        labels = list(data.keys())
        values = list(data.values())
        
        fig = go.Figure(data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=color,
                text=[f"{v:.1f}" for v in values],
                textposition='auto',
            )
        ])
        
        fig.update_layout(
            title=title,
            xaxis_title="Categories",
            yaxis_title="Values",
            height=400,
            margin=dict(l=0, r=0, t=40, b=0)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    @staticmethod
    def timeline_chart(events: List[Dict], title: str = "Timeline"):
        """
        Create a timeline visualization
        
        Args:
            events: List of events with 'date', 'title', 'description'
            title: Timeline title
        """
        if not events:
            st.info("No events to display")
            return
        
        df = pd.DataFrame(events)
        df['date'] = pd.to_datetime(df['date'])
        
        fig = px.scatter(
            df, x='date', y='title',
            hover_data=['description'],
            title=title,
            color_discrete_sequence=['#667eea']
        )
        
        fig.update_traces(marker=dict(size=12))
        fig.update_layout(height=300)
        
        st.plotly_chart(fig, use_container_width=True)
    
    @staticmethod
    def feature_importance_chart(importance_data: Dict[str, float], 
                               title: str = "Feature Importance"):
        """
        Create a horizontal feature importance chart
        
        Args:
            importance_data: Dictionary of feature names and importance scores
            title: Chart title
        """
        # Sort by importance
        sorted_features = sorted(importance_data.items(), key=lambda x: x[1], reverse=True)
        features, importance = zip(*sorted_features)
        
        fig = go.Figure(data=[
            go.Bar(
                y=list(features),
                x=list(importance),
                orientation='h',
                marker_color='#667eea',
                text=[f"{v:.3f}" for v in importance],
                textposition='auto',
            )
        ])
        
        fig.update_layout(
            title=title,
            xaxis_title="Importance Score",
            yaxis_title="Features",
            height=max(400, len(features) * 30),
            margin=dict(l=0, r=0, t=40, b=0)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    @staticmethod
    def risk_gauge(score: float, title: str = "Risk Assessment"):
        """
        Create a risk assessment gauge chart
        
        Args:
            score: Risk score (0-100)
            title: Gauge title
        """
        # Determine color based on risk level
        if score < 30:
            color = "#10b981"  # Green - Low risk
        elif score < 70:
            color = "#f59e0b"  # Yellow - Medium risk
        else:
            color = "#ef4444"  # Red - High risk
        
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = score,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': title},
            delta = {'reference': 50},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': color},
                'steps': [
                    {'range': [0, 30], 'color': "lightgray"},
                    {'range': [30, 70], 'color': "gray"},
                    {'range': [70, 100], 'color': "lightgray"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 80
                }
            }
        ))
        
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=40, b=0))
        
        st.plotly_chart(fig, use_container_width=True)
    
    @staticmethod
    def accordion_section(title: str, content: str, icon: str = "📋", 
                         expanded: bool = False):
        """
        Create an accordion-style expandable section
        
        Args:
            title: Section title
            content: Section content (HTML)
            icon: Section icon
            expanded: Whether to expand by default
        """
        with st.expander(f"{icon} {title}", expanded=expanded):
            st.markdown(content, unsafe_allow_html=True)
    
    @staticmethod
    def alert_message(message: str, alert_type: str = "info", 
                     icon: str = "ℹ️", dismissible: bool = True):
        """
        Create an alert message
        
        Args:
            message: Alert message
            alert_type: Type of alert ("info", "success", "warning", "error")
            icon: Alert icon
            dismissible: Whether the alert can be dismissed
        """
        colors = {
            "info": "#4facfe",
            "success": "#10b981", 
            "warning": "#f59e0b",
            "error": "#ef4444"
        }
        
        color = colors.get(alert_type, "#4facfe")
        
        st.markdown(f"""
        <div style="
            background: {color}20;
            border-left: 4px solid {color};
            padding: 1rem;
            border-radius: 8px;
            margin: 1rem 0;
            display: flex;
            align-items: center;
        ">
            <span style="font-size: 1.5rem; margin-right: 1rem;">{icon}</span>
            <span>{message}</span>
        </div>
        """, unsafe_allow_html=True)
    
    @staticmethod
    def loading_animation(message: str = "Loading..."):
        """
        Display a custom loading animation
        
        Args:
            message: Loading message
        """
        st.markdown(f"""
        <div style="
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 2rem;
            flex-direction: column;
        ">
            <div class="loading-spinner"></div>
            <p style="margin-top: 1rem; color: #64748b;">{message}</p>
        </div>
        """, unsafe_allow_html=True)
    
    @staticmethod
    def data_table_with_style(df: pd.DataFrame, title: str = None, 
                             height: int = 400):
        """
        Display a styled data table
        
        Args:
            df: DataFrame to display
            title: Optional table title
            height: Table height
        """
        if title:
            st.markdown(f"### {title}")
        
        # Style the dataframe
        styled_df = df.style.set_properties(**{
            'background-color': 'white',
            'border-color': '#e5e7eb',
            'color': '#374151',
            'border-style': 'solid',
            'border-width': '1px',
            'text-align': 'left'
        }).set_table_styles([
            {
                'selector': 'thead th',
                'props': [
                    ('background-color', '#667eea'),
                    ('color', 'white'),
                    ('font-weight', '600'),
                    ('text-align', 'left')
                ]
            }
        ])
        
        st.dataframe(styled_df, use_container_width=True, height=height)
    
    @staticmethod
    def kpi_grid(kpis: List[Dict], columns: int = 3):
        """
        Create a grid of KPI metrics
        
        Args:
            kpis: List of KPI dictionaries with 'title', 'value', 'subtitle', 'icon'
            columns: Number of columns in the grid
        """
        cols = st.columns(columns)
        
        for i, kpi in enumerate(kpis):
            with cols[i % columns]:
                UIComponents.metric_card(
                    title=kpi.get('title', ''),
                    value=kpi.get('value', ''),
                    subtitle=kpi.get('subtitle', ''),
                    icon=kpi.get('icon', '📊'),
                    color=kpi.get('color', '#667eea'),
                    delta=kpi.get('delta', ''),
                    delta_color=kpi.get('delta_color', 'normal')
                )
    
    @staticmethod
    def step_progress(steps: List[str], current_step: int):
        """
        Create a step progress indicator using Streamlit native components
        
        Args:
            steps: List of step names
            current_step: Current step index (0-based)
        """
        # Create columns for each step
        cols = st.columns(len(steps))
        
        for i, (col, step) in enumerate(zip(cols, steps)):
            with col:
                # Determine step status
                is_completed = i < current_step
                is_current = i == current_step
                
                # Set color and icon based on status
                if is_completed:
                    color = "🟢"
                    status = "Completed"
                elif is_current:
                    color = "🔵"
                    status = "Current"
                else:
                    color = "⚪"
                    status = "Pending"
                
                # Display step indicator
                st.markdown(f"<div style='text-align: center; padding: 1rem;'>"
                           f"<div style='font-size: 2rem;'>{color}</div>"
                           f"<div style='font-weight: bold; margin: 0.5rem 0;'>{i + 1}</div>"
                           f"<div style='font-size: 0.9rem; color: {'#10b981' if is_completed else '#667eea' if is_current else '#6b7280'};'>"
                           f"{step}</div>"
                           f"<div style='font-size: 0.8rem; color: #9ca3af;'>{status}</div>"
                           f"</div>", unsafe_allow_html=True)
                
                # Add progress line (except for last step)
                if i < len(steps) - 1:
                    st.markdown(f"<div style='text-align: center; margin: -1rem 0 1rem 0;'>"
                               f"{'→' if i < current_step else '⋯'}</div>", 
                               unsafe_allow_html=True)
    
    @staticmethod
    def comparison_table(data: Dict[str, Dict[str, Any]], title: str = "Comparison"):
        """
        Create a comparison table
        
        Args:
            data: Dictionary of items to compare
            title: Table title
        """
        if not data:
            st.info("No data to compare")
            return
        
        df = pd.DataFrame(data).T
        
        st.markdown(f"### {title}")
        
        # Style the comparison table
        styled_df = df.style.set_properties(**{
            'background-color': 'white',
            'border-color': '#e5e7eb',
            'color': '#374151',
            'border-style': 'solid',
            'border-width': '1px',
            'text-align': 'center'
        }).set_table_styles([
            {
                'selector': 'thead th',
                'props': [
                    ('background-color', '#667eea'),
                    ('color', 'white'),
                    ('font-weight', '600'),
                    ('text-align', 'center')
                ]
            },
            {
                'selector': 'tbody tr:nth-child(even)',
                'props': [
                    ('background-color', '#f9fafb')
                ]
            }
        ]).background_gradient(cmap='RdYlGn', subset=pd.IndexSlice[:, df.select_dtypes(include=[np.number]).columns])
        
        st.dataframe(styled_df, use_container_width=True)

class ChartComponents:
    """Specialized chart components"""
    
    @staticmethod
    def approval_funnel(data: Dict[str, int]):
        """
        Create an approval funnel chart
        
        Args:
            data: Dictionary with funnel stages and counts
        """
        fig = go.Figure(go.Funnel(
            y=list(data.keys()),
            x=list(data.values()),
            textposition="inside",
            textinfo="value+percent initial",
            marker_color=["#667eea", "#764ba2", "#f093fb", "#f5576c"]
        ))
        
        fig.update_layout(
            title="Loan Approval Funnel",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    @staticmethod
    def risk_heatmap(data: pd.DataFrame, title: str = "Risk Analysis"):
        """
        Create a risk analysis heatmap
        
        Args:
            data: DataFrame for heatmap
            title: Chart title
        """
        fig = px.imshow(
            data,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdYlGn_r",
            title=title
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    @staticmethod
    def time_series_chart(data: pd.DataFrame, x_col: str, y_col: str, 
                         title: str = "Time Series"):
        """
        Create a time series chart
        
        Args:
            data: DataFrame with time series data
            x_col: Column name for x-axis
            y_col: Column name for y-axis
            title: Chart title
        """
        fig = px.line(
            data, x=x_col, y=y_col,
            title=title,
            markers=True
        )
        
        fig.update_layout(height=400)
        
        st.plotly_chart(fig, use_container_width=True)
    
    @staticmethod
    def scatter_3d(data: pd.DataFrame, x_col: str, y_col: str, z_col: str, 
                   color_col: str = None, title: str = "3D Scatter"):
        """
        Create a 3D scatter plot
        
        Args:
            data: DataFrame with 3D data
            x_col: X-axis column
            y_col: Y-axis column
            z_col: Z-axis column
            color_col: Color column (optional)
            title: Chart title
        """
        fig = px.scatter_3d(
            data, x=x_col, y=y_col, z=z_col,
            color=color_col,
            title=title
        )
        
        fig.update_layout(height=500)
        
        st.plotly_chart(fig, use_container_width=True)
    
    @staticmethod
    def comparison_chart(data: Dict[str, int], title: str = "Comparison Chart"):
        """
        Create a comparison bar chart
        
        Args:
            data: Dictionary with categories and values
            title: Chart title
        """
        df = pd.DataFrame(list(data.items()), columns=['Category', 'Value'])
        
        fig = px.bar(
            df, x='Category', y='Value',
            title=title,
            color='Value',
            color_continuous_scale='viridis'
        )
        
        fig.update_layout(height=400)
        
        st.plotly_chart(fig, use_container_width=True)

return fig
