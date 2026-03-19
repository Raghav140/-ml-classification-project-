"""
Streamlit components for SHAP model explainability in the Loan Approval Predictor.
Provides interactive visualizations and explanations for model predictions.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import json
from typing import Dict, List, Any, Optional
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    from src.explainability.shap_explainer import SHAPExplainer, explain_loan_prediction
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    st.warning("SHAP not available. Install with: pip install shap")


class SHAPStreamlitComponents:
    """Streamlit components for SHAP explainability."""
    
    def __init__(self, api_base_url: str = "http://localhost:8000"):
        """
        Initialize SHAP Streamlit components.
        
        Args:
            api_base_url: Base URL for the FastAPI backend
        """
        self.api_base_url = api_base_url
        
        # Initialize session state for SHAP data
        if 'shap_global_importance' not in st.session_state:
            st.session_state.shap_global_importance = None
        if 'shap_top_features' not in st.session_state:
            st.session_state.shap_top_features = None
        if 'last_explanation' not in st.session_state:
            st.session_state.last_explanation = None
    
    def render_global_feature_importance(self, max_display: int = 15):
        """
        Render global feature importance chart.
        
        Args:
            max_display: Maximum number of features to display
        """
        st.subheader("🌍 Global Feature Importance")
        
        # Fetch global importance from API
        try:
            response = requests.get(f"{self.api_base_url}/explain/global", 
                                  params={"max_display": max_display})
            
            if response.status_code == 200:
                data = response.json()
                importance_data = data['global_importance']
                
                # Store in session state
                st.session_state.shap_global_importance = importance_data
                
                # Create feature importance dataframe
                df_importance = pd.DataFrame(importance_data['feature_importance'])
                
                # Create horizontal bar chart
                fig = go.Figure(data=[
                    go.Bar(
                        y=df_importance['feature'],
                        x=df_importance['importance'],
                        orientation='h',
                        marker=dict(
                            color=df_importance['importance'],
                            colorscale='Viridis',
                            showscale=True
                        ),
                        text=df_importance['importance'].round(4),
                        textposition='outside'
                    )
                ])
                
                fig.update_layout(
                    title=f"Top {len(df_importance)} Most Influential Features",
                    xaxis_title="Mean Absolute SHAP Value",
                    yaxis_title="Features",
                    height=max(400, len(df_importance) * 25),
                    yaxis={'categoryorder': 'total ascending'}
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Display explainer info
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Explainer Type", data['explainer_type'].title())
                with col2:
                    st.metric("Features Analyzed", data['n_features_analyzed'])
                with col3:
                    st.metric("Top Features", len(df_importance))
                
                # Show feature importance table
                with st.expander("📊 Detailed Feature Importance"):
                    st.dataframe(
                        df_importance.rename(columns={
                            'feature': 'Feature Name',
                            'importance': 'Importance Score'
                        }),
                        use_container_width=True
                    )
                
            else:
                st.error(f"Failed to fetch global importance: {response.status_code}")
                
        except requests.exceptions.RequestException as e:
            st.error(f"API connection error: {e}")
        except Exception as e:
            st.error(f"Error rendering global importance: {e}")
    
    def render_top_influential_features(self, top_k: int = 10):
        """
        Render top influential features with detailed statistics.
        
        Args:
            top_k: Number of top features to display
        """
        st.subheader("🏆 Top Influential Features")
        
        try:
            response = requests.get(f"{self.api_base_url}/explain/features", 
                                  params={"top_k": top_k})
            
            if response.status_code == 200:
                data = response.json()
                top_features = data['top_features']
                
                # Store in session state
                st.session_state.shap_top_features = top_features
                
                # Create detailed dataframe
                df_features = pd.DataFrame(top_features)
                
                # Display metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Top Feature", df_features.iloc[0]['feature'])
                with col2:
                    st.metric("Top Importance", f"{df_features.iloc[0]['importance']:.4f}")
                with col3:
                    st.metric("Positive Impact Ratio", 
                             f"{df_features.iloc[0]['positive_impact_ratio']:.2%}")
                
                # Create feature comparison chart
                fig = make_subplots(
                    rows=2, cols=2,
                    subplot_titles=('Importance Score', 'Mean SHAP Value', 
                                   'Positive Impact Ratio', 'Impact Range'),
                    specs=[[{"secondary_y": False}, {"secondary_y": False}],
                           [{"secondary_y": False}, {"secondary_y": False}]]
                )
                
                # Importance score
                fig.add_trace(
                    go.Bar(x=df_features['feature'], y=df_features['importance'],
                           name='Importance', marker_color='lightblue'),
                    row=1, col=1
                )
                
                # Mean SHAP value
                fig.add_trace(
                    go.Bar(x=df_features['feature'], y=df_features['mean_shap'],
                           name='Mean SHAP', marker_color='lightgreen'),
                    row=1, col=2
                )
                
                # Positive impact ratio
                fig.add_trace(
                    go.Bar(x=df_features['feature'], y=df_features['positive_impact_ratio'],
                           name='Positive Ratio', marker_color='lightcoral'),
                    row=2, col=1
                )
                
                # Impact range (max positive - max negative)
                impact_range = df_features['max_positive'] - df_features['max_negative']
                fig.add_trace(
                    go.Bar(x=df_features['feature'], y=impact_range,
                           name='Impact Range', marker_color='gold'),
                    row=2, col=2
                )
                
                fig.update_layout(
                    height=600,
                    showlegend=False,
                    title_text="Feature Influence Analysis"
                )
                
                # Rotate x-axis labels for better readability
                fig.update_xaxes(tickangle=45)
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Detailed table
                with st.expander("📈 Detailed Feature Statistics"):
                    display_df = df_features[['rank', 'feature', 'importance', 'mean_shap', 
                                             'std_shap', 'positive_impact_ratio']]
                    display_df.columns = ['Rank', 'Feature', 'Importance', 'Mean SHAP', 
                                         'Std SHAP', 'Positive Impact Ratio']
                    st.dataframe(display_df, use_container_width=True)
                
            else:
                st.error(f"Failed to fetch top features: {response.status_code}")
                
        except requests.exceptions.RequestException as e:
            st.error(f"API connection error: {e}")
        except Exception as e:
            st.error(f"Error rendering top features: {e}")
    
    def render_prediction_explanation(self, applicant_data: Dict[str, Any]):
        """
        Render detailed prediction explanation for an applicant.
        
        Args:
            applicant_data: Applicant data dictionary
        """
        st.subheader("🔍 Prediction Explanation")
        
        try:
            # Get prediction with explanation
            response = requests.post(
                f"{self.api_base_url}/predict/explained",
                json=applicant_data
            )
            
            if response.status_code == 200:
                data = response.json()
                
                # Store in session state
                st.session_state.last_explanation = data
                
                # Render prediction summary
                self._render_prediction_summary(data)
                
                # Render feature contributions
                self._render_feature_contributions(data)
                
                # Render explanation details
                self._render_explanation_details(data)
                
            else:
                st.error(f"Failed to get prediction explanation: {response.status_code}")
                
        except requests.exceptions.RequestException as e:
            st.error(f"API connection error: {e}")
        except Exception as e:
            st.error(f"Error rendering prediction explanation: {e}")
    
    def _render_prediction_summary(self, data: Dict[str, Any]):
        """Render prediction summary with explanation."""
        col1, col2, col3 = st.columns(3)
        
        with col1:
            status_color = "🟢" if data['approved'] else "🔴"
            st.metric("Prediction", f"{status_color} {data['prediction']}")
        
        with col2:
            prob = data['prediction_probability']
            st.metric("Approval Probability", f"{prob:.1%}")
        
        with col3:
            confidence = data.get('confidence', 0)
            st.metric("Confidence", f"{confidence:.1%}")
        
        # Base value information
        st.info(f"📊 **Base Value**: {data['base_value']:.4f} - This is the average prediction across the training dataset. The final prediction is obtained by adding feature contributions to this base value.")
    
    def _render_feature_contributions(self, data: Dict[str, Any]):
        """Render feature contribution charts."""
        if not data['feature_contributions']:
            st.warning("No feature contributions available")
            return
        
        contributions = data['feature_contributions']
        df_contrib = pd.DataFrame(contributions)
        
        # Separate positive and negative contributions
        positive_contrib = df_contrib[df_contrib['impact'] == 'positive'].head(10)
        negative_contrib = df_contrib[df_contrib['impact'] == 'negative'].head(10)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("✅ Factors Supporting Approval")
            if not positive_contrib.empty:
                fig = go.Figure(data=[
                    go.Bar(
                        y=positive_contrib['feature'],
                        x=positive_contrib['shap_value'],
                        orientation='h',
                        marker=dict(color='lightgreen'),
                        text=positive_contrib['shap_value'].round(4),
                        textposition='outside'
                    )
                ])
                fig.update_layout(
                    title="Top Positive Contributors",
                    xaxis_title="SHAP Value (Impact)",
                    height=max(300, len(positive_contrib) * 30)
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No positive factors identified")
        
        with col2:
            st.subheader("❌ Factors Against Approval")
            if not negative_contrib.empty:
                fig = go.Figure(data=[
                    go.Bar(
                        y=negative_contrib['feature'],
                        x=negative_contrib['shap_value'],
                        orientation='h',
                        marker=dict(color='lightcoral'),
                        text=negative_contrib['shap_value'].round(4),
                        textposition='outside'
                    )
                ])
                fig.update_layout(
                    title="Top Negative Contributors",
                    xaxis_title="SHAP Value (Impact)",
                    height=max(300, len(negative_contrib) * 30)
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No negative factors identified")
        
        # Waterfall-style contribution chart
        st.subheader("📊 Feature Impact Waterfall")
        
        # Sort contributions by absolute impact
        df_sorted = df_contrib.sort_values('abs_impact', ascending=True).tail(15)
        
        fig = go.Figure()
        
        # Add base value
        fig.add_trace(go.Bar(
            x=['Base Value'],
            y=[data['base_value']],
            marker=dict(color='gray'),
            name='Base Value'
        ))
        
        # Add contributions
        colors = ['lightgreen' if x > 0 else 'lightcoral' for x in df_sorted['shap_value']]
        fig.add_trace(go.Bar(
            x=df_sorted['feature'],
            y=df_sorted['shap_value'],
            marker=dict(color=colors),
            name='Feature Contributions'
        ))
        
        # Add final prediction line
        fig.add_hline(y=data['prediction_probability'], 
                     line_dash="dash", line_color="blue",
                     annotation_text=f"Final Prediction: {data['prediction_probability']:.3f}")
        
        fig.update_layout(
            title="Cumulative Feature Impact",
            xaxis_title="Features",
            yaxis_title="SHAP Value",
            height=500,
            xaxis_tickangle=45
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _render_explanation_details(self, data: Dict[str, Any]):
        """Render detailed explanation information."""
        summary = data['summary']
        
        st.subheader("📋 Explanation Summary")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Main Approval Factors:**")
            for factor in summary['main_approval_factors']:
                st.write(f"✅ {factor}")
        
        with col2:
            st.write("**Main Rejection Factors:**")
            for factor in summary['main_rejection_factors']:
                st.write(f"❌ {factor}")
        
        # Impact metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Positive Impact", f"{summary['total_positive_impact']:.4f}")
        
        with col2:
            st.metric("Total Negative Impact", f"{summary['total_negative_impact']:.4f}")
        
        with col3:
            net_impact = summary['total_positive_impact'] + summary['total_negative_impact']
            st.metric("Net Impact", f"{net_impact:.4f}")
        
        # Detailed contributions table
        with st.expander("🔍 All Feature Contributions"):
            if data['feature_contributions']:
                df_detailed = pd.DataFrame(data['feature_contributions'])
                df_display = df_detailed[['feature', 'value', 'shap_value', 'impact', 'impact_percentage']]
                df_display.columns = ['Feature', 'Value', 'SHAP Value', 'Impact', 'Impact %']
                df_display['SHAP Value'] = df_display['SHAP Value'].round(4)
                df_display['Impact %'] = df_display['Impact %'].round(2)
                st.dataframe(df_display, use_container_width=True)
    
    def render_explainability_tab(self, applicant_data: Optional[Dict[str, Any]] = None):
        """
        Render complete explainability tab.
        
        Args:
            applicant_data: Optional applicant data for local explanation
        """
        st.title("🔍 Model Explainability")
        
        # Tab navigation
        tab1, tab2, tab3 = st.tabs(["Global Explanations", "Feature Analysis", "Local Explanations"])
        
        with tab1:
            st.markdown("### 🌍 Global Feature Importance")
            st.markdown("Understand which features most influence loan approval decisions across the entire dataset.")
            
            max_display = st.slider("Number of features to display", 5, 30, 15)
            
            if st.button("🔄 Refresh Global Importance"):
                st.session_state.shap_global_importance = None
                st.rerun()
            
            self.render_global_feature_importance(max_display)
        
        with tab2:
            st.markdown("### 🏆 Top Influential Features")
            st.markdown("Detailed analysis of the most influential features with statistics.")
            
            top_k = st.slider("Number of top features", 5, 20, 10)
            
            if st.button("🔄 Refresh Top Features"):
                st.session_state.shap_top_features = None
                st.rerun()
            
            self.render_top_influential_features(top_k)
        
        with tab3:
            st.markdown("### 🔍 Local Prediction Explanations")
            st.markdown("Get detailed explanations for individual loan applications.")
            
            if applicant_data:
                st.write("**Current Applicant Data:**")
                st.json(applicant_data)
                
                if st.button("🔍 Explain This Prediction"):
                    self.render_prediction_explanation(applicant_data)
            else:
                st.info("👈 Please fill in the loan application form to see prediction explanations.")
                
                # Show example explanation if available
                if st.session_state.last_explanation:
                    st.write("**Last Explanation:**")
                    self.render_prediction_explanation(st.session_state.last_explanation)
    
    def render_mini_explanation(self, applicant_data: Dict[str, Any]):
        """
        Render a compact explanation for the sidebar or main page.
        
        Args:
            applicant_data: Applicant data dictionary
        """
        try:
            response = requests.post(
                f"{self.api_base_url}/explain/custom",
                json=applicant_data
            )
            
            if response.status_code == 200:
                data = response.json()
                explanation = data['shap_explanation']
                prediction = data['prediction']
                
                # Compact summary
                st.write("**🔍 Key Factors:**")
                
                # Top 3 positive factors
                positive_factors = explanation['top_positive_factors'][:3]
                if positive_factors:
                    for factor in positive_factors:
                        st.write(f"✅ **{factor['feature']}**: +{factor['shap_value']:.3f}")
                
                # Top 3 negative factors
                negative_factors = explanation['top_negative_factors'][:3]
                if negative_factors:
                    for factor in negative_factors:
                        st.write(f"❌ **{factor['feature']}**: {factor['shap_value']:.3f}")
                
                # Summary
                st.write("**📊 Summary:**")
                st.write(f"Approval Probability: {explanation['prediction_probability']:.1%}")
                st.write(f"Net Impact: {explanation['summary']['total_positive_impact'] + explanation['summary']['total_negative_impact']:.3f}")
                
            else:
                st.warning("Could not generate explanation")
                
        except Exception as e:
            st.warning(f"Explanation error: {e}")


# Convenience function for easy usage
def render_shap_explainability(api_base_url: str = "http://localhost:8000", 
                             applicant_data: Optional[Dict[str, Any]] = None):
    """
    Convenience function to render SHAP explainability components.
    
    Args:
        api_base_url: Base URL for the FastAPI backend
        applicant_data: Optional applicant data for local explanation
    """
    components = SHAPStreamlitComponents(api_base_url)
    components.render_explainability_tab(applicant_data)


def render_mini_shap_explanation(applicant_data: Dict[str, Any], 
                                api_base_url: str = "http://localhost:8000"):
    """
    Convenience function to render mini explanation.
    
    Args:
        applicant_data: Applicant data dictionary
        api_base_url: Base URL for the FastAPI backend
    """
    components = SHAPStreamlitComponents(api_base_url)
    components.render_mini_explanation(applicant_data)
