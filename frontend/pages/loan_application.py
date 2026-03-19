"""
🏦 Advanced Loan Application Form
Modern, interactive loan application with real-time validation and feedback
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys
import os
from datetime import datetime, timedelta
from typing import Dict, List, Any, Tuple
import json

# Add paths
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'components'))

from components.ui_components import UIComponents, ChartComponents

def create_advanced_loan_application():
    """Create advanced loan application form"""
    
    st.markdown('<h1 style="color: #f8fafc; text-shadow: 0 2px 4px rgba(0, 0, 0, 0.5); text-align: center; font-weight: 700;">🏦 Advanced Loan Application</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color: #e2e8f0; text-shadow: 0 1px 2px rgba(0, 0, 0, 0.3); text-align: center; font-size: 1.1rem;">Complete our comprehensive loan application with real-time validation and instant feedback</p>', unsafe_allow_html=True)
    
    # Application progress
    steps = ["Personal Info", "Financial Details", "Loan Requirements", "Review & Submit"]
    current_step = get_current_step()
    
    UIComponents.step_progress(steps, current_step)
    
    # Create application form based on current step
    if current_step == 0:
        personal_information_step()
    elif current_step == 1:
        financial_details_step()
    elif current_step == 2:
        loan_requirements_step()
    elif current_step == 3:
        review_submit_step()

def get_current_step() -> int:
    """Get current application step"""
    if 'application_step' not in st.session_state:
        st.session_state.application_step = 0
    return st.session_state.application_step

def set_current_step(step: int):
    """Set current application step"""
    st.session_state.application_step = step

def initialize_application_data():
    """Initialize application data structure"""
    if 'application_data' not in st.session_state:
        st.session_state.application_data = {
            'personal': {},
            'financial': {},
            'loan': {},
            'validation': {},
            'timestamp': datetime.now().isoformat()
        }

def personal_information_step():
    """Step 1: Personal Information"""
    st.markdown('<h2 style="color: #f8fafc; text-shadow: 0 2px 4px rgba(0, 0, 0, 0.5); text-align: center; font-weight: 700;">👤 Personal Information</h2>', unsafe_allow_html=True)
    st.markdown('<p style="color: #e2e8f0; text-shadow: 0 1px 2px rgba(0, 0, 0, 0.3); text-align: center; font-size: 1rem;">Please provide your basic personal information</p>', unsafe_allow_html=True)
    
    initialize_application_data()
    
    # Create columns for better layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📋 Basic Details")
        
        # Full name with validation
        full_name = st.text_input(
            "Full Name *",
            placeholder="Enter your full legal name",
            help="As it appears on your government ID"
        )
        
        # Email with validation
        email = st.text_input(
            "Email Address *",
            placeholder="your.email@example.com",
            help="We'll use this for application updates"
        )
        
        # Phone with validation
        phone = st.text_input(
            "Phone Number *",
            placeholder="(555) 123-4567",
            help="Best number to reach you"
        )
        
        # Date of birth
        dob = st.date_input(
            "Date of Birth *",
            help="You must be at least 18 years old"
        )
        
        # Social Security Number (masked)
        ssn = st.text_input(
            "Social Security Number *",
            placeholder="XXX-XX-XXXX",
            type="password",
            help="Used for identity verification only"
        )
    
    with col2:
        st.markdown("### 🏠 Address Information")
        
        # Street address
        street_address = st.text_input(
            "Street Address *",
            placeholder="123 Main Street"
        )
        
        # City, State, ZIP
        city_state_zip = st.columns(3)
        with city_state_zip[0]:
            city = st.text_input("City *")
        with city_state_zip[1]:
            state = st.selectbox(
                "State *",
                options=get_us_states(),
                index=0
            )
        with city_state_zip[2]:
            zip_code = st.text_input("ZIP Code *", placeholder="12345")
        
        # Housing status
        housing_status = st.selectbox(
            "Housing Status *",
            options=["Own", "Rent", "Live with Parents", "Other"],
            help="Current living arrangement"
        )
        
        # Years at current address
        years_at_address = st.number_input(
            "Years at Current Address *",
            min_value=0,
            max_value=50,
            value=3,
            help="How long have you lived at this address?"
        )
    
    # Additional personal details
    st.markdown("### 📊 Additional Information")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        gender = st.selectbox(
            "Gender",
            options=["Male", "Female", "Prefer not to say"],
            help="Optional information"
        )
    
    with col2:
        marital_status = st.selectbox(
            "Marital Status *",
            options=["Single", "Married", "Divorced", "Widowed"],
            help="Current marital status"
        )
    
    with col3:
        dependents = st.number_input(
            "Number of Dependents *",
            min_value=0,
            max_value=10,
            value=0,
            help="People who depend on your income"
        )
    
    # Education and employment
    col1, col2 = st.columns(2)
    
    with col1:
        education = st.selectbox(
            "Highest Education *",
            options=["High School", "Some College", "Associate's", "Bachelor's", "Master's", "PhD", "Professional"],
            help="Highest level of education completed"
        )
    
    with col2:
        employment_status = st.selectbox(
            "Employment Status *",
            options=["Full-time", "Part-time", "Self-employed", "Unemployed", "Student", "Retired"],
            help="Current employment status"
        )
    
    # Validation and next button
    is_valid = validate_personal_info({
        'full_name': full_name,
        'email': email,
        'phone': phone,
        'dob': dob,
        'ssn': ssn,
        'street_address': street_address,
        'city': city,
        'state': state,
        'zip_code': zip_code,
        'housing_status': housing_status,
        'years_at_address': years_at_address,
        'gender': gender,
        'marital_status': marital_status,
        'dependents': dependents,
        'education': education,
        'employment_status': employment_status
    })
    
    # Store data
    st.session_state.application_data['personal'] = {
        'full_name': full_name,
        'email': email,
        'phone': phone,
        'dob': dob.isoformat(),
        'ssn': ssn,
        'street_address': street_address,
        'city': city,
        'state': state,
        'zip_code': zip_code,
        'housing_status': housing_status,
        'years_at_address': years_at_address,
        'gender': gender,
        'marital_status': marital_status,
        'dependents': dependents,
        'education': education,
        'employment_status': employment_status
    }
    
    # Navigation buttons
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        if st.button("Continue to Financial Details →", type="primary", disabled=not is_valid, use_container_width=True):
            set_current_step(1)
            st.experimental_rerun()

def financial_details_step():
    """Step 2: Financial Details"""
    st.markdown("## 💰 Financial Details")
    st.markdown("Please provide your financial information")
    
    # Income information
    st.markdown("### 💵 Income Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Primary Income")
        
        employment_type = st.selectbox(
            "Employment Type *",
            options=["Salaried", "Hourly", "Commission", "Self-employed", "Business Owner"],
            help="Type of primary employment"
        )
        
        employer_name = st.text_input(
            "Employer Name *",
            placeholder="Company Name"
        )
        
        job_title = st.text_input(
            "Job Title *",
            placeholder="Your position"
        )
        
        years_employed = st.number_input(
            "Years at Current Job *",
            min_value=0,
            max_value=50,
            value=2,
            help="How long have you been with this employer?"
        )
        
        monthly_income = st.number_input(
            "Monthly Gross Income *",
            min_value=0,
            max_value=100000,
            value=5000,
            step=100,
            help="Income before taxes and deductions"
        )
        
        other_income = st.number_input(
            "Other Monthly Income",
            min_value=0,
            max_value=50000,
            value=0,
            step=100,
            help="Bonuses, commissions, investment income, etc."
        )
    
    with col2:
        st.markdown("#### Co-applicant Information (Optional)")
        
        has_coapplicant = st.checkbox("Add Co-applicant")
        
        if has_coapplicant:
            coapplicant_name = st.text_input(
                "Co-applicant Name",
                placeholder="Full legal name"
            )
            
            coapplicant_relationship = st.selectbox(
                "Relationship",
                options=["Spouse", "Partner", "Parent", "Sibling", "Other"],
                help="Relationship to primary applicant"
            )
            
            coapplicant_income = st.number_input(
                "Co-applicant Monthly Income",
                min_value=0,
                max_value=100000,
                value=0,
                step=100,
                help="Co-applicant's gross monthly income"
            )
        else:
            coapplicant_name = ""
            coapplicant_relationship = ""
            coapplicant_income = 0
        
        # Total income calculation
        total_income = monthly_income + other_income + coapplicant_income
        
        st.markdown("#### 📊 Income Summary")
        UIComponents.metric_card(
            title="Total Monthly Income",
            value=f"${total_income:,.0f}",
            subtitle="Combined income",
            icon="💰",
            color="#10b981"
        )
    
    # Expense information
    st.markdown("### 🏠 Monthly Expenses")
    
    col1, col2 = st.columns(2)
    
    with col1:
        housing_payment = st.number_input(
            "Housing Payment *",
            min_value=0,
            max_value=10000,
            value=1500,
            step=50,
            help="Rent or mortgage payment"
        )
        
        utilities = st.number_input(
            "Utilities",
            min_value=0,
            max_value=1000,
            value=200,
            step=25,
            help="Electric, gas, water, internet, etc."
        )
        
        food = st.number_input(
            "Food & Groceries",
            min_value=0,
            max_value=2000,
            value=400,
            step=50,
            help="Monthly food expenses"
        )
        
        transportation = st.number_input(
            "Transportation",
            min_value=0,
            max_value=2000,
            value=300,
            step=25,
            help="Car payment, gas, insurance, public transit"
        )
    
    with col2:
        insurance = st.number_input(
            "Insurance Payments",
            min_value=0,
            max_value=2000,
            value=200,
            step=25,
            help="Health, auto, life insurance"
        )
        
        other_expenses = st.number_input(
            "Other Monthly Expenses",
            min_value=0,
            max_value=5000,
            value=300,
            step=50,
            help="Childcare, entertainment, etc."
        )
        
        total_expenses = housing_payment + utilities + food + transportation + insurance + other_expenses
        
        st.markdown("#### 📊 Expense Summary")
        UIComponents.metric_card(
            title="Total Monthly Expenses",
            value=f"${total_expenses:,.0f}",
            subtitle="All monthly expenses",
            icon="💸",
            color="#ef4444"
        )
    
    # Debt information
    st.markdown("### 💳 Current Debt Obligations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        credit_card_payments = st.number_input(
            "Credit Card Payments",
            min_value=0,
            max_value=5000,
            value=200,
            step=25,
            help="Minimum monthly credit card payments"
        )
        
        student_loans = st.number_input(
            "Student Loan Payments",
            min_value=0,
            max_value=2000,
            value=150,
            step=25,
            help="Monthly student loan payments"
        )
        
        car_loans = st.number_input(
            "Car Loan Payments",
            min_value=0,
            max_value=2000,
            value=300,
            step=25,
            help="Monthly car loan payments"
        )
    
    with col2:
        other_loans = st.number_input(
            "Other Loan Payments",
            min_value=0,
            max_value=2000,
            value=0,
            step=25,
            help="Personal loans, etc."
        )
        
        total_debt_payments = credit_card_payments + student_loans + car_loans + other_loans
        
        st.markdown("#### 📊 Debt Summary")
        UIComponents.metric_card(
            title="Total Monthly Debt Payments",
            value=f"${total_debt_payments:,.0f}",
            subtitle="All debt obligations",
            icon="💳",
            color="#f59e0b"
        )
        
        # Calculate DTI ratio
        dti_ratio = (total_expenses + total_debt_payments) / total_income if total_income > 0 else 1.0
        
        dti_color = "#10b981" if dti_ratio < 0.43 else "#f59e0b" if dti_ratio < 0.5 else "#ef4444"
        
        UIComponents.metric_card(
            title="Debt-to-Income Ratio",
            value=f"{dti_ratio:.1%}",
            subtitle="Expenses + Debt ÷ Income",
            icon="📊",
            color=dti_color
        )
        
        # DTI warning
        if dti_ratio > 0.5:
            UIComponents.alert_message(
                "⚠️ High DTI ratio detected! This may affect loan approval chances.",
                "warning", "⚠️"
            )
        elif dti_ratio > 0.43:
            UIComponents.alert_message(
                "⚠️ Moderate DTI ratio. Consider reducing expenses if possible.",
                "warning", "⚠️"
            )
        else:
            UIComponents.alert_message(
                "✅ Good DTI ratio! Your debt is well-managed.",
                "success", "✅"
            )
    
    # Assets information
    st.markdown("### 🏦 Assets & Savings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        savings_account = st.number_input(
            "Savings Account Balance",
            min_value=0,
            max_value=1000000,
            value=5000,
            step=100,
            help="Current savings balance"
        )
        
        checking_account = st.number_input(
            "Checking Account Balance",
            min_value=0,
            max_value=100000,
            value=2000,
            step=100,
            help="Current checking balance"
        )
        
        investments = st.number_input(
            "Investment Account Balance",
            min_value=0,
            max_value=5000000,
            value=0,
            step=100,
            help="Stocks, bonds, retirement accounts"
        )
    
    with col2:
        real_estate_value = st.number_input(
            "Real Estate Value",
            min_value=0,
            max_value=10000000,
            value=0,
            step=1000,
            help="Value of owned properties"
        )
        
        vehicle_value = st.number_input(
            "Vehicle Value",
            min_value=0,
            max_value=200000,
            value=10000,
            step=500,
            help="Current market value of vehicles"
        )
        
        other_assets = st.number_input(
            "Other Assets",
            min_value=0,
            max_value=1000000,
            value=0,
            step=100,
            help="Valuables, collectibles, etc."
        )
        
        total_assets = savings_account + checking_account + investments + real_estate_value + vehicle_value + other_assets
        
        UIComponents.metric_card(
            title="Total Assets",
            value=f"${total_assets:,.0f}",
            subtitle="Net worth assets",
            icon="🏦",
            color="#667eea"
        )
    
    # Store data
    st.session_state.application_data['financial'] = {
        'employment_type': employment_type,
        'employer_name': employer_name,
        'job_title': job_title,
        'years_employed': years_employed,
        'monthly_income': monthly_income,
        'other_income': other_income,
        'coapplicant_name': coapplicant_name,
        'coapplicant_relationship': coapplicant_relationship,
        'coapplicant_income': coapplicant_income,
        'total_income': total_income,
        'housing_payment': housing_payment,
        'utilities': utilities,
        'food': food,
        'transportation': transportation,
        'insurance': insurance,
        'other_expenses': other_expenses,
        'total_expenses': total_expenses,
        'credit_card_payments': credit_card_payments,
        'student_loans': student_loans,
        'car_loans': car_loans,
        'other_loans': other_loans,
        'total_debt_payments': total_debt_payments,
        'dti_ratio': dti_ratio,
        'savings_account': savings_account,
        'checking_account': checking_account,
        'investments': investments,
        'real_estate_value': real_estate_value,
        'vehicle_value': vehicle_value,
        'other_assets': other_assets,
        'total_assets': total_assets
    }
    
    # Navigation buttons
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col1:
        if st.button("← Back", use_container_width=True):
            set_current_step(0)
            st.experimental_rerun()
    
    with col3:
        if st.button("Continue to Loan Requirements →", type="primary", use_container_width=True):
            set_current_step(2)
            st.experimental_rerun()

def loan_requirements_step():
    """Step 3: Loan Requirements"""
    st.markdown("## 🏦 Loan Requirements")
    st.markdown("Tell us about the loan you're looking for")
    
    # Loan type and purpose
    st.markdown("### 📋 Loan Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        loan_type = st.selectbox(
            "Loan Type *",
            options=["Personal Loan", "Mortgage", "Auto Loan", "Business Loan", "Debt Consolidation", "Home Improvement"],
            help="Type of loan you're applying for"
        )
        
        loan_purpose = st.text_area(
            "Loan Purpose *",
            placeholder="Describe what you'll use the loan for...",
            help="Please provide specific details about how you'll use the funds"
        )
        
        loan_amount = st.number_input(
            "Loan Amount *",
            min_value=1000,
            max_value=10000000,
            value=50000,
            step=1000,
            help="Total amount you want to borrow"
        )
    
    with col2:
        loan_term = st.selectbox(
            "Loan Term *",
            options=[12, 24, 36, 48, 60, 72, 84, 96, 120, 180, 240, 360],
            format_func=lambda x: f"{x // 12} years" if x >= 12 else f"{x} months",
            help="How long you want to repay the loan"
        )
        
        interest_rate = st.slider(
            "Expected Interest Rate",
            min_value=3.0,
            max_value=25.0,
            value=8.0,
            step=0.1,
            help="Estimated annual interest rate"
        )
        
        # Calculate monthly payment
        monthly_payment = calculate_loan_payment(loan_amount, loan_term, interest_rate)
        
        st.markdown("#### 📊 Payment Estimate")
        UIComponents.metric_card(
            title="Estimated Monthly Payment",
            value=f"${monthly_payment:,.0f}",
            subtitle="Principal + Interest",
            icon="💰",
            color="#667eea"
        )
        
        # Calculate total payment
        total_payment = monthly_payment * loan_term
        total_interest = total_payment - loan_amount
        
        UIComponents.metric_card(
            title="Total Interest",
            value=f"${total_interest:,.0f}",
            subtitle="Over loan term",
            icon="📈",
            color="#f59e0b"
        )
    
    # Collateral information
    st.markdown("### 🔒 Collateral Information")
    
    has_collateral = st.checkbox("I have collateral to secure this loan")
    
    if has_collateral:
        col1, col2 = st.columns(2)
        
        with col1:
            collateral_type = st.selectbox(
                "Collateral Type",
                options=["Real Estate", "Vehicle", "Investments", "Savings Account", "Other"],
                help="Type of collateral you're offering"
            )
            
            collateral_value = st.number_input(
                "Collateral Value",
                min_value=0,
                max_value=10000000,
                value=100000,
                step=1000,
                help="Estimated value of collateral"
            )
        
        with col2:
            collateral_description = st.text_area(
                "Collateral Description",
                placeholder="Describe your collateral in detail...",
                help="Provide details about the collateral"
            )
            
            collateral_owned = st.selectbox(
                "Collateral Ownership",
                options=["Owned Outright", "Financed", "Joint Ownership"],
                help="How you own the collateral"
            )
    else:
        collateral_type = ""
        collateral_value = 0
        collateral_description = ""
        collateral_owned = ""
    
    # Credit information
    st.markdown("### 💳 Credit Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        credit_score = st.slider(
            "Credit Score",
            min_value=300,
            max_value=850,
            value=650,
            step=10,
            help="Your estimated credit score"
        )
        
        credit_score_rating = get_credit_score_rating(credit_score)
        
        # Display credit score rating
        rating_color = {
            'Excellent': '#10b981',
            'Good': '#667eea',
            'Fair': '#f59e0b',
            'Poor': '#ef4444',
            'Very Poor': '#991b1b'
        }.get(credit_score_rating, '#64748b')
        
        st.markdown(f"**Credit Rating:** <span style='color: {rating_color}; font-weight: 600;'>{credit_score_rating}</span>", unsafe_allow_html=True)
    
    with col2:
        bankruptcy_history = st.selectbox(
            "Bankruptcy History",
            options=["No Bankruptcy", "Bankruptcy Discharged > 7 years ago", "Bankruptcy Discharged 2-7 years ago", "Bankruptcy Discharged < 2 years ago", "Currently in Bankruptcy"],
            help="Bankruptcy history"
        )
        
        foreclosure_history = st.selectbox(
            "Foreclosure History",
            options=["No Foreclosure", "Foreclosure > 7 years ago", "Foreclosure 2-7 years ago", "Foreclosure < 2 years ago"],
            help="Foreclosure history"
        )
    
    # Additional information
    st.markdown("### 📝 Additional Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        other_loans = st.number_input(
            "Other Current Loans",
            min_value=0,
            max_value=20,
            value=0,
            help="Number of other loans you currently have"
        )
        
        missed_payments = st.number_input(
            "Missed Payments (Last 12 Months)",
            min_value=0,
            max_value=12,
            value=0,
            help="How many payments have you missed in the last year?"
        )
    
    with col2:
        additional_info = st.text_area(
            "Additional Information",
            placeholder="Any other information you'd like us to consider...",
            help="Optional additional information"
        )
        
        agree_terms = st.checkbox(
            "I agree to the terms and conditions *",
            help="You must agree to proceed"
        )
    
    # Loan affordability check
    st.markdown("### 📊 Loan Affordability Analysis")
    
    if 'financial' in st.session_state.application_data:
        financial_data = st.session_state.application_data['financial']
        total_income = financial_data.get('total_income', 0)
        total_expenses = financial_data.get('total_expenses', 0)
        total_debt = financial_data.get('total_debt_payments', 0)
        
        # Calculate new DTI with this loan
        new_dti = (total_expenses + total_debt + monthly_payment) / total_income if total_income > 0 else 1.0
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            UIComponents.metric_card(
                title="Current DTI",
                value=f"{financial_data.get('dti_ratio', 0):.1%}",
                subtitle="Before this loan",
                icon="📊",
                color="#667eea"
            )
        
        with col2:
            dti_color = "#10b981" if new_dti < 0.43 else "#f59e0b" if new_dti < 0.5 else "#ef4444"
            UIComponents.metric_card(
                title="New DTI",
                value=f"{new_dti:.1%}",
                subtitle="With this loan",
                icon="📈",
                color=dti_color
            )
        
        with col3:
            remaining_income = total_income - (total_expenses + total_debt + monthly_payment)
            income_color = "#10b981" if remaining_income > 0 else "#ef4444"
            UIComponents.metric_card(
                title="Remaining Income",
                value=f"${remaining_income:,.0f}",
                subtitle="After all expenses",
                icon="💰",
                color=income_color
            )
        
        # Affordability recommendation
        if new_dti > 0.5:
            UIComponents.alert_message(
                "⚠️ This loan may not be affordable. Consider reducing the loan amount or extending the term.",
                "error", "⚠️"
            )
        elif new_dti > 0.43:
            UIComponents.alert_message(
                "⚠️ This loan may be challenging to afford. Consider your options carefully.",
                "warning", "⚠️"
            )
        else:
            UIComponents.alert_message(
                "✅ This loan appears to be affordable based on your income and expenses.",
                "success", "✅"
            )
    
    # Store data
    st.session_state.application_data['loan'] = {
        'loan_type': loan_type,
        'loan_purpose': loan_purpose,
        'loan_amount': loan_amount,
        'loan_term': loan_term,
        'interest_rate': interest_rate,
        'monthly_payment': monthly_payment,
        'total_payment': total_payment,
        'total_interest': total_interest,
        'has_collateral': has_collateral,
        'collateral_type': collateral_type,
        'collateral_value': collateral_value,
        'collateral_description': collateral_description,
        'collateral_owned': collateral_owned,
        'credit_score': credit_score,
        'credit_score_rating': credit_score_rating,
        'bankruptcy_history': bankruptcy_history,
        'foreclosure_history': foreclosure_history,
        'other_loans': other_loans,
        'missed_payments': missed_payments,
        'additional_info': additional_info,
        'agree_terms': agree_terms,
        'new_dti': new_dti if 'new_dti' in locals() else 0
    }
    
    # Navigation buttons
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col1:
        if st.button("← Back", use_container_width=True):
            set_current_step(1)
            st.experimental_rerun()
    
    with col3:
        if st.button("Continue to Review →", type="primary", disabled=not agree_terms, use_container_width=True):
            set_current_step(3)
            st.experimental_rerun()

def review_submit_step():
    """Step 4: Review and Submit"""
    st.markdown("## 📋 Review & Submit")
    st.markdown("Please review your application before submitting")
    
    if 'application_data' not in st.session_state:
        st.error("❌ No application data found. Please start over.")
        return
    
    app_data = st.session_state.application_data
    
    # Application summary
    st.markdown("### 📊 Application Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        UIComponents.metric_card(
            title="Applicant",
            value=app_data['personal'].get('full_name', 'N/A'),
            subtitle="Primary applicant",
            icon="👤",
            color="#667eea"
        )
    
    with col2:
        UIComponents.metric_card(
            title="Loan Amount",
            value=f"${app_data['loan'].get('loan_amount', 0):,.0f}",
            subtitle="Requested amount",
            icon="💰",
            color="#10b981"
        )
    
    with col3:
        UIComponents.metric_card(
            title="Monthly Payment",
            value=f"${app_data['loan'].get('monthly_payment', 0):,.0f}",
            subtitle="Estimated payment",
            icon="📊",
            color="#f59e0b"
        )
    
    with col4:
        credit_score = app_data['loan'].get('credit_score', 0)
        credit_rating = app_data['loan'].get('credit_score_rating', 'Unknown')
        UIComponents.metric_card(
            title="Credit Score",
            value=f"{credit_score}",
            subtitle=credit_rating,
            icon="💳",
            color="#667eea"
        )
    
    # Detailed review sections
    tab1, tab2, tab3, tab4 = st.tabs(["👤 Personal", "💰 Financial", "🏦 Loan", "📊 Summary"])
    
    with tab1:
        st.markdown("#### 📋 Personal Information")
        personal_data = app_data['personal']
        
        personal_info = {
            "Full Name": personal_data.get('full_name', 'N/A'),
            "Email": personal_data.get('email', 'N/A'),
            "Phone": personal_data.get('phone', 'N/A'),
            "Date of Birth": personal_data.get('dob', 'N/A'),
            "Address": f"{personal_data.get('street_address', 'N/A')}, {personal_data.get('city', 'N/A')}, {personal_data.get('state', 'N/A')} {personal_data.get('zip_code', 'N/A')}",
            "Marital Status": personal_data.get('marital_status', 'N/A'),
            "Dependents": personal_data.get('dependents', 0),
            "Education": personal_data.get('education', 'N/A'),
            "Employment Status": personal_data.get('employment_status', 'N/A')
        }
        
        for key, value in personal_info.items():
            st.markdown(f"**{key}:** {value}")
    
    with tab2:
        st.markdown("#### 💰 Financial Information")
        financial_data = app_data['financial']
        
        financial_info = {
            "Total Monthly Income": f"${financial_data.get('total_income', 0):,.0f}",
            "Total Monthly Expenses": f"${financial_data.get('total_expenses', 0):,.0f}",
            "Total Debt Payments": f"${financial_data.get('total_debt_payments', 0):,.0f}",
            "Current DTI Ratio": f"{financial_data.get('dti_ratio', 0):.1%}",
            "Total Assets": f"${financial_data.get('total_assets', 0):,.0f}",
            "Employment Type": financial_data.get('employment_type', 'N/A'),
            "Employer": financial_data.get('employer_name', 'N/A'),
            "Job Title": financial_data.get('job_title', 'N/A'),
            "Years at Job": financial_data.get('years_employed', 0)
        }
        
        for key, value in financial_info.items():
            st.markdown(f"**{key}:** {value}")
    
    with tab3:
        st.markdown("#### 🏦 Loan Information")
        loan_data = app_data['loan']
        
        loan_info = {
            "Loan Type": loan_data.get('loan_type', 'N/A'),
            "Loan Purpose": loan_data.get('loan_purpose', 'N/A'),
            "Loan Amount": f"${loan_data.get('loan_amount', 0):,.0f}",
            "Loan Term": f"{loan_data.get('loan_term', 0)} months",
            "Interest Rate": f"{loan_data.get('interest_rate', 0):.1f}%",
            "Monthly Payment": f"${loan_data.get('monthly_payment', 0):,.0f}",
            "Total Payment": f"${loan_data.get('total_payment', 0):,.0f}",
            "Total Interest": f"${loan_data.get('total_interest', 0):,.0f}",
            "Credit Score": loan_data.get('credit_score', 0),
            "Credit Rating": loan_data.get('credit_score_rating', 'N/A'),
            "New DTI Ratio": f"{loan_data.get('new_dti', 0):.1%}"
        }
        
        for key, value in loan_info.items():
            st.markdown(f"**{key}:** {value}")
        
        if loan_data.get('has_collateral', False):
            st.markdown("#### 🔒 Collateral Information")
            collateral_info = {
                "Collateral Type": loan_data.get('collateral_type', 'N/A'),
                "Collateral Value": f"${loan_data.get('collateral_value', 0):,.0f}",
                "Collateral Description": loan_data.get('collateral_description', 'N/A'),
                "Ownership": loan_data.get('collateral_owned', 'N/A')
            }
            
            for key, value in collateral_info.items():
                st.markdown(f"**{key}:** {value}")
    
    with tab4:
        st.markdown("#### 📊 Application Summary")
        
        # Create summary chart
        summary_data = {
            'Monthly Income': app_data['financial'].get('total_income', 0),
            'Monthly Expenses': app_data['financial'].get('total_expenses', 0),
            'Current Debt': app_data['financial'].get('total_debt_payments', 0),
            'New Loan Payment': app_data['loan'].get('monthly_payment', 0)
        }
        
        ChartComponents.comparison_chart(
            summary_data,
            "Monthly Cash Flow Analysis"
        )
        
        # Approval likelihood
        st.markdown("#### 🎯 Approval Likelihood")
        
        approval_score = calculate_approval_score(app_data)
        
        if approval_score > 80:
            UIComponents.status_card(
                "HIGH APPROVAL LIKELIHOOD",
                "Your application appears strong and has a high chance of approval.",
                ["Good credit score", "Manageable DTI ratio", "Stable income"],
                "✅", "#10b981"
            )
        elif approval_score > 60:
            UIComponents.status_card(
                "MODERATE APPROVAL LIKELIHOOD",
                "Your application has a reasonable chance of approval.",
                ["Some factors may need review", "Consider improving credit score", "Reduce debt if possible"],
                "⚠️", "#f59e0b"
            )
        else:
            UIComponents.status_card(
                "LOW APPROVAL LIKELIHOOD",
                "Your application may face challenges in approval.",
                ["High DTI ratio", "Low credit score", "Limited income stability"],
                "❌", "#ef4444"
            )
    
    # Terms and conditions
    with st.expander("📄 Terms and Conditions", expanded=False):
        st.markdown("""
        **Loan Terms and Conditions:**
        
        1. All information provided must be accurate and complete
        2. We may verify all information provided
        3. Approval is not guaranteed and subject to credit review
        4. Interest rates are based on creditworthiness
        5. Late payments may result in additional fees
        6. Early repayment may be subject to prepayment penalties
        
        **Privacy Policy:**
        
        1. Your information is secure and protected
        2. We only share information with authorized parties
        3. We comply with all applicable privacy laws
        4. You can request access to your information at any time
        """)
    
    # Submit buttons
    st.markdown("### 🚀 Submit Application")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col1:
        if st.button("← Back", use_container_width=True):
            set_current_step(2)
            st.experimental_rerun()
    
    with col2:
        col2a, col2b = st.columns(2)
        
        with col2a:
            if st.button("💾 Save Draft", use_container_width=True):
                save_application_draft()
                st.success("✅ Application saved as draft!")
        
        with col2b:
            if st.button("🚀 Submit Application", type="primary", use_container_width=True):
                submit_application()
    
    with col3:
        if st.button("🗑️ Clear All", use_container_width=True):
            if st.session_state.get('confirm_clear', False):
                st.session_state.application_data = {}
                st.session_state.application_step = 0
                st.session_state.confirm_clear = False
                st.success("✅ Application cleared!")
                st.experimental_rerun()
            else:
                st.session_state.confirm_clear = True
                st.warning("⚠️ Click again to confirm clearing all data")

# Helper functions
def get_us_states() -> List[str]:
    """Get list of US states"""
    return [
        "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut",
        "Delaware", "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa",
        "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan",
        "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire",
        "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota", "Ohio",
        "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota",
        "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington", "West Virginia",
        "Wisconsin", "Wyoming"
    ]

def validate_personal_info(data: Dict) -> bool:
    """Validate personal information"""
    required_fields = [
        'full_name', 'email', 'phone', 'dob', 'ssn',
        'street_address', 'city', 'state', 'zip_code',
        'housing_status', 'years_at_address', 'marital_status',
        'dependents', 'education', 'employment_status'
    ]
    
    for field in required_fields:
        if not data.get(field):
            return False
    
    # Email validation
    email = data.get('email', '')
    if '@' not in email or '.' not in email:
        return False
    
    # Phone validation (basic)
    phone = data.get('phone', '').replace('-', '').replace('(', '').replace(')', '').replace(' ', '')
    if len(phone) != 10 or not phone.isdigit():
        return False
    
    # Age validation
    if data.get('dob'):
        age = (datetime.now().date() - data['dob']).days // 365
        if age < 18:
            return False
    
    return True

def calculate_loan_payment(principal: float, term_months: int, annual_rate: float) -> float:
    """Calculate monthly loan payment"""
    monthly_rate = annual_rate / 100 / 12
    
    if monthly_rate == 0:
        return principal / term_months
    
    payment = principal * (monthly_rate * (1 + monthly_rate) ** term_months) / ((1 + monthly_rate) ** term_months - 1)
    
    return payment

def get_credit_score_rating(score: int) -> str:
    """Get credit score rating"""
    if score >= 800:
        return "Excellent"
    elif score >= 740:
        return "Very Good"
    elif score >= 670:
        return "Good"
    elif score >= 580:
        return "Fair"
    elif score >= 300:
        return "Poor"
    else:
        return "Very Poor"

def calculate_approval_score(app_data: Dict) -> float:
    """Calculate approval likelihood score"""
    score = 0
    
    # Credit score (40% weight)
    credit_score = app_data['loan'].get('credit_score', 300)
    if credit_score >= 750:
        score += 40
    elif credit_score >= 700:
        score += 35
    elif credit_score >= 650:
        score += 25
    elif credit_score >= 600:
        score += 15
    else:
        score += 5
    
    # DTI ratio (30% weight)
    new_dti = app_data['loan'].get('new_dti', 1.0)
    if new_dti < 0.3:
        score += 30
    elif new_dti < 0.4:
        score += 25
    elif new_dti < 0.5:
        score += 15
    else:
        score += 5
    
    # Income stability (20% weight)
    years_employed = app_data['financial'].get('years_employed', 0)
    if years_employed >= 5:
        score += 20
    elif years_employed >= 2:
        score += 15
    elif years_employed >= 1:
        score += 10
    else:
        score += 5
    
    # Assets (10% weight)
    total_assets = app_data['financial'].get('total_assets', 0)
    loan_amount = app_data['loan'].get('loan_amount', 1)
    if total_assets >= loan_amount:
        score += 10
    elif total_assets >= loan_amount * 0.5:
        score += 7
    elif total_assets >= loan_amount * 0.25:
        score += 5
    else:
        score += 2
    
    return score

def save_application_draft():
    """Save application as draft"""
    # In a real application, this would save to a database
    pass

def submit_application():
    """Submit the application"""
    # In a real application, this would submit to a backend service
    st.success("🎉 Application submitted successfully! We'll review it and contact you within 2-3 business days.")
    st.balloons()

def main():
    """Main function"""
    create_advanced_loan_application()

if __name__ == "__main__":
    main()
