"""
Realistic Risk Assessment Module for Loan Approval Predictor
Implements banking industry standard risk evaluation criteria
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
import logging
import yaml


class RealisticRiskAssessment:
    """
    Implements realistic loan approval criteria based on banking industry standards
    including debt-to-income ratios, credit scoring, employment stability, and more.
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """
        Initialize the realistic risk assessment system
        
        Args:
            config_path (str): Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Banking industry standard thresholds
        self.thresholds = {
            'max_debt_to_income_ratio': 0.43,  # 43% - CFPB recommended maximum
            'max_loan_to_income_ratio': 5.0,    # 5x annual income
            'min_credit_score': 580,            # Minimum for consideration
            'min_income_for_loan': 15000,       # Annual minimum income
            'max_loan_amount': 1000000,         # $1M maximum loan
            'min_employment_history': 6,        # 6 months minimum
            'required_down_payment_percent': 0.20, # 20% for high-risk loans
        }
        
        # Risk category definitions
        self.risk_categories = {
            'excellent': {'min_score': 750, 'approval_rate': 0.95, 'interest_rate_bonus': -0.5},
            'good': {'min_score': 700, 'approval_rate': 0.85, 'interest_rate_bonus': 0.0},
            'fair': {'min_score': 650, 'approval_rate': 0.65, 'interest_rate_bonus': 1.0},
            'poor': {'min_score': 600, 'approval_rate': 0.35, 'interest_rate_bonus': 2.5},
            'very_poor': {'min_score': 0, 'approval_rate': 0.15, 'interest_rate_bonus': 5.0}
        }
    
    def _load_config(self, config_path):
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except Exception as e:
            print(f"Error loading config: {e}")
            return {}
    
    def _setup_logger(self):
        """Setup logging configuration"""
        logging.basicConfig(level=logging.INFO)
        return logging.getLogger(__name__)
    
    def calculate_credit_score(self, applicant_data: Dict) -> int:
        """
        Calculate a realistic credit score based on multiple factors
        
        Args:
            applicant_data (Dict): Applicant information
            
        Returns:
            int: Credit score (300-850)
        """
        score = 550  # Base score
        
        # Credit history impact (most important factor)
        if applicant_data.get('Credit_History') == 1:
            score += 150
        else:
            score -= 100
        
        # Income level impact
        total_income = applicant_data.get('ApplicantIncome', 0) + applicant_data.get('CoapplicantIncome', 0)
        annual_income = total_income * 12
        
        if annual_income > 100000:
            score += 80
        elif annual_income > 75000:
            score += 60
        elif annual_income > 50000:
            score += 40
        elif annual_income > 35000:
            score += 20
        else:
            score -= 30
        
        # Education impact
        if applicant_data.get('Education') == 'Graduate':
            score += 30
        else:
            score -= 10
        
        # Employment stability
        if applicant_data.get('Self_Employed') == 'Yes':
            score -= 40  # Self-employed is considered higher risk
        else:
            score += 20
        
        # Property area impact
        property_area = applicant_data.get('Property_Area', '')
        if property_area == 'Urban':
            score += 20
        elif property_area == 'Semiurban':
            score += 10
        else:
            score -= 10
        
        # Dependents impact (more dependents = higher financial burden)
        dependents = applicant_data.get('Dependents', '0')
        if dependents == '0':
            score += 15
        elif dependents == '1':
            score += 5
        elif dependents == '2':
            score -= 5
        elif dependents == '3+':
            score -= 20
        
        # Marital status impact
        if applicant_data.get('Married') == 'Yes':
            score += 10  # Married couples often seen as more stable
        
        # Ensure score is within bounds
        return max(300, min(850, score))
    
    def calculate_debt_to_income_ratio(self, applicant_data: Dict) -> float:
        """
        Calculate debt-to-income ratio
        
        Args:
            applicant_data (Dict): Applicant information
            
        Returns:
            float: Debt-to-income ratio (0-1)
        """
        total_income = applicant_data.get('ApplicantIncome', 0) + applicant_data.get('CoapplicantIncome', 0)
        loan_amount = applicant_data.get('LoanAmount', 0) * 1000  # Convert to dollars
        loan_term = applicant_data.get('Loan_Amount_Term', 360)
        
        if total_income <= 0:
            return 1.0  # Maximum risk
        
        # Calculate monthly payment (simplified - no interest for now)
        monthly_payment = loan_amount / (loan_term / 12)
        
        # Assume existing debts based on income level (conservative estimate)
        existing_monthly_debts = total_income * 0.10  # 10% of income for existing debts
        
        total_monthly_debts = monthly_payment + existing_monthly_debts
        dti_ratio = total_monthly_debts / total_income
        
        # Ensure within realistic bounds
        return min(max(dti_ratio, 0.0), 1.0)
    
    def calculate_loan_to_income_ratio(self, applicant_data: Dict) -> float:
        """
        Calculate loan-to-income ratio
        
        Args:
            applicant_data (Dict): Applicant information
            
        Returns:
            float: Loan-to-income ratio
        """
        total_income = applicant_data.get('ApplicantIncome', 0) + applicant_data.get('CoapplicantIncome', 0)
        loan_amount = applicant_data.get('LoanAmount', 0) * 1000  # Convert to dollars
        annual_income = total_income * 12
        
        if annual_income <= 0:
            return float('inf')
        
        return loan_amount / annual_income
    
    def assess_employment_stability(self, applicant_data: Dict) -> Dict:
        """
        Assess employment stability and income reliability
        
        Args:
            applicant_data (Dict): Applicant information
            
        Returns:
            Dict: Employment stability assessment
        """
        total_income = applicant_data.get('ApplicantIncome', 0) + applicant_data.get('CoapplicantIncome', 0)
        is_self_employed = applicant_data.get('Self_Employed') == 'Yes'
        education = applicant_data.get('Education', '')
        
        stability_score = 50  # Base score
        
        # Employment type impact
        if is_self_employed:
            stability_score -= 30
            stability_factors = ["Self-employment (higher risk)"]
        else:
            stability_score += 20
            stability_factors = ["Traditional employment (stable)"]
        
        # Income level impact on stability
        if total_income > 8000:
            stability_score += 20
            stability_factors.append("High income level")
        elif total_income > 5000:
            stability_score += 10
            stability_factors.append("Moderate income level")
        elif total_income < 2500:
            stability_score -= 20
            stability_factors.append("Low income level")
        
        # Education impact
        if education == 'Graduate':
            stability_score += 15
            stability_factors.append("College education")
        else:
            stability_score -= 5
            stability_factors.append("Limited education")
        
        # Coapplicant impact (dual income = more stable)
        if applicant_data.get('CoapplicantIncome', 0) > 0:
            stability_score += 15
            stability_factors.append("Dual income household")
        
        return {
            'score': max(0, min(100, stability_score)),
            'factors': stability_factors,
            'stable': stability_score >= 60
        }
    
    def check_hard_rejections(self, applicant_data: Dict) -> Tuple[bool, List[str]]:
        """
        Check for automatic disqualification criteria
        
        Args:
            applicant_data (Dict): Applicant information
            
        Returns:
            Tuple[bool, List[str]]: (should_reject, rejection_reasons)
        """
        rejection_reasons = []
        
        # Check credit history
        if applicant_data.get('Credit_History') == 0:
            rejection_reasons.append("Poor credit history - no previous credit record")
        
        # Check minimum income
        total_income = applicant_data.get('ApplicantIncome', 0) + applicant_data.get('CoapplicantIncome', 0)
        annual_income = total_income * 12
        if annual_income < self.thresholds['min_income_for_loan']:
            rejection_reasons.append(f"Income too low - minimum ${self.thresholds['min_income_for_loan']:,} annually required")
        
        # Check debt-to-income ratio
        dti_ratio = self.calculate_debt_to_income_ratio(applicant_data)
        if dti_ratio > self.thresholds['max_debt_to_income_ratio']:
            rejection_reasons.append(f"Debt-to-income ratio too high - {dti_ratio:.1%} exceeds {self.thresholds['max_debt_to_income_ratio']:.1%}")
        
        # Check loan amount limits
        loan_amount = applicant_data.get('LoanAmount', 0) * 1000
        if loan_amount > self.thresholds['max_loan_amount']:
            rejection_reasons.append(f"Loan amount exceeds maximum - ${loan_amount:,} > ${self.thresholds['max_loan_amount']:,}")
        
        # Check loan-to-income ratio
        lti_ratio = self.calculate_loan_to_income_ratio(applicant_data)
        if lti_ratio > self.thresholds['max_loan_to_income_ratio']:
            rejection_reasons.append(f"Loan-to-income ratio too high - {lti_ratio:.1f}x exceeds {self.thresholds['max_loan_to_income_ratio']:.1f}x")
        
        # Check for unrealistic loan amounts
        if loan_amount < 1000:
            rejection_reasons.append("Loan amount too small - minimum $1,000")
        
        return len(rejection_reasons) > 0, rejection_reasons
    
    def calculate_risk_factors(self, applicant_data: Dict) -> Dict:
        """
        Calculate comprehensive risk factors
        
        Args:
            applicant_data (Dict): Applicant information
            
        Returns:
            Dict: Comprehensive risk assessment
        """
        credit_score = self.calculate_credit_score(applicant_data)
        dti_ratio = self.calculate_debt_to_income_ratio(applicant_data)
        lti_ratio = self.calculate_loan_to_income_ratio(applicant_data)
        employment_assessment = self.assess_employment_stability(applicant_data)
        
        # Determine risk category
        risk_category = 'very_poor'
        for category, criteria in self.risk_categories.items():
            if credit_score >= criteria['min_score']:
                risk_category = category
                break
        
        # Calculate overall risk score (0-100, lower is better)
        risk_score = 0
        
        # Credit score impact (30% of risk score)
        credit_risk = max(0, (850 - credit_score) / 850 * 100)
        risk_score += credit_risk * 0.3
        
        # DTI ratio impact (25% of risk score)
        dti_risk = max(0, dti_ratio / self.thresholds['max_debt_to_income_ratio'] * 100)
        risk_score += dti_risk * 0.25
        
        # Employment stability impact (20% of risk score)
        employment_risk = max(0, (100 - employment_assessment['score']))
        risk_score += employment_risk * 0.2
        
        # Loan-to-income ratio impact (15% of risk score)
        lti_risk = max(0, lti_ratio / self.thresholds['max_loan_to_income_ratio'] * 100)
        risk_score += lti_risk * 0.15
        
        # Other factors impact (10% of risk score)
        other_risk = 0
        if applicant_data.get('Self_Employed') == 'Yes':
            other_risk += 20
        if applicant_data.get('Education') != 'Graduate':
            other_risk += 10
        if applicant_data.get('Dependents') == '3+':
            other_risk += 15
        risk_score += min(other_risk, 100) * 0.1
        
        return {
            'credit_score': credit_score,
            'risk_category': risk_category,
            'risk_score': min(100, risk_score),
            'dti_ratio': dti_ratio,
            'lti_ratio': lti_ratio,
            'employment_stability': employment_assessment,
            'risk_factors': self._identify_risk_factors(applicant_data, credit_score, dti_ratio, lti_ratio)
        }
    
    def _identify_risk_factors(self, applicant_data: Dict, credit_score: int, dti_ratio: float, lti_ratio: float) -> List[str]:
        """Identify specific risk factors"""
        risk_factors = []
        
        if credit_score < 600:
            risk_factors.append("Low credit score")
        elif credit_score < 650:
            risk_factors.append("Fair credit score")
        
        if dti_ratio > 0.36:
            risk_factors.append("High debt-to-income ratio")
        elif dti_ratio > 0.28:
            risk_factors.append("Moderate debt-to-income ratio")
        
        if lti_ratio > 4.0:
            risk_factors.append("High loan-to-income ratio")
        elif lti_ratio > 3.0:
            risk_factors.append("Moderate loan-to-income ratio")
        
        if applicant_data.get('Self_Employed') == 'Yes':
            risk_factors.append("Self-employment income")
        
        if applicant_data.get('Education') != 'Graduate':
            risk_factors.append("Limited education")
        
        if applicant_data.get('Dependents') == '3+':
            risk_factors.append("High number of dependents")
        
        if applicant_data.get('Credit_History') == 0:
            risk_factors.append("No credit history")
        
        return risk_factors
    
    def make_realistic_decision(self, applicant_data: Dict) -> Dict:
        """
        Make a realistic loan approval decision
        
        Args:
            applicant_data (Dict): Applicant information
            
        Returns:
            Dict: Comprehensive decision with reasoning
        """
        # Check for automatic rejections first
        should_reject, rejection_reasons = self.check_hard_rejections(applicant_data)
        if should_reject:
            return {
                'approved': False,
                'confidence': 1.0,
                'decision_type': 'AUTO_REJECT',
                'reason': "Application fails minimum requirements",
                'rejection_reasons': rejection_reasons,
                'risk_assessment': self.calculate_risk_factors(applicant_data),
                'recommendations': self._get_improvement_recommendations(applicant_data, rejection_reasons)
            }
        
        # Calculate comprehensive risk assessment
        risk_assessment = self.calculate_risk_factors(applicant_data)
        
        # Get risk category and approval probability
        risk_category = risk_assessment['risk_category']
        category_info = self.risk_categories[risk_category]
        
        # Adjust approval probability based on specific factors
        base_approval_prob = category_info['approval_rate']
        
        # Increase approval probability for strong compensating factors
        if risk_assessment['employment_stability']['stable']:
            base_approval_prob += 0.1
        
        if risk_assessment['dti_ratio'] < 0.20:
            base_approval_prob += 0.1
        
        if applicant_data.get('CoapplicantIncome', 0) > 0:
            base_approval_prob += 0.05
        
        # Decrease approval probability for risk factors
        if len(risk_assessment['risk_factors']) > 3:
            base_approval_prob -= 0.15
        
        if risk_assessment['lti_ratio'] > 4.0:
            base_approval_prob -= 0.1
        
        # Ensure probability is within bounds
        approval_probability = max(0.05, min(0.95, base_approval_prob))
        
        # Make final decision
        approved = approval_probability > 0.5
        
        # Determine confidence level
        if approval_probability > 0.8 or approval_probability < 0.2:
            confidence = 0.9
        elif approval_probability > 0.65 or approval_probability < 0.35:
            confidence = 0.7
        else:
            confidence = 0.5
        
        return {
            'approved': approved,
            'confidence': confidence,
            'approval_probability': approval_probability,
            'decision_type': 'RISK_ASSESSMENT',
            'risk_category': risk_category,
            'risk_assessment': risk_assessment,
            'reason': self._generate_decision_reason(approved, risk_assessment, approval_probability),
            'rejection_reasons': [] if approved else self._generate_rejection_reasons(risk_assessment),
            'recommendations': self._get_recommendations(approved, risk_assessment),
            'loan_terms': self._calculate_loan_terms(applicant_data, risk_assessment) if approved else None
        }
    
    def _generate_decision_reason(self, approved: bool, risk_assessment: Dict, approval_prob: float) -> str:
        """Generate human-readable decision reason"""
        if approved:
            if approval_prob > 0.8:
                return "Strong candidate - meets all key criteria"
            elif approval_prob > 0.65:
                return "Acceptable candidate - minor risk factors"
            else:
                return "Marginal candidate - approved with conditions"
        else:
            if risk_assessment['credit_score'] < 600:
                return "High risk - credit score too low"
            elif risk_assessment['dti_ratio'] > 0.4:
                return "High risk - debt burden too high"
            else:
                return "High risk - multiple risk factors present"
    
    def _generate_rejection_reasons(self, risk_assessment: Dict) -> List[str]:
        """Generate specific rejection reasons"""
        reasons = []
        
        if risk_assessment['credit_score'] < 600:
            reasons.append(f"Credit score too low ({risk_assessment['credit_score']})")
        
        if risk_assessment['dti_ratio'] > 0.36:
            reasons.append(f"Debt-to-income ratio too high ({risk_assessment['dti_ratio']:.1%})")
        
        if risk_assessment['lti_ratio'] > 4.0:
            reasons.append(f"Loan amount too large relative to income ({risk_assessment['lti_ratio']:.1f}x annual income)")
        
        if not risk_assessment['employment_stability']['stable']:
            reasons.append("Employment stability concerns")
        
        if len(risk_assessment['risk_factors']) > 3:
            reasons.append("Too many risk factors present")
        
        return reasons
    
    def _get_recommendations(self, approved: bool, risk_assessment: Dict) -> List[str]:
        """Get recommendations for the applicant"""
        recommendations = []
        
        if approved:
            if risk_assessment['risk_category'] in ['fair', 'poor']:
                recommendations.append("Consider smaller loan amount")
                recommendations.append("Work on improving credit score")
            if risk_assessment['dti_ratio'] > 0.3:
                recommendations.append("Pay down existing debts before applying for larger loans")
        else:
            recommendations.append("Improve credit score before reapplying")
            if risk_assessment['dti_ratio'] > 0.3:
                recommendations.append("Reduce existing debt obligations")
            if risk_assessment['lti_ratio'] > 3.0:
                recommendations.append("Apply for smaller loan amount")
            if not risk_assessment['employment_stability']['stable']:
                recommendations.append("Maintain stable employment for at least 1 year")
            recommendations.append("Consider adding a coapplicant with strong credit")
        
        return recommendations
    
    def _calculate_loan_terms(self, applicant_data: Dict, risk_assessment: Dict) -> Dict:
        """Calculate loan terms based on risk assessment"""
        base_rate = 6.5  # Base interest rate
        
        # Adjust rate based on risk category
        category_info = self.risk_categories[risk_assessment['risk_category']]
        final_rate = base_rate + category_info['interest_rate_bonus']
        
        # Adjust for specific factors
        if risk_assessment['dti_ratio'] < 0.2:
            final_rate -= 0.25  # Discount for low DTI
        
        if applicant_data.get('CoapplicantIncome', 0) > 0:
            final_rate -= 0.15  # Discount for dual income
        
        loan_amount = applicant_data.get('LoanAmount', 0) * 1000
        loan_term = applicant_data.get('Loan_Amount_Term', 360)
        
        # Calculate monthly payment (simplified)
        monthly_rate = final_rate / 12 / 100
        if monthly_rate > 0:
            monthly_payment = loan_amount * (monthly_rate * (1 + monthly_rate)**(loan_term/12)) / ((1 + monthly_rate)**(loan_term/12) - 1)
        else:
            monthly_payment = loan_amount / (loan_term / 12)
        
        return {
            'interest_rate': round(final_rate, 2),
            'monthly_payment': round(monthly_payment, 2),
            'total_payment': round(monthly_payment * loan_term / 12, 2),
            'total_interest': round(monthly_payment * loan_term / 12 - loan_amount, 2),
            'risk_category': risk_assessment['risk_category'],
            'recommended_down_payment': self._calculate_down_payment(applicant_data, risk_assessment)
        }
    
    def _calculate_down_payment(self, applicant_data: Dict, risk_assessment: Dict) -> Dict:
        """Calculate recommended down payment"""
        loan_amount = applicant_data.get('LoanAmount', 0) * 1000
        
        # Base down payment
        base_percent = 0.10  # 10% base
        
        # Increase for higher risk
        if risk_assessment['risk_category'] == 'poor':
            base_percent = 0.20
        elif risk_assessment['risk_category'] == 'fair':
            base_percent = 0.15
        
        # Adjust for loan size
        if loan_amount > 500000:
            base_percent = max(base_percent, 0.20)
        
        down_payment_amount = loan_amount * base_percent
        
        return {
            'percentage': round(base_percent * 100, 1),
            'amount': round(down_payment_amount, 2),
            'loan_after_down_payment': round(loan_amount - down_payment_amount, 2)
        }
    
    def _get_improvement_recommendations(self, applicant_data: Dict, rejection_reasons: List[str]) -> List[str]:
        """Get specific improvement recommendations for rejected applicants"""
        recommendations = []
        
        for reason in rejection_reasons:
            if "credit history" in reason.lower():
                recommendations.append("Build credit history with secured credit card or credit builder loan")
            elif "income too low" in reason.lower():
                recommendations.append("Increase income through additional job, promotion, or side business")
            elif "debt-to-income" in reason.lower():
                recommendations.append("Pay down existing debts to reduce debt-to-income ratio below 43%")
            elif "loan-to-income" in reason.lower():
                recommendations.append("Apply for smaller loan amount (no more than 5x annual income)")
            elif "exceeds maximum" in reason.lower():
                recommendations.append("Apply for smaller loan amount within program limits")
        
        # Add general recommendations
        recommendations.extend([
            "Maintain stable employment for at least 6-12 months",
            "Consider adding a coapplicant with strong credit and stable income",
            "Save for larger down payment to reduce loan amount"
        ])
        
        return list(set(recommendations))  # Remove duplicates
