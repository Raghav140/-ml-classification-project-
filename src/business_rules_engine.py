"""
Business Rules Engine for Loan Approval
Implements realistic banking industry rules and compliance checks
"""

import yaml
import logging
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass
from enum import Enum


class DecisionType(Enum):
    """Types of loan decisions"""
    AUTO_APPROVE = "auto_approve"
    AUTO_REJECT = "auto_reject"
    ML_EVALUATION = "ml_evaluation"
    MANUAL_REVIEW = "manual_review"


@dataclass
class BusinessRule:
    """Business rule definition"""
    name: str
    condition: str
    threshold: float
    action: DecisionType
    reason: str
    priority: int


@dataclass
class DecisionResult:
    """Result of business rule evaluation"""
    decision: DecisionType
    approved: bool
    reason: str
    confidence: float
    rules_triggered: List[str]


class BusinessRulesEngine:
    """
    Banking industry business rules engine for loan approval
    Implements realistic risk assessment and compliance checks
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize business rules engine"""
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Banking industry thresholds
        self.thresholds = {
            'credit_score': {
                'excellent': 750,
                'good': 700,
                'fair': 650,
                'poor': 600,
                'very_poor': 0
            },
            'dti_ratio': {
                'excellent': 0.28,
                'good': 0.36,
                'fair': 0.43,
                'poor': 0.50,
                'maximum': 0.75
            },
            'loan_to_income': {
                'conservative': 2.0,
                'moderate': 3.5,
                'aggressive': 5.0,
                'maximum': 6.0
            },
            'income_requirements': {
                'minimum_annual': 15000,
                'preferred_annual': 30000,
                'high_income': 75000
            },
            'employment_stability': {
                'minimum_months': 6,
                'preferred_months': 24,
                'self_employed_penalty': 0.2
            }
        }
        
        # Define business rules
        self.rules = self._define_business_rules()
        
        self.logger.info("🏦 Business Rules Engine initialized")
    
    def _load_config(self, config_path):
        """Load configuration from YAML file"""
        try:
            if not os.path.isabs(config_path):
                config_path = os.path.join(os.path.dirname(__file__), '..', config_path)
            
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except Exception as e:
            print(f"Error loading config: {e}")
            return {}
    
    def _setup_logger(self):
        """Setup logging configuration"""
        log_config = self.config.get('logging', {})
        log_level = getattr(logging, log_config.get('level', 'INFO'))
        log_format = log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        logging.basicConfig(level=log_level, format=log_format)
        return logging.getLogger(__name__)
    
    def _define_business_rules(self) -> List[BusinessRule]:
        """Define comprehensive business rules"""
        rules = [
            # Credit Score Rules
            BusinessRule(
                name="Excellent Credit Auto-Approve",
                condition="credit_score >= 750",
                threshold=750,
                action=DecisionType.AUTO_APPROVE,
                reason="Excellent credit score - automatic approval",
                priority=1
            ),
            
            BusinessRule(
                name="Very Poor Credit Auto-Reject",
                condition="credit_score < 450",
                threshold=450,
                action=DecisionType.AUTO_REJECT,
                reason="Very poor credit score - automatic rejection",
                priority=1
            ),
            
            # DTI Ratio Rules
            BusinessRule(
                name="Excessive DTI Auto-Reject",
                condition="dti_ratio > 0.75",
                threshold=0.75,
                action=DecisionType.AUTO_REJECT,
                reason="Debt-to-income ratio exceeds 75% - automatic rejection",
                priority=2
            ),
            
            BusinessRule(
                name="Low DTI Bonus",
                condition="dti_ratio < 0.20",
                threshold=0.20,
                action=DecisionType.AUTO_APPROVE,
                reason="Very low debt-to-income ratio - favorable for approval",
                priority=3
            ),
            
            # Income Rules
            BusinessRule(
                name="Insufficient Income Auto-Reject",
                condition="annual_income < 15000",
                threshold=15000,
                action=DecisionType.AUTO_REJECT,
                reason="Income below minimum threshold - automatic rejection",
                priority=2
            ),
            
            BusinessRule(
                name="High Income Auto-Approve",
                condition="annual_income > 100000",
                threshold=100000,
                action=DecisionType.AUTO_APPROVE,
                reason="High income - automatic approval",
                priority=3
            ),
            
            # Loan-to-Income Rules
            BusinessRule(
                name="Excessive Loan Amount Auto-Reject",
                condition="loan_to_income_ratio > 6.0",
                threshold=6.0,
                action=DecisionType.AUTO_REJECT,
                reason="Loan amount excessive relative to income - automatic rejection",
                priority=2
            ),
            
            # Employment Rules
            BusinessRule(
                name="Unstable Employment Auto-Reject",
                condition="employment_months < 3 AND self_employed",
                threshold=3,
                action=DecisionType.AUTO_REJECT,
                reason="Insufficient employment stability for self-employed - automatic rejection",
                priority=2
            ),
            
            # Risk Combination Rules
            BusinessRule(
                name="Multiple Risk Factors Auto-Reject",
                condition="credit_score < 600 AND dti_ratio > 0.5 AND loan_to_income_ratio > 4.0",
                threshold=0,
                action=DecisionType.AUTO_REJECT,
                reason="Multiple high-risk factors - automatic rejection",
                priority=1
            ),
            
            BusinessRule(
                name="Strong Profile Auto-Approve",
                condition="credit_score > 720 AND dti_ratio < 0.3 AND loan_to_income_ratio < 2.5",
                threshold=0,
                action=DecisionType.AUTO_APPROVE,
                reason="Strong overall profile - automatic approval",
                priority=1
            ),
            
            # Edge Cases for Manual Review
            BusinessRule(
                name="Borderline Case Manual Review",
                condition="credit_score >= 600 AND credit_score <= 650 AND dti_ratio >= 0.4 AND dti_ratio <= 0.5",
                threshold=0,
                action=DecisionType.MANUAL_REVIEW,
                reason="Borderline risk profile - requires manual review",
                priority=4
            ),
            
            BusinessRule(
                name="Large Loan Manual Review",
                condition="loan_amount > 500000",
                threshold=500000,
                action=DecisionType.MANUAL_REVIEW,
                reason="Large loan amount - requires manual review",
                priority=3
            )
        ]
        
        return rules
    
    def extract_features(self, applicant_data: Dict) -> Dict:
        """Extract and calculate features for rule evaluation"""
        features = {}
        
        # Credit Score (convert to 0-850 scale)
        if 'Credit_History' in applicant_data:
            features['credit_score'] = applicant_data['Credit_History'] * 850
        else:
            features['credit_score'] = 425  # Default to fair/poor
        
        # Income calculations
        applicant_income = applicant_data.get('ApplicantIncome', 0)
        coapplicant_income = applicant_data.get('CoapplicantIncome', 0)
        total_income = applicant_income + coapplicant_income
        annual_income = total_income * 12
        
        features['annual_income'] = annual_income
        features['monthly_income'] = total_income
        
        # Loan amount
        loan_amount = applicant_data.get('LoanAmount', 0) * 1000
        features['loan_amount'] = loan_amount
        
        # DTI Ratio (debt-to-income)
        if 'Loan_Amount_Term' in applicant_data:
            months = applicant_data['Loan_Amount_Term']
        else:
            months = 360
        
        if total_income > 0:
            # Estimate monthly payment (10% annual interest)
            monthly_rate = 0.10 / 12
            monthly_payment = (loan_amount * monthly_rate * 
                             (1 + monthly_rate) ** months) / ((1 + monthly_rate) ** months - 1)
            features['dti_ratio'] = monthly_payment / total_income
        else:
            features['dti_ratio'] = 1.0
        
        # Loan-to-Income Ratio
        if annual_income > 0:
            features['loan_to_income_ratio'] = loan_amount / annual_income
        else:
            features['loan_to_income_ratio'] = 10.0
        
        # Employment factors
        features['self_employed'] = applicant_data.get('Self_Employed', 'No') == 'Yes'
        features['employment_months'] = 24  # Default assumption
        
        # Apply self-employment penalty
        if features['self_employed']:
            features['employment_months'] = int(features['employment_months'] * (1 - self.thresholds['employment_stability']['self_employed_penalty']))
        
        # Property area factor
        property_area = applicant_data.get('Property_Area', 'Semiurban')
        area_multipliers = {'Urban': 1.1, 'Semiurban': 1.0, 'Rural': 0.9}
        features['area_factor'] = area_multipliers.get(property_area, 1.0)
        
        # Education factor
        education = applicant_data.get('Education', 'Graduate')
        education_multipliers = {'Graduate': 1.1, 'Not Graduate': 0.95}
        features['education_factor'] = education_multipliers.get(education, 1.0)
        
        return features
    
    def evaluate_rule(self, rule: BusinessRule, features: Dict) -> bool:
        """Evaluate a single business rule"""
        try:
            # Create a safe evaluation context
            context = {
                'credit_score': features.get('credit_score', 0),
                'dti_ratio': features.get('dti_ratio', 1.0),
                'annual_income': features.get('annual_income', 0),
                'loan_to_income_ratio': features.get('loan_to_income_ratio', 10.0),
                'loan_amount': features.get('loan_amount', 0),
                'employment_months': features.get('employment_months', 0),
                'self_employed': features.get('self_employed', False)
            }
            
            # Evaluate the condition
            return eval(rule.condition, {"__builtins__": {}}, context)
            
        except Exception as e:
            self.logger.warning(f"Error evaluating rule {rule.name}: {e}")
            return False
    
    def evaluate_applicant(self, applicant_data: Dict) -> DecisionResult:
        """Evaluate applicant against all business rules"""
        features = self.extract_features(applicant_data)
        
        # Sort rules by priority (lower number = higher priority)
        sorted_rules = sorted(self.rules, key=lambda x: x.priority)
        
        triggered_rules = []
        
        for rule in sorted_rules:
            if self.evaluate_rule(rule, features):
                triggered_rules.append(rule.name)
                
                # For high-priority rules, return immediately
                if rule.priority <= 2:
                    return DecisionResult(
                        decision=rule.action,
                        approved=rule.action == DecisionType.AUTO_APPROVE,
                        reason=rule.reason,
                        confidence=0.95 if rule.action in [DecisionType.AUTO_APPROVE, DecisionType.AUTO_REJECT] else 0.7,
                        rules_triggered=[rule.name]
                    )
        
        # If no high-priority rules triggered, check medium priority
        for rule in sorted_rules:
            if rule.priority == 3 and self.evaluate_rule(rule, features):
                triggered_rules.append(rule.name)
                return DecisionResult(
                    decision=rule.action,
                    approved=rule.action == DecisionType.AUTO_APPROVE,
                    reason=rule.reason,
                    confidence=0.8,
                    rules_triggered=[rule.name]
                )
        
        # If no automatic decision, proceed to ML evaluation
        if triggered_rules:
            return DecisionResult(
                decision=DecisionType.ML_EVALUATION,
                approved=None,
                reason="Proceed to ML model evaluation",
                confidence=0.5,
                rules_triggered=triggered_rules
            )
        else:
            return DecisionResult(
                decision=DecisionType.ML_EVALUATION,
                approved=None,
                reason="No business rules triggered - ML evaluation required",
                confidence=0.5,
                rules_triggered=[]
            )
    
    def get_risk_assessment(self, applicant_data: Dict) -> Dict:
        """Get detailed risk assessment"""
        features = self.extract_features(applicant_data)
        
        # Credit score category
        credit_score = features['credit_score']
        if credit_score >= 750:
            credit_category = "Excellent"
        elif credit_score >= 700:
            credit_category = "Good"
        elif credit_score >= 650:
            credit_category = "Fair"
        elif credit_score >= 600:
            credit_category = "Poor"
        else:
            credit_category = "Very Poor"
        
        # DTI category
        dti_ratio = features['dti_ratio']
        if dti_ratio <= 0.28:
            dti_category = "Excellent"
        elif dti_ratio <= 0.36:
            dti_category = "Good"
        elif dti_ratio <= 0.43:
            dti_category = "Fair"
        elif dti_ratio <= 0.50:
            dti_category = "Poor"
        else:
            dti_category = "Very Poor"
        
        # Overall risk score (0-100, lower is better)
        risk_score = 0
        
        # Credit score impact (40% weight)
        credit_impact = max(0, (850 - credit_score) / 850 * 40)
        risk_score += credit_impact
        
        # DTI impact (30% weight)
        dti_impact = min(30, dti_ratio * 60)
        risk_score += dti_impact
        
        # Loan-to-income impact (20% weight)
        lti_impact = min(20, features['loan_to_income_ratio'] * 4)
        risk_score += lti_impact
        
        # Employment stability impact (10% weight)
        employment_impact = 10 if features['self_employed'] else 0
        if features['employment_months'] < 12:
            employment_impact += 5
        risk_score += employment_impact
        
        risk_score = min(100, risk_score)
        
        return {
            'credit_score': credit_score,
            'credit_category': credit_category,
            'dti_ratio': dti_ratio,
            'dti_category': dti_category,
            'loan_to_income_ratio': features['loan_to_income_ratio'],
            'annual_income': features['annual_income'],
            'risk_score': risk_score,
            'risk_level': "Low" if risk_score < 30 else "Medium" if risk_score < 60 else "High",
            'features': features
        }
    
    def explain_decision(self, applicant_data: Dict, decision_result: DecisionResult) -> Dict:
        """Provide detailed explanation of the decision"""
        risk_assessment = self.get_risk_assessment(applicant_data)
        
        explanation = {
            'decision': decision_result.decision.value,
            'approved': decision_result.approved,
            'reason': decision_result.reason,
            'confidence': decision_result.confidence,
            'rules_triggered': decision_result.rules_triggered,
            'risk_assessment': risk_assessment,
            'recommendations': []
        }
        
        # Add recommendations based on risk assessment
        if risk_assessment['risk_score'] > 60:
            explanation['recommendations'].extend([
                "Improve credit score before reapplying",
                "Reduce existing debt obligations",
                "Consider smaller loan amount",
                "Increase income through co-applicant"
            ])
        elif risk_assessment['risk_score'] > 40:
            explanation['recommendations'].extend([
                "Consider larger down payment",
                "Provide additional income documentation",
                "Consider shorter loan term"
            ])
        else:
            explanation['recommendations'].extend([
                "Maintain good credit standing",
                "Consider competitive interest rates",
                "Review loan terms carefully"
            ])
        
        return explanation


if __name__ == "__main__":
    # Test the business rules engine
    engine = BusinessRulesEngine()
    
    # Test cases
    test_cases = [
        {
            'name': 'Excellent Candidate',
            'data': {
                'ApplicantIncome': 10000,
                'CoapplicantIncome': 5000,
                'LoanAmount': 200,
                'Credit_History': 1,
                'Self_Employed': 'No',
                'Property_Area': 'Urban',
                'Education': 'Graduate'
            }
        },
        {
            'name': 'High Risk Candidate',
            'data': {
                'ApplicantIncome': 1500,
                'CoapplicantIncome': 0,
                'LoanAmount': 400,
                'Credit_History': 0,
                'Self_Employed': 'Yes',
                'Property_Area': 'Rural',
                'Education': 'Not Graduate'
            }
        },
        {
            'name': 'Borderline Candidate',
            'data': {
                'ApplicantIncome': 4000,
                'CoapplicantIncome': 1000,
                'LoanAmount': 250,
                'Credit_History': 1,
                'Self_Employed': 'No',
                'Property_Area': 'Semiurban',
                'Education': 'Graduate'
            }
        }
    ]
    
    print("🏦 TESTING BUSINESS RULES ENGINE")
    print("=" * 50)
    
    for test_case in test_cases:
        print(f"\n📋 {test_case['name']}:")
        
        # Evaluate applicant
        decision = engine.evaluate_applicant(test_case['data'])
        
        # Get risk assessment
        risk = engine.get_risk_assessment(test_case['data'])
        
        # Get explanation
        explanation = engine.explain_decision(test_case['data'], decision)
        
        print(f"   Decision: {decision.decision.value}")
        print(f"   Approved: {decision.approved}")
        print(f"   Reason: {decision.reason}")
        print(f"   Confidence: {decision.confidence:.2f}")
        print(f"   Credit Score: {risk['credit_score']} ({risk['credit_category']})")
        print(f"   DTI Ratio: {risk['dti_ratio']:.2f} ({risk['dti_category']})")
        print(f"   Risk Score: {risk['risk_score']:.1f} ({risk['risk_level']})")
        
        if explanation['recommendations']:
            print("   Recommendations:")
            for rec in explanation['recommendations']:
                print(f"      • {rec}")
    
    print(f"\n🎊 BUSINESS RULES ENGINE TEST COMPLETED!")
