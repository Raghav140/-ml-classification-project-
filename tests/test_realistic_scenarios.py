"""
Realistic Test Scenarios for Loan Approval System
Comprehensive test suite covering various loan applicant profiles
"""

import sys
import os
import json
from typing import Dict, List, Any
from dataclasses import dataclass
from enum import Enum

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))


class ApprovalOutcome(Enum):
    """Expected approval outcomes"""
    SHOULD_APPROVE = "should_approve"
    SHOULD_REJECT = "should_reject"
    UNCERTAIN = "uncertain"


@dataclass
class TestScenario:
    """Test scenario for loan approval"""
    name: str
    description: str
    applicant_data: Dict[str, Any]
    expected_outcome: ApprovalOutcome
    expected_approval_probability: float
    risk_factors: List[str]
    business_rules_should_trigger: List[str]
    test_priority: str  # "critical", "high", "medium", "low"


class RealisticTestScenarios:
    """
    Comprehensive test scenarios for loan approval system
    Covers realistic banking industry cases
    """
    
    def __init__(self):
        """Initialize test scenarios"""
        self.scenarios = self._create_test_scenarios()
        
    def _create_test_scenarios(self) -> List[TestScenario]:
        """Create comprehensive test scenarios"""
        
        scenarios = [
            # CRITICAL SCENARIOS
            
            TestScenario(
                name="Excellent Credit High Income",
                description="Applicant with excellent credit score and high income",
                applicant_data={
                    'ApplicantIncome': 15000,
                    'CoapplicantIncome': 8000,
                    'LoanAmount': 200,
                    'Loan_Amount_Term': 360,
                    'Credit_History': 1,
                    'Gender': 'Male',
                    'Married': 'Yes',
                    'Education': 'Graduate',
                    'Self_Employed': 'No',
                    'Property_Area': 'Urban',
                    'Dependents': '1'
                },
                expected_outcome=ApprovalOutcome.SHOULD_APPROVE,
                expected_approval_probability=0.95,
                risk_factors=[],
                business_rules_should_trigger=["Excellent Credit Auto-Approve"],
                test_priority="critical"
            ),
            
            TestScenario(
                name="Very Poor Credit Low Income",
                description="Applicant with very poor credit and low income",
                applicant_data={
                    'ApplicantIncome': 1500,
                    'CoapplicantIncome': 0,
                    'LoanAmount': 300,
                    'Loan_Amount_Term': 360,
                    'Credit_History': 0,
                    'Gender': 'Male',
                    'Married': 'No',
                    'Education': 'Not Graduate',
                    'Self_Employed': 'Yes',
                    'Property_Area': 'Rural',
                    'Dependents': '3+'
                },
                expected_outcome=ApprovalOutcome.SHOULD_REJECT,
                expected_approval_probability=0.05,
                risk_factors=["Poor credit history", "Low income", "High DTI ratio", "Self-employed"],
                business_rules_should_trigger=["Very Poor Credit Auto-Reject", "Insufficient Income Auto-Reject"],
                test_priority="critical"
            ),
            
            # HIGH PRIORITY SCENARIOS
            
            TestScenario(
                name="Good Credit Moderate Income",
                description="Applicant with good credit and moderate income",
                applicant_data={
                    'ApplicantIncome': 6000,
                    'CoapplicantIncome': 2000,
                    'LoanAmount': 180,
                    'Loan_Amount_Term': 240,
                    'Credit_History': 1,
                    'Gender': 'Female',
                    'Married': 'Yes',
                    'Education': 'Graduate',
                    'Self_Employed': 'No',
                    'Property_Area': 'Semiurban',
                    'Dependents': '1'
                },
                expected_outcome=ApprovalOutcome.SHOULD_APPROVE,
                expected_approval_probability=0.80,
                risk_factors=["Moderate income"],
                business_rules_should_trigger=[],
                test_priority="high"
            ),
            
            TestScenario(
                name="Fair Credit High Loan Amount",
                description="Applicant with fair credit requesting large loan",
                applicant_data={
                    'ApplicantIncome': 5000,
                    'CoapplicantIncome': 1000,
                    'LoanAmount': 400,
                    'Loan_Amount_Term': 360,
                    'Credit_History': 1,
                    'Gender': 'Male',
                    'Married': 'Yes',
                    'Education': 'Graduate',
                    'Self_Employed': 'No',
                    'Property_Area': 'Urban',
                    'Dependents': '2'
                },
                expected_outcome=ApprovalOutcome.SHOULD_REJECT,
                expected_approval_probability=0.25,
                risk_factors=["High loan amount", "High DTI ratio", "Fair credit"],
                business_rules_should_trigger=["Excessive Loan Amount Auto-Reject"],
                test_priority="high"
            ),
            
            TestScenario(
                name="Self Employed Good Income",
                description="Self-employed applicant with good income",
                applicant_data={
                    'ApplicantIncome': 12000,
                    'CoapplicantIncome': 3000,
                    'LoanAmount': 250,
                    'Loan_Amount_Term': 240,
                    'Credit_History': 1,
                    'Gender': 'Male',
                    'Married': 'Yes',
                    'Education': 'Graduate',
                    'Self_Employed': 'Yes',
                    'Property_Area': 'Urban',
                    'Dependents': '1'
                },
                expected_outcome=ApprovalOutcome.SHOULD_APPROVE,
                expected_approval_probability=0.75,
                risk_factors=["Self-employed"],
                business_rules_should_trigger=[],
                test_priority="high"
            ),
            
            # MEDIUM PRIORITY SCENARIOS
            
            TestScenario(
                name="Low Income Small Loan",
                description="Low income applicant requesting small loan",
                applicant_data={
                    'ApplicantIncome': 2500,
                    'CoapplicantIncome': 500,
                    'LoanAmount': 80,
                    'Loan_Amount_Term': 180,
                    'Credit_History': 1,
                    'Gender': 'Female',
                    'Married': 'No',
                    'Education': 'Not Graduate',
                    'Self_Employed': 'No',
                    'Property_Area': 'Rural',
                    'Dependents': '0'
                },
                expected_outcome=ApprovalOutcome.UNCERTAIN,
                expected_approval_probability=0.45,
                risk_factors=["Low income", "Small loan amount"],
                business_rules_should_trigger=[],
                test_priority="medium"
            ),
            
            TestScenario(
                name="High Income No Credit History",
                description="High income applicant with no credit history",
                applicant_data={
                    'ApplicantIncome': 20000,
                    'CoapplicantIncome': 10000,
                    'LoanAmount': 300,
                    'Loan_Amount_Term': 360,
                    'Credit_History': 0,
                    'Gender': 'Male',
                    'Married': 'Yes',
                    'Education': 'Graduate',
                    'Self_Employed': 'No',
                    'Property_Area': 'Urban',
                    'Dependents': '2'
                },
                expected_outcome=ApprovalOutcome.UNCERTAIN,
                expected_approval_probability=0.55,
                risk_factors=["No credit history"],
                business_rules_should_trigger=[],
                test_priority="medium"
            ),
            
            TestScenario(
                name="Moderate Income Large Family",
                description="Moderate income applicant with many dependents",
                applicant_data={
                    'ApplicantIncome': 4500,
                    'CoapplicantIncome': 2000,
                    'LoanAmount': 200,
                    'Loan_Amount_Term': 240,
                    'Credit_History': 1,
                    'Gender': 'Female',
                    'Married': 'Yes',
                    'Education': 'Graduate',
                    'Self_Employed': 'No',
                    'Property_Area': 'Semiurban',
                    'Dependents': '3+'
                },
                expected_outcome=ApprovalOutcome.UNCERTAIN,
                expected_approval_probability=0.50,
                risk_factors=["Many dependents", "Moderate income"],
                business_rules_should_trigger=[],
                test_priority="medium"
            ),
            
            # EDGE CASES
            
            TestScenario(
                name="Maximum DTI Ratio",
                description="Applicant with maximum acceptable DTI ratio",
                applicant_data={
                    'ApplicantIncome': 3000,
                    'CoapplicantIncome': 1000,
                    'LoanAmount': 350,
                    'Loan_Amount_Term': 360,
                    'Credit_History': 1,
                    'Gender': 'Male',
                    'Married': 'Yes',
                    'Education': 'Graduate',
                    'Self_Employed': 'No',
                    'Property_Area': 'Urban',
                    'Dependents': '2'
                },
                expected_outcome=ApprovalOutcome.SHOULD_REJECT,
                expected_approval_probability=0.15,
                risk_factors=["Maximum DTI ratio"],
                business_rules_should_trigger=["Excessive DTI Auto-Reject"],
                test_priority="medium"
            ),
            
            TestScenario(
                name="Borderline Credit Score",
                description="Applicant with borderline credit score",
                applicant_data={
                    'ApplicantIncome': 5500,
                    'CoapplicantIncome': 2500,
                    'LoanAmount': 200,
                    'Loan_Amount_Term': 240,
                    'Credit_History': 1,  # Will be treated as borderline in some logic
                    'Gender': 'Female',
                    'Married': 'Yes',
                    'Education': 'Graduate',
                    'Self_Employed': 'No',
                    'Property_Area': 'Semiurban',
                    'Dependents': '1'
                },
                expected_outcome=ApprovalOutcome.UNCERTAIN,
                expected_approval_probability=0.60,
                risk_factors=["Borderline credit profile"],
                business_rules_should_trigger=["Borderline Case Manual Review"],
                test_priority="medium"
            ),
            
            # LOW PRIORITY SCENARIOS
            
            TestScenario(
                name="No Coapplicant Good Credit",
                description="Single applicant with good credit",
                applicant_data={
                    'ApplicantIncome': 7000,
                    'CoapplicantIncome': 0,
                    'LoanAmount': 180,
                    'Loan_Amount_Term': 240,
                    'Credit_History': 1,
                    'Gender': 'Male',
                    'Married': 'No',
                    'Education': 'Graduate',
                    'Self_Employed': 'No',
                    'Property_Area': 'Urban',
                    'Dependents': '0'
                },
                expected_outcome=ApprovalOutcome.SHOULD_APPROVE,
                expected_approval_probability=0.70,
                risk_factors=["No coapplicant"],
                business_rules_should_trigger=[],
                test_priority="low"
            ),
            
            TestScenario(
                name="Rural Property Good Profile",
                description="Good applicant with rural property",
                applicant_data={
                    'ApplicantIncome': 8000,
                    'CoapplicantIncome': 3000,
                    'LoanAmount': 200,
                    'Loan_Amount_Term': 240,
                    'Credit_History': 1,
                    'Gender': 'Female',
                    'Married': 'Yes',
                    'Education': 'Graduate',
                    'Self_Employed': 'No',
                    'Property_Area': 'Rural',
                    'Dependents': '1'
                },
                expected_outcome=ApprovalOutcome.SHOULD_APPROVE,
                expected_approval_probability=0.75,
                risk_factors=["Rural property"],
                business_rules_should_trigger=[],
                test_priority="low"
            ),
            
            TestScenario(
                name="Short Term Loan",
                description="Applicant requesting short-term loan",
                applicant_data={
                    'ApplicantIncome': 5000,
                    'CoapplicantIncome': 2000,
                    'LoanAmount': 150,
                    'Loan_Amount_Term': 60,  # Short term
                    'Credit_History': 1,
                    'Gender': 'Male',
                    'Married': 'Yes',
                    'Education': 'Graduate',
                    'Self_Employed': 'No',
                    'Property_Area': 'Urban',
                    'Dependents': '1'
                },
                expected_outcome=ApprovalOutcome.SHOULD_APPROVE,
                expected_approval_probability=0.80,
                risk_factors=["Short term loan"],
                business_rules_should_trigger=[],
                test_priority="low"
            ),
            
            TestScenario(
                name="Not Graduate Self Employed",
                description="Self-employed applicant without graduate education",
                applicant_data={
                    'ApplicantIncome': 6000,
                    'CoapplicantIncome': 2000,
                    'LoanAmount': 200,
                    'Loan_Amount_Term': 240,
                    'Credit_History': 1,
                    'Gender': 'Male',
                    'Married': 'No',
                    'Education': 'Not Graduate',
                    'Self_Employed': 'Yes',
                    'Property_Area': 'Semiurban',
                    'Dependents': '0'
                },
                expected_outcome=ApprovalOutcome.UNCERTAIN,
                expected_approval_probability=0.55,
                risk_factors=["Not graduate", "Self-employed"],
                business_rules_should_trigger=[],
                test_priority="low"
            )
        ]
        
        return scenarios
    
    def get_scenarios_by_priority(self, priority: str) -> List[TestScenario]:
        """Get scenarios by priority level"""
        return [s for s in self.scenarios if s.test_priority == priority]
    
    def get_scenarios_by_outcome(self, outcome: ApprovalOutcome) -> List[TestScenario]:
        """Get scenarios by expected outcome"""
        return [s for s in self.scenarios if s.expected_outcome == outcome]
    
    def calculate_financial_metrics(self, applicant_data: Dict) -> Dict:
        """Calculate financial metrics for an applicant"""
        # Extract basic information
        applicant_income = applicant_data.get('ApplicantIncome', 0)
        coapplicant_income = applicant_data.get('CoapplicantIncome', 0)
        total_income = applicant_income + coapplicant_income
        loan_amount = applicant_data.get('LoanAmount', 0) * 1000
        loan_term = applicant_data.get('Loan_Amount_Term', 360)
        
        # Calculate DTI ratio
        monthly_income = total_income
        monthly_rate = 0.10 / 12  # 10% annual interest
        monthly_payment = (loan_amount * monthly_rate * 
                         (1 + monthly_rate) ** loan_term) / ((1 + monthly_rate) ** loan_term - 1)
        dti_ratio = monthly_payment / monthly_income if monthly_income > 0 else 1.0
        
        # Calculate loan-to-income ratio
        annual_income = total_income * 12
        lti_ratio = loan_amount / annual_income if annual_income > 0 else 10.0
        
        # Credit score estimation
        credit_history = applicant_data.get('Credit_History', 0)
        credit_score = credit_history * 850  # Convert to 0-850 scale
        
        return {
            'total_monthly_income': monthly_income,
            'monthly_payment': monthly_payment,
            'dti_ratio': dti_ratio,
            'annual_income': annual_income,
            'loan_to_income_ratio': lti_ratio,
            'credit_score': credit_score,
            'loan_amount': loan_amount
        }
    
    def validate_scenario_logic(self, scenario: TestScenario) -> Dict:
        """Validate if scenario logic is realistic"""
        metrics = self.calculate_financial_metrics(scenario.applicant_data)
        
        validation = {
            'scenario_name': scenario.name,
            'is_realistic': True,
            'warnings': [],
            'financial_metrics': metrics,
            'logic_validation': {}
        }
        
        # Check income realism
        if metrics['annual_income'] < 12000:
            validation['warnings'].append("Very low annual income")
        
        if metrics['annual_income'] > 500000:
            validation['warnings'].append("Extremely high annual income")
        
        # Check DTI ratio
        if metrics['dti_ratio'] > 1.0:
            validation['warnings'].append("DTI ratio exceeds 100%")
            validation['is_realistic'] = False
        
        # Check loan amount realism
        if metrics['loan_amount'] > 1000000:
            validation['warnings'].append("Very large loan amount")
        
        if metrics['loan_amount'] < 10000:
            validation['warnings'].append("Very small loan amount")
        
        # Validate expected outcome vs metrics
        if scenario.expected_outcome == ApprovalOutcome.SHOULD_APPROVE:
            if metrics['credit_score'] < 500:
                validation['warnings'].append("Expected approval but very low credit score")
            
            if metrics['dti_ratio'] > 0.6:
                validation['warnings'].append("Expected approval but high DTI ratio")
        
        elif scenario.expected_outcome == ApprovalOutcome.SHOULD_REJECT:
            if metrics['credit_score'] > 750 and metrics['dti_ratio'] < 0.3:
                validation['warnings'].append("Expected rejection but excellent profile")
        
        return validation
    
    def run_scenario_validation(self) -> Dict:
        """Validate all scenarios"""
        results = {
            'total_scenarios': len(self.scenarios),
            'valid_scenarios': 0,
            'scenarios_with_warnings': 0,
            'validation_results': []
        }
        
        for scenario in self.scenarios:
            validation = self.validate_scenario_logic(scenario)
            results['validation_results'].append(validation)
            
            if validation['is_realistic']:
                results['valid_scenarios'] += 1
            
            if validation['warnings']:
                results['scenarios_with_warnings'] += 1
        
        return results
    
    def export_scenarios(self, filepath: str):
        """Export scenarios to JSON file"""
        scenarios_data = []
        
        for scenario in self.scenarios:
            scenario_dict = {
                'name': scenario.name,
                'description': scenario.description,
                'applicant_data': scenario.applicant_data,
                'expected_outcome': scenario.expected_outcome.value,
                'expected_approval_probability': scenario.expected_approval_probability,
                'risk_factors': scenario.risk_factors,
                'business_rules_should_trigger': scenario.business_rules_should_trigger,
                'test_priority': scenario.test_priority,
                'financial_metrics': self.calculate_financial_metrics(scenario.applicant_data)
            }
            scenarios_data.append(scenario_dict)
        
        with open(filepath, 'w') as f:
            json.dump(scenarios_data, f, indent=2)
        
        print(f"✅ Scenarios exported to {filepath}")


def main():
    """Main function to run test scenarios"""
    print("🧪 REALISTIC TEST SCENARIOS FOR LOAN APPROVAL SYSTEM")
    print("=" * 60)
    
    # Create test scenarios
    test_scenarios = RealisticTestScenarios()
    
    # Print summary
    print(f"\n📊 SCENARIO SUMMARY:")
    print(f"   Total scenarios: {len(test_scenarios.scenarios)}")
    
    # Count by priority
    priorities = {}
    for scenario in test_scenarios.scenarios:
        priorities[scenario.test_priority] = priorities.get(scenario.test_priority, 0) + 1
    
    for priority, count in priorities.items():
        print(f"   {priority.title()}: {count}")
    
    # Count by expected outcome
    outcomes = {}
    for scenario in test_scenarios.scenarios:
        outcomes[scenario.expected_outcome.value] = outcomes.get(scenario.expected_outcome.value, 0) + 1
    
    print(f"\n🎯 EXPECTED OUTCOMES:")
    for outcome, count in outcomes.items():
        print(f"   {outcome.replace('_', ' ').title()}: {count}")
    
    # Validate scenarios
    print(f"\n🔍 VALIDATING SCENARIOS...")
    validation_results = test_scenarios.run_scenario_validation()
    
    print(f"   Valid scenarios: {validation_results['valid_scenarios']}/{validation_results['total_scenarios']}")
    print(f"   Scenarios with warnings: {validation_results['scenarios_with_warnings']}")
    
    # Show scenarios with warnings
    if validation_results['scenarios_with_warnings'] > 0:
        print(f"\n⚠️  SCENARIOS WITH WARNINGS:")
        for result in validation_results['validation_results']:
            if result['warnings']:
                print(f"   • {result['scenario_name']}: {', '.join(result['warnings'])}")
    
    # Show critical scenarios
    critical_scenarios = test_scenarios.get_scenarios_by_priority("critical")
    print(f"\n🚨 CRITICAL SCENARIOS ({len(critical_scenarios)}):")
    for scenario in critical_scenarios:
        metrics = test_scenarios.calculate_financial_metrics(scenario.applicant_data)
        print(f"   • {scenario.name}")
        print(f"     Expected: {scenario.expected_outcome.value}")
        print(f"     Credit Score: {metrics['credit_score']}")
        print(f"     DTI Ratio: {metrics['dti_ratio']:.3f}")
        print(f"     Loan Amount: ${metrics['loan_amount']:,.0f}")
    
    # Export scenarios
    os.makedirs('tests', exist_ok=True)
    test_scenarios.export_scenarios('tests/test_scenarios.json')
    
    print(f"\n💾 Test scenarios exported to tests/test_scenarios.json")
    print(f"🎊 REALISTIC TEST SCENARIOS COMPLETED!")


if __name__ == "__main__":
    main()
