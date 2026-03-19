"""
Realistic Data Generator for Loan Approval Predictor
Generates realistic loan application data with proper correlations and risk patterns
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
import random
from datetime import datetime, timedelta


class RealisticDataGenerator:
    """
    Generates realistic loan application data that mirrors real-world patterns
    including proper correlations between income, credit history, and approval rates
    """
    
    def __init__(self, num_samples: int = 1000, seed: int = 42):
        """
        Initialize the realistic data generator
        
        Args:
            num_samples (int): Number of samples to generate
            seed (int): Random seed for reproducibility
        """
        self.num_samples = num_samples
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)
        
        # Realistic income distribution parameters
        self.income_params = {
            'min_income': 1500,
            'max_income': 25000,
            'median_income': 4500,
            'income_std': 2000
        }
        
        # Realistic loan amount parameters (in thousands)
        self.loan_params = {
            'min_loan': 10,
            'max_loan': 1000,
            'typical_loan': 150,
            'loan_std': 100
        }
        
        # Approval rates by credit score range
        self.approval_rates = {
            'excellent_credit': 0.85,  # 750+ score
            'good_credit': 0.70,       # 700-749 score
            'fair_credit': 0.45,       # 650-699 score
            'poor_credit': 0.20,       # 600-649 score
            'bad_credit': 0.05         # <600 score
        }
    
    def generate_realistic_income(self, education: str, experience_years: int, self_employed: bool) -> float:
        """
        Generate realistic income based on education, experience, and employment type
        
        Args:
            education (str): Education level
            experience_years (int): Years of experience
            self_employed (bool): Whether self-employed
            
        Returns:
            float: Monthly income
        """
        base_income = np.random.lognormal(np.log(self.income_params['median_income']), 0.6)
        
        # Education multiplier
        education_multipliers = {
            'Graduate': 1.3,
            'Not Graduate': 0.8
        }
        
        # Experience multiplier (diminishing returns)
        experience_multiplier = 1.0 + min(experience_years / 20, 0.5)
        
        # Self-employment penalty/bonus
        self_employed_multiplier = 0.85 if self_employed else 1.0
        
        # Apply multipliers
        income = base_income * education_multipliers.get(education, 1.0) * experience_multiplier * self_employed_multiplier
        
        # Add some randomness
        income *= np.random.uniform(0.8, 1.2)
        
        # Ensure within realistic bounds
        return max(self.income_params['min_income'], min(self.income_params['max_income'], income))
    
    def generate_credit_score(self, income: float, age: int, payment_history: bool, employment_stable: bool) -> int:
        """
        Generate realistic credit score based on multiple factors
        
        Args:
            income (float): Monthly income
            age (int): Age of applicant
            payment_history (bool): Whether payment history is good
            employment_stable (bool): Whether employment is stable
            
        Returns:
            int: Credit score (300-850)
        """
        # Base score
        base_score = 650
        
        # Income impact (higher income = better score)
        if income > 10000:
            base_score += 80
        elif income > 7000:
            base_score += 50
        elif income > 5000:
            base_score += 20
        elif income < 3000:
            base_score -= 40
        
        # Age impact (older = better score, up to a point)
        if age > 50:
            base_score += 30
        elif age > 35:
            base_score += 15
        elif age < 25:
            base_score -= 20
        
        # Payment history (most important factor)
        if payment_history:
            base_score += 120
        else:
            base_score -= 100
        
        # Employment stability
        if employment_stable:
            base_score += 20
        else:
            base_score -= 30
        
        # Add randomness
        base_score += np.random.normal(0, 30)
        
        # Ensure within bounds
        return max(300, min(850, int(base_score)))
    
    def calculate_approval_probability(self, credit_score: int, dti_ratio: float, loan_to_income: float, 
                                     employment_stable: bool, has_coapplicant: bool) -> float:
        """
        Calculate realistic approval probability based on multiple factors
        
        Args:
            credit_score (int): Credit score
            dti_ratio (float): Debt-to-income ratio
            loan_to_income (float): Loan-to-income ratio
            employment_stable (bool): Employment stability
            has_coapplicant (bool): Has coapplicant
            
        Returns:
            float: Approval probability (0-1)
        """
        # Base approval rate by credit score
        if credit_score >= 750:
            base_prob = self.approval_rates['excellent_credit']
        elif credit_score >= 700:
            base_prob = self.approval_rates['good_credit']
        elif credit_score >= 650:
            base_prob = self.approval_rates['fair_credit']
        elif credit_score >= 600:
            base_prob = self.approval_rates['poor_credit']
        else:
            base_prob = self.approval_rates['bad_credit']
        
        # Adjust for debt-to-income ratio
        if dti_ratio > 0.43:
            base_prob *= 0.1  # Almost certain rejection
        elif dti_ratio > 0.36:
            base_prob *= 0.3  # Significant penalty
        elif dti_ratio > 0.28:
            base_prob *= 0.7  # Moderate penalty
        elif dti_ratio < 0.20:
            base_prob *= 1.2  # Bonus for low DTI
        
        # Adjust for loan-to-income ratio
        if loan_to_income > 5.0:
            base_prob *= 0.5  # Significant penalty
        elif loan_to_income > 3.0:
            base_prob *= 0.8  # Moderate penalty
        elif loan_to_income < 1.0:
            base_prob *= 1.1  # Small bonus
        
        # Adjust for employment stability
        if not employment_stable:
            base_prob *= 0.7
        
        # Adjust for coapplicant
        if has_coapplicant:
            base_prob *= 1.15
        
        # Add randomness and ensure within bounds
        base_prob *= np.random.uniform(0.9, 1.1)
        return max(0.01, min(0.99, base_prob))
    
    def generate_realistic_dataset(self) -> pd.DataFrame:
        """
        Generate a complete realistic loan dataset
        
        Returns:
            pd.DataFrame: Realistic loan application dataset
        """
        data = []
        
        for i in range(self.num_samples):
            # Generate basic demographics
            age = np.random.randint(21, 70)
            gender = np.random.choice(['Male', 'Female'], p=[0.6, 0.4])
            married = np.random.choice(['Yes', 'No'], p=[0.65, 0.35])
            
            # Generate education and employment
            education = np.random.choice(['Graduate', 'Not Graduate'], p=[0.6, 0.4])
            self_employed = np.random.choice(['Yes', 'No'], p=[0.15, 0.85])
            
            # Experience based on age
            experience_years = max(0, age - 22 - np.random.randint(0, 10))
            employment_stable = np.random.choice([True, False], p=[0.8, 0.2])
            
            # Generate dependents based on age and marital status
            if married and age > 30:
                dependents_probs = [0.2, 0.3, 0.3, 0.2]  # 0, 1, 2, 3+
            elif married:
                dependents_probs = [0.4, 0.4, 0.15, 0.05]
            else:
                dependents_probs = [0.7, 0.2, 0.08, 0.02]
            
            dependents = np.random.choice(['0', '1', '2', '3+'], p=dependents_probs)
            
            # Generate income
            applicant_income = self.generate_realistic_income(education, experience_years, self_employed)
            
            # Generate coapplicant (more likely if married)
            has_coapplicant = married and np.random.choice([True, False], p=[0.6, 0.4])
            if has_coapplicant:
                coapplicant_income = self.generate_realistic_income(education, experience_years, False)
            else:
                coapplicant_income = 0
            
            total_income = applicant_income + coapplicant_income
            
            # Generate credit score
            payment_history = np.random.choice([True, False], p=[0.85, 0.15])
            credit_score = self.generate_credit_score(total_income, age, payment_history, employment_stable)
            credit_history = 1 if credit_score >= 600 else 0
            
            # Generate property area (correlated with income)
            if total_income > 8000:
                area_probs = [0.5, 0.35, 0.15]  # Urban, Semiurban, Rural
            elif total_income > 4000:
                area_probs = [0.3, 0.45, 0.25]
            else:
                area_probs = [0.2, 0.3, 0.5]
            
            property_area = np.random.choice(['Urban', 'Semiurban', 'Rural'], p=area_probs)
            
            # Generate loan amount (correlated with income)
            max_loan_ratio = 5.0 if credit_score >= 700 else 3.0
            max_loan = (total_income * 12) * max_loan_ratio / 1000  # Convert to thousands
            
            # Typical loan request is 20-40% of maximum
            typical_loan = max_loan * np.random.uniform(0.2, 0.4)
            loan_amount = max(self.loan_params['min_loan'], min(self.loan_params['max_loan'], typical_loan))
            
            # Generate loan term (correlated with loan amount)
            if loan_amount > 300:
                term_probs = [0.1, 0.1, 0.2, 0.6]  # 120, 180, 240, 360
            elif loan_amount > 100:
                term_probs = [0.05, 0.15, 0.3, 0.5]
            else:
                term_probs = [0.1, 0.2, 0.4, 0.3]
            
            loan_term = np.random.choice([120, 180, 240, 360], p=term_probs)
            
            # Calculate financial ratios
            monthly_payment = (loan_amount * 1000) / (loan_term / 12)
            existing_debts = total_income * np.random.uniform(0.05, 0.15)  # 5-15% of income
            dti_ratio = (monthly_payment + existing_debts) / total_income
            loan_to_income = (loan_amount * 1000) / (total_income * 12)
            
            # Calculate approval probability
            approval_prob = self.calculate_approval_probability(
                credit_score, dti_ratio, loan_to_income, employment_stable, has_coapplicant
            )
            
            # Make final decision
            approved = np.random.random() < approval_prob
            
            # Create record
            record = {
                'Loan_ID': f'LP{i+1:04d}',
                'Gender': gender,
                'Married': married,
                'Dependents': dependents,
                'Education': education,
                'Self_Employed': self_employed,
                'ApplicantIncome': int(applicant_income),
                'CoapplicantIncome': int(coapplicant_income),
                'LoanAmount': int(loan_amount),
                'Loan_Amount_Term': loan_term,
                'Credit_History': credit_history,
                'Property_Area': property_area,
                'Loan_Status': 'Y' if approved else 'N',
                # Additional realistic fields
                'Age': age,
                'CreditScore': credit_score,
                'DebtToIncomeRatio': dti_ratio,
                'LoanToIncomeRatio': loan_to_income,
                'EmploymentStable': employment_stable,
                'HasCoapplicant': has_coapplicant,
                'ApprovalProbability': approval_prob
            }
            
            data.append(record)
        
        return pd.DataFrame(data)
    
    def generate_test_scenarios(self) -> List[Dict]:
        """
        Generate specific test scenarios for validation
        
        Returns:
            List[Dict]: Test scenarios covering different risk profiles
        """
        scenarios = [
            # Excellent candidate
            {
                'name': 'Excellent Candidate - High Income, Good Credit',
                'data': {
                    'ApplicantIncome': 12000,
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
                'expected_approval': True,
                'expected_approval_prob': 0.8
            },
            
            # Poor candidate
            {
                'name': 'Poor Candidate - Low Income, Bad Credit',
                'data': {
                    'ApplicantIncome': 2000,
                    'CoapplicantIncome': 0,
                    'LoanAmount': 150,
                    'Loan_Amount_Term': 360,
                    'Credit_History': 0,
                    'Gender': 'Female',
                    'Married': 'No',
                    'Education': 'Not Graduate',
                    'Self_Employed': 'Yes',
                    'Property_Area': 'Rural',
                    'Dependents': '0'
                },
                'expected_approval': False,
                'expected_approval_prob': 0.1
            },
            
            # Borderline candidate
            {
                'name': 'Borderline Candidate - Moderate Risk',
                'data': {
                    'ApplicantIncome': 4500,
                    'CoapplicantIncome': 0,
                    'LoanAmount': 180,
                    'Loan_Amount_Term': 240,
                    'Credit_History': 1,
                    'Gender': 'Male',
                    'Married': 'No',
                    'Education': 'Graduate',
                    'Self_Employed': 'No',
                    'Property_Area': 'Semiurban',
                    'Dependents': '0'
                },
                'expected_approval': None,  # Could go either way
                'expected_approval_prob': 0.5
            },
            
            # High debt-to-income ratio
            {
                'name': 'High DTI - Risky Debt Load',
                'data': {
                    'ApplicantIncome': 3000,
                    'CoapplicantIncome': 1000,
                    'LoanAmount': 250,
                    'Loan_Amount_Term': 360,
                    'Credit_History': 1,
                    'Gender': 'Female',
                    'Married': 'Yes',
                    'Education': 'Graduate',
                    'Self_Employed': 'No',
                    'Property_Area': 'Urban',
                    'Dependents': '2'
                },
                'expected_approval': False,
                'expected_approval_prob': 0.2
            },
            
            # Large loan with good credit
            {
                'name': 'Large Loan - Good Credit Profile',
                'data': {
                    'ApplicantIncome': 15000,
                    'CoapplicantIncome': 10000,
                    'LoanAmount': 500,
                    'Loan_Amount_Term': 360,
                    'Credit_History': 1,
                    'Gender': 'Male',
                    'Married': 'Yes',
                    'Education': 'Graduate',
                    'Self_Employed': 'No',
                    'Property_Area': 'Urban',
                    'Dependents': '2'
                },
                'expected_approval': True,
                'expected_approval_prob': 0.7
            },
            
            # Self-employed with good income
            {
                'name': 'Self-Employed - High Income',
                'data': {
                    'ApplicantIncome': 10000,
                    'CoapplicantIncome': 0,
                    'LoanAmount': 200,
                    'Loan_Amount_Term': 240,
                    'Credit_History': 1,
                    'Gender': 'Male',
                    'Married': 'No',
                    'Education': 'Graduate',
                    'Self_Employed': 'Yes',
                    'Property_Area': 'Urban',
                    'Dependents': '0'
                },
                'expected_approval': True,
                'expected_approval_prob': 0.6
            }
        ]
        
        return scenarios
    
    def generate_single_applicant(self) -> Dict:
        """
        Generate a single realistic applicant for testing
        
        Returns:
            Dict: Single applicant data
        """
        # Generate a balanced applicant with moderate risk
        applicant_data = {
            'ApplicantIncome': np.random.normal(5000, 2000),
            'CoapplicantIncome': np.random.normal(2000, 1500),
            'LoanAmount': np.random.normal(150, 50),
            'Loan_Amount_Term': np.random.choice([180, 240, 360, 480]),
            'Credit_History': np.random.choice([0, 1], p=[0.15, 0.85]),
            'Gender': np.random.choice(['Male', 'Female']),
            'Married': np.random.choice(['Yes', 'No'], p=[0.6, 0.4]),
            'Education': np.random.choice(['Graduate', 'Not Graduate'], p=[0.7, 0.3]),
            'Self_Employed': np.random.choice(['Yes', 'No'], p=[0.15, 0.85]),
            'Property_Area': np.random.choice(['Urban', 'Semiurban', 'Rural'], p=[0.4, 0.35, 0.25]),
            'Dependents': np.random.choice(['0', '1', '2', '3+'], p=[0.3, 0.3, 0.2, 0.2])
        }
        
        # Ensure positive values
        applicant_data['ApplicantIncome'] = max(1000, applicant_data['ApplicantIncome'])
        applicant_data['CoapplicantIncome'] = max(0, applicant_data['CoapplicantIncome'])
        applicant_data['LoanAmount'] = max(50, min(500, applicant_data['LoanAmount']))
        
        return applicant_data
    
    def analyze_dataset_characteristics(self, df: pd.DataFrame) -> Dict:
        """
        Analyze the generated dataset to ensure realism
        
        Args:
            df (pd.DataFrame): Generated dataset
            
        Returns:
            Dict: Dataset characteristics
        """
        analysis = {
            'total_records': len(df),
            'approval_rate': df['Loan_Status'].value_counts(normalize=True).get('Y', 0),
            'avg_income': df['ApplicantIncome'].mean(),
            'avg_loan_amount': df['LoanAmount'].mean(),
            'credit_distribution': {
                'mean': df['CreditScore'].mean() if 'CreditScore' in df.columns else None,
                'std': df['CreditScore'].std() if 'CreditScore' in df.columns else None
            },
            'dti_stats': {
                'mean': df['DebtToIncomeRatio'].mean() if 'DebtToIncomeRatio' in df.columns else None,
                'median': df['DebtToIncomeRatio'].median() if 'DebtToIncomeRatio' in df.columns else None
            },
            'approval_by_credit': {},
            'approval_by_income': {}
        }
        
        # Approval rates by credit score ranges
        if 'CreditScore' in df.columns:
            df['CreditRange'] = pd.cut(df['CreditScore'], 
                                     bins=[0, 600, 650, 700, 750, 850],
                                     labels=['<600', '600-649', '650-699', '700-749', '750+'])
            approval_by_credit = df.groupby('CreditRange')['Loan_Status'].value_counts(normalize=True).unstack()
            analysis['approval_by_credit'] = approval_by_credit.to_dict()
        
        # Approval rates by income ranges
        df['IncomeRange'] = pd.cut(df['ApplicantIncome'], 
                                  bins=[0, 3000, 5000, 8000, float('inf')],
                                  labels=['<3k', '3k-5k', '5k-8k', '8k+'])
        approval_by_income = df.groupby('IncomeRange')['Loan_Status'].value_counts(normalize=True).unstack()
        analysis['approval_by_income'] = approval_by_income.to_dict()
        
        return analysis


if __name__ == "__main__":
    # Example usage
    generator = RealisticDataGenerator(num_samples=1000)
    
    # Generate realistic dataset
    df = generator.generate_realistic_dataset()
    
    print("Generated Realistic Dataset:")
    print(f"Total records: {len(df)}")
    print(f"Approval rate: {df['Loan_Status'].value_counts(normalize=True).get('Y', 0):.1%}")
    print(f"Average income: ${df['ApplicantIncome'].mean():,.0f}")
    print(f"Average loan amount: ${df['LoanAmount'].mean():,.0f}k")
    
    # Generate test scenarios
    scenarios = generator.generate_test_scenarios()
    print(f"\nGenerated {len(scenarios)} test scenarios")
    
    # Analyze dataset
    analysis = generator.analyze_dataset_characteristics(df)
    print(f"\nDataset Analysis:")
    print(f"Credit score mean: {analysis['credit_distribution']['mean']:.0f}")
    print(f"DTI ratio mean: {analysis['dti_stats']['mean']:.2%}")
    
    # Save dataset
    df.to_csv('data/realistic_loan_data.csv', index=False)
    print("\nDataset saved to data/realistic_loan_data.csv")
