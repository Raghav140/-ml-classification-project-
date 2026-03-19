"""
CLI Tool for Loan Approval Predictor
Command-line interface for training, evaluation, and prediction
"""

import argparse
import sys
import os
import json
import pandas as pd
from pathlib import Path
import logging

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from train_models import ModelTrainer
from evaluate_models import ModelEvaluator
from predict import LoanPredictor


def setup_logging(verbose=False):
    """Setup logging configuration"""
    level = logging.DEBUG if verbose else logging.INFO
    Path('logs').mkdir(exist_ok=True)
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('logs/cli.log')
        ]
    )


def train_command(args):
    """Handle train command"""
    print("🚀 Starting model training...")
    
    try:
        trainer = ModelTrainer()
        best_model, comparison_df = trainer.run_training_pipeline()
        
        print("✅ Training completed successfully!")
        print(f"📊 Best model: {trainer.best_model_name}")
        print(f"🎯 Best F1 Score: {comparison_df.iloc[0]['F1 Score']:.4f}")
        
        if args.output:
            comparison_df.to_csv(args.output, index=False)
            print(f"💾 Comparison results saved to {args.output}")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        sys.exit(1)


def evaluate_command(args):
    """Handle evaluate command"""
    print("📊 Starting model evaluation...")
    
    try:
        evaluator = ModelEvaluator()
        metrics, feature_importance = evaluator.run_evaluation()
        
        print("✅ Evaluation completed successfully!")
        print(f"🎯 Model: {evaluator.model_metadata['model_name']}")
        print(f"📈 Accuracy: {metrics['accuracy']:.4f}")
        print(f"🎯 F1 Score: {metrics['f1_score']:.4f}")
        
        if 'roc_auc' in metrics:
            print(f"📊 ROC AUC: {metrics['roc_auc']:.4f}")
        
        if args.output and feature_importance is not None:
            feature_importance.to_csv(args.output, index=False)
            print(f"💾 Feature importance saved to {args.output}")
        
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        sys.exit(1)


def predict_command(args):
    """Handle predict command"""
    print("🔮 Making prediction...")
    
    try:
        predictor = LoanPredictor()
        predictor.load_model_and_components()
        
        if args.input:
            # Read input from file
            if args.input.endswith('.json'):
                with open(args.input, 'r') as f:
                    data = json.load(f)
            elif args.input.endswith('.csv'):
                df = pd.read_csv(args.input)
                if len(df) == 1:
                    data = df.iloc[0].to_dict()
                else:
                    # Batch prediction
                    results = predictor.predict_batch(df.to_dict('records'))
                    print(f"✅ Batch prediction completed for {len(results)} applicants")
                    
                    if args.output:
                        results_df = pd.DataFrame(results)
                        final_df = pd.concat([df, results_df], axis=1)
                        final_df.to_csv(args.output, index=False)
                        print(f"💾 Results saved to {args.output}")
                    
                    return
            else:
                print("❌ Unsupported file format. Use JSON or CSV.")
                sys.exit(1)
        else:
            # Interactive input
            print("📝 Please provide applicant information:")
            data = {
                'ApplicantIncome': float(input("Applicant Income: ")),
                'CoapplicantIncome': float(input("Coapplicant Income: ")),
                'LoanAmount': float(input("Loan Amount (in thousands): ")),
                'Loan_Amount_Term': int(input("Loan Term (months): ")),
                'Credit_History': int(input("Credit History (0 or 1): ")),
                'Gender': input("Gender (Male/Female): "),
                'Married': input("Married (Yes/No): "),
                'Education': input("Education (Graduate/Not Graduate): "),
                'Self_Employed': input("Self Employed (Yes/No): "),
                'Property_Area': input("Property Area (Urban/Semiurban/Rural): "),
                'Dependents': input("Dependents (0/1/2/3+): ")
            }
        
        # Make prediction
        result = predictor.predict_single(data)
        
        # Display result
        print("\n" + "="*50)
        print("🎯 PREDICTION RESULT")
        print("="*50)
        print(f"Status: {'✅ APPROVED' if result['approved'] else '❌ REJECTED'}")
        print(f"Confidence: {result['confidence']:.1%}")
        
        if result['probability']:
            print(f"Approval Probability: {result['probability']['approved']:.1%}")
            print(f"Rejection Probability: {result['probability']['rejected']:.1%}")
        
        print(f"Model: {result['model_name']}")
        print(f"Model F1 Score: {result['model_f1_score']:.4f}")
        print("="*50)
        
        # Save result if output specified
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(result, f, indent=2)
            print(f"💾 Result saved to {args.output}")
        
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        sys.exit(1)


def info_command(args):
    """Handle info command"""
    print("📋 Getting model information...")
    
    try:
        predictor = LoanPredictor()
        predictor.load_model_and_components()
        model_info = predictor.get_model_info()
        
        print("\n" + "="*50)
        print("🤖 MODEL INFORMATION")
        print("="*50)
        print(f"Model Name: {model_info['model_name']}")
        print(f"Model Type: {model_info['model_type']}")
        print(f"Number of Features: {model_info['number_of_features']}")
        print(f"Training F1 Score: {model_info['training_f1_score']:.4f}")
        print(f"CV Mean F1 Score: {model_info['cv_mean_f1_score']:.4f}")
        print(f"CV Std F1 Score: {model_info['cv_std_f1_score']:.4f}")
        
        if args.verbose:
            print(f"\n📊 Features ({len(model_info['feature_names'])}):")
            for i, feature in enumerate(model_info['feature_names'], 1):
                print(f"  {i:2d}. {feature}")
        
        print("="*50)
        
    except Exception as e:
        print(f"❌ Failed to get model info: {e}")
        sys.exit(1)


def validate_command(args):
    """Handle validate command"""
    print("🔍 Validating input data...")
    
    try:
        predictor = LoanPredictor()
        predictor.load_model_and_components()
        
        if args.input.endswith('.json'):
            with open(args.input, 'r') as f:
                data = json.load(f)
        elif args.input.endswith('.csv'):
            df = pd.read_csv(args.input)
            data = df.to_dict('records')
        else:
            print("❌ Unsupported file format. Use JSON or CSV.")
            sys.exit(1)
        
        # Validate data
        if isinstance(data, list):
            # Batch validation
            print(f"📝 Validating {len(data)} records...")
            valid_count = 0
            for i, record in enumerate(data):
                is_valid, error_msg = predictor.validate_input_data(record)
                if is_valid:
                    valid_count += 1
                else:
                    print(f"❌ Record {i+1}: {error_msg}")
            
            print(f"✅ Valid records: {valid_count}/{len(data)}")
            
        else:
            # Single record validation
            is_valid, error_msg = predictor.validate_input_data(data)
            if is_valid:
                print("✅ Input data is valid!")
            else:
                print(f"❌ Invalid input data: {error_msg}")
                sys.exit(1)
        
    except Exception as e:
        print(f"❌ Validation failed: {e}")
        sys.exit(1)


def demo_command(args):
    """Handle demo command"""
    print("🎭 Running demo prediction...")
    
    try:
        predictor = LoanPredictor()
        predictor.load_model_and_components()
        
        # Demo data
        demo_applicants = [
            {
                'name': 'Strong Candidate',
                'data': {
                    'ApplicantIncome': 8000,
                    'CoapplicantIncome': 3000,
                    'LoanAmount': 200,
                    'Loan_Amount_Term': 360,
                    'Credit_History': 1,
                    'Gender': 'Male',
                    'Married': 'Yes',
                    'Education': 'Graduate',
                    'Self_Employed': 'No',
                    'Property_Area': 'Urban',
                    'Dependents': '1'
                }
            },
            {
                'name': 'Weak Candidate',
                'data': {
                    'ApplicantIncome': 2000,
                    'CoapplicantIncome': 0,
                    'LoanAmount': 300,
                    'Loan_Amount_Term': 180,
                    'Credit_History': 0,
                    'Gender': 'Female',
                    'Married': 'No',
                    'Education': 'Not Graduate',
                    'Self_Employed': 'Yes',
                    'Property_Area': 'Rural',
                    'Dependents': '3+'
                }
            }
        ]
        
        print("\n" + "="*60)
        print("🎭 DEMO PREDICTIONS")
        print("="*60)
        
        for applicant in demo_applicants:
            print(f"\n📋 Applicant: {applicant['name']}")
            print("-" * 40)
            
            result = predictor.predict_single(applicant['data'])
            
            status = "✅ APPROVED" if result['approved'] else "❌ REJECTED"
            print(f"Result: {status}")
            print(f"Confidence: {result['confidence']:.1%}")
            
            if result['probability']:
                print(f"Approval Probability: {result['probability']['approved']:.1%}")
        
        print("\n" + "="*60)
        print("✅ Demo completed successfully!")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        sys.exit(1)


def main():
    """Main CLI function"""
    parser = argparse.ArgumentParser(
        description="Loan Approval Predictor CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py train                    # Train all models
  python main.py evaluate                  # Evaluate best model
  python main.py predict --input data.json # Predict from JSON file
  python main.py predict                   # Interactive prediction
  python main.py info                      # Show model information
  python main.py demo                      # Run demo predictions
        """
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train ML models')
    train_parser.add_argument(
        '--output', '-o',
        help='Output file for comparison results'
    )
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate model performance')
    eval_parser.add_argument(
        '--output', '-o',
        help='Output file for feature importance'
    )
    
    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Make predictions')
    predict_parser.add_argument(
        '--input', '-i',
        help='Input file (JSON or CSV)'
    )
    predict_parser.add_argument(
        '--output', '-o',
        help='Output file for results'
    )
    
    # Info command
    info_parser = subparsers.add_parser('info', help='Show model information')
    info_parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Show detailed information including features'
    )
    
    # Validate command
    validate_parser = subparsers.add_parser('validate', help='Validate input data')
    validate_parser.add_argument(
        '--input', '-i',
        required=True,
        help='Input file to validate (JSON or CSV)'
    )
    
    # Demo command
    demo_parser = subparsers.add_parser('demo', help='Run demo predictions')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    
    # Handle commands
    if args.command == 'train':
        train_command(args)
    elif args.command == 'evaluate':
        evaluate_command(args)
    elif args.command == 'predict':
        predict_command(args)
    elif args.command == 'info':
        info_command(args)
    elif args.command == 'validate':
        validate_command(args)
    elif args.command == 'demo':
        demo_command(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
