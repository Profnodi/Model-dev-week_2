# Import necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                             roc_auc_score, roc_curve, accuracy_score)
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# ============================================================================
# STEP 1: LOAD YOUR DATA
# ============================================================================
# Replace 'your_dataset.csv' with your actual Kaggle dataset filename
# Common health datasets: disease_data.csv, health_records.csv, outbreak_data.csv

def load_data(filepath):
    """
    Load dataset from CSV file
    """
    try:
        df = pd.read_csv(filepath)
        print(f"Dataset loaded successfully!")
        print(f"Shape: {df.shape}")
        print(f"\nFirst few rows:")
        print(df.head())
        print(f"\nColumn names:")
        print(df.columns.tolist())
        print(f"\nData types:")
        print(df.dtypes)
        print(f"\nMissing values:")
        print(df.isnull().sum())
        return df
    except FileNotFoundError:
        print(f"Error: File '{filepath}' not found!")
        print("Creating sample dataset for demonstration...")
        return create_sample_health_data()

def create_sample_health_data():
    """
    Create sample health data for demonstration
    """
    n_samples = 1000
    
    data = {
        'age': np.random.randint(0, 90, n_samples),
        'temperature': np.random.uniform(36.5, 40.5, n_samples),
        'symptoms_count': np.random.randint(0, 10, n_samples),
        'population_density': np.random.uniform(100, 10000, n_samples),
        'previous_cases': np.random.randint(0, 100, n_samples),
        'vaccination_rate': np.random.uniform(0, 100, n_samples),
        'season': np.random.choice(['Winter', 'Spring', 'Summer', 'Fall'], n_samples),
        'region': np.random.choice(['North', 'South', 'East', 'West'], n_samples),
        'outbreak': np.random.choice([0, 1], n_samples, p=[0.7, 0.3])  # Target variable
    }
    
    df = pd.DataFrame(data)
    print("Sample dataset created for demonstration")
    return df

# ============================================================================
# STEP 2: DATA PREPROCESSING
# ============================================================================

def preprocess_data(df, target_column='outbreak'):
    """
    Preprocess the health data
    
    Parameters:
    - df: DataFrame containing health data
    - target_column: name of the target variable (default: 'outbreak')
    """
    print("\n" + "="*60)
    print("PREPROCESSING DATA")
    print("="*60)
    
    # Make a copy to avoid modifying original data
    df_processed = df.copy()
    
    # Handle missing values
    print("\n1. Handling missing values...")
    # For numerical columns: fill with median
    numerical_cols = df_processed.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if df_processed[col].isnull().sum() > 0:
            df_processed[col].fillna(df_processed[col].median(), inplace=True)
    
    # For categorical columns: fill with mode
    categorical_cols = df_processed.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df_processed[col].isnull().sum() > 0:
            df_processed[col].fillna(df_processed[col].mode()[0], inplace=True)
    
    # Encode categorical variables
    print("2. Encoding categorical variables...")
    label_encoders = {}
    for col in categorical_cols:
        if col != target_column:
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col])
            label_encoders[col] = le
    
    # Separate features and target
    if target_column in df_processed.columns:
        X = df_processed.drop(target_column, axis=1)
        y = df_processed[target_column]
    else:
        print(f"Warning: Target column '{target_column}' not found!")
        print("Available columns:", df_processed.columns.tolist())
        return None, None, None, None
    
    # Split data into training and testing sets
    print("3. Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    print("4. Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\nTraining set size: {X_train_scaled.shape[0]}")
    print(f"Testing set size: {X_test_scaled.shape[0]}")
    print(f"Number of features: {X_train_scaled.shape[1]}")
    print(f"Class distribution in training set:")
    print(pd.Series(y_train).value_counts())
    
    return X_train_scaled, X_test_scaled, y_train, y_test

# ============================================================================
# STEP 3: TRAIN MULTIPLE MODELS
# ============================================================================

def train_models(X_train, y_train):
    """
    Train multiple classification models
    """
    print("\n" + "="*60)
    print("TRAINING MODELS")
    print("="*60)
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    
    trained_models = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        
        # Cross-validation score
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)
        print(f"  Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        trained_models[name] = model
    
    return trained_models

# ============================================================================
# STEP 4: EVALUATE MODELS
# ============================================================================

def evaluate_models(models, X_test, y_test):
    """
    Evaluate all trained models
    """
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    results = {}
    
    for name, model in models.items():
        print(f"\n{'='*60}")
        print(f"{name}")
        print('='*60)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\nAccuracy: {accuracy:.4f}")
        
        if y_pred_proba is not None:
            auc = roc_auc_score(y_test, y_pred_proba)
            print(f"ROC AUC Score: {auc:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        # Store results
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
    
    return results

# ============================================================================
# STEP 5: VISUALIZE RESULTS
# ============================================================================

def visualize_results(results, y_test):
    """
    Create visualizations for model performance
    """
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    n_models = len(results)
    fig, axes = plt.subplots(2, n_models, figsize=(6*n_models, 10))
    
    if n_models == 1:
        axes = axes.reshape(-1, 1)
    
    for idx, (name, result) in enumerate(results.items()):
        # Confusion Matrix
        cm = confusion_matrix(y_test, result['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, idx])
        axes[0, idx].set_title(f'{name}\nConfusion Matrix')
        axes[0, idx].set_ylabel('True Label')
        axes[0, idx].set_xlabel('Predicted Label')
        
        # ROC Curve
        if result['y_pred_proba'] is not None:
            fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
            auc = roc_auc_score(y_test, result['y_pred_proba'])
            axes[1, idx].plot(fpr, tpr, label=f'AUC = {auc:.3f}')
            axes[1, idx].plot([0, 1], [0, 1], 'k--', label='Random')
            axes[1, idx].set_xlabel('False Positive Rate')
            axes[1, idx].set_ylabel('True Positive Rate')
            axes[1, idx].set_title(f'{name}\nROC Curve')
            axes[1, idx].legend()
            axes[1, idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Model comparison
    accuracies = [result['accuracy'] for result in results.values()]
    model_names = list(results.keys())
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(model_names, accuracies, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    plt.ylabel('Accuracy')
    plt.title('Model Comparison - Accuracy Scores')
    plt.ylim([0, 1])
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()

# ============================================================================
# STEP 6: MAKE PREDICTIONS ON NEW DATA
# ============================================================================

def predict_outbreak(model, scaler, new_data):
    """
    Predict outbreak probability for new data
    
    Parameters:
    - model: trained model
    - scaler: fitted StandardScaler
    - new_data: DataFrame or array with same features as training data
    """
    new_data_scaled = scaler.transform(new_data)
    prediction = model.predict(new_data_scaled)
    probability = model.predict_proba(new_data_scaled)[:, 1] if hasattr(model, 'predict_proba') else None
    
    return prediction, probability

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("="*60)
    print("DISEASE OUTBREAK PREDICTION SYSTEM")
    print("="*60)
    
    # STEP 1: Load data
    # IMPORTANT: Replace with your actual dataset path
    data_file = 'your_health_dataset.csv'  # <-- CHANGE THIS
    df = load_data(data_file)
    
    # STEP 2: Preprocess data
    # IMPORTANT: Replace 'outbreak' with your actual target column name
    target_col = 'outbreak'  # <-- CHANGE THIS if needed
    X_train, X_test, y_train, y_test = preprocess_data(df, target_column=target_col)
    
    if X_train is not None:
        # STEP 3: Train models
        trained_models = train_models(X_train, y_train)
        
        # STEP 4: Evaluate models
        results = evaluate_models(trained_models, X_test, y_test)
        
        # STEP 5: Visualize results
        visualize_results(results, y_test)
        
        # STEP 6: Select best model
        best_model_name = max(results, key=lambda x: results[x]['accuracy'])
        best_model = results[best_model_name]['model']
        print(f"\n{'='*60}")
        print(f"BEST MODEL: {best_model_name}")
        print(f"Accuracy: {results[best_model_name]['accuracy']:.4f}")
        print('='*60)
        
        # Example: Make prediction on new data
        # Uncomment and modify when you have new data to predict
        # new_patient = [[45, 38.5, 5, 5000, 20, 75, 0, 1]]  # Example features
        # prediction, probability = predict_outbreak(best_model, scaler, new_patient)
        # print(f"\nPrediction for new case: {'Outbreak' if prediction[0] == 1 else 'No Outbreak'}")
        # print(f"Probability: {probability[0]:.2%}")
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)