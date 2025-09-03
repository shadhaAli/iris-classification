# iris_classification.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# Load the dataset
def load_iris_data():
    print("Loading Iris dataset...")
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name='species')
    target_names = iris.target_names
    
    print(f"Dataset shape: {X.shape}")
    print(f"Target classes: {target_names}")
    
    return X, y, target_names

# Exploratory Data Analysis
def perform_eda(X, y, target_names):
    print("\nPerforming Exploratory Data Analysis...")
    
    # Create a complete dataframe for visualization
    df = X.copy()
    df['species'] = y.map({0: target_names[0], 1: target_names[1], 2: target_names[2]})
    
    # 1. Pairplot to visualize relationships between features
    plt.figure(figsize=(12, 8))
    sns.pairplot(df, hue='species', palette='viridis')
    plt.suptitle('Pairplot of Iris Features by Species', y=1.02)
    plt.savefig('iris_pairplot.png', bbox_inches='tight')
    plt.show()
    
    # 2. Boxplots for each feature by species
    plt.figure(figsize=(15, 10))
    for i, feature in enumerate(X.columns):
        plt.subplot(2, 2, i+1)
        sns.boxplot(x='species', y=feature, data=df, palette='viridis')
        plt.title(f'{feature} by Species')
    plt.tight_layout()
    plt.savefig('iris_boxplots.png', bbox_inches='tight')
    plt.show()
    
    # 3. Correlation heatmap
    plt.figure(figsize=(10, 8))
    correlation = X.corr()
    sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, square=True)
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('iris_correlation.png', bbox_inches='tight')
    plt.show()
    
    return df

# Preprocess data and train model
def train_and_evaluate_model(X, y):
    print("\nPreprocessing data and training model...")
    
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Standardize the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Initialize and train the Random Forest classifier
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    
    return model, scaler, X_test, y_test, y_pred

# Evaluate model performance
def evaluate_model(y_test, y_pred, target_names):
    print("\nEvaluating model performance...")
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, 
                yticklabels=target_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('iris_confusion_matrix.png', bbox_inches='tight')
    plt.show()
    
    return accuracy

# Feature importance analysis
def analyze_feature_importance(model, feature_names):
    print("\nAnalyzing feature importance...")
    
    # Get feature importances
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Print feature ranking
    print("Feature ranking:")
    for f in range(len(feature_names)):
        print(f"{f+1}. {feature_names[indices[f]]} ({importances[indices[f]]:.4f})")
    
    # Plot feature importances
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(feature_names)), importances[indices], align='center')
    plt.xticks(range(len(feature_names)), [feature_names[i] for i in indices], rotation=45)
    plt.title('Feature Importances')
    plt.tight_layout()
    plt.savefig('iris_feature_importance.png', bbox_inches='tight')
    plt.show()

# Make predictions on new data
def predict_new_samples(model, scaler, target_names):
    print("\nMaking predictions on new samples...")
    
    # Sample new data (you can replace these with actual measurements)
    new_samples = np.array([
        [5.1, 3.5, 1.4, 0.2],  # Likely setosa
        [6.7, 3.0, 5.2, 2.3],  # Likely virginica
        [5.9, 2.8, 4.3, 1.3]   # Likely versicolor
    ])
    
    # Scale the new samples
    new_samples_scaled = scaler.transform(new_samples)
    
    # Make predictions
    predictions = model.predict(new_samples_scaled)
    prediction_probas = model.predict_proba(new_samples_scaled)
    
    # Display results
    for i, (sample, pred, proba) in enumerate(zip(new_samples, predictions, prediction_probas)):
        print(f"\nSample {i+1}: {sample}")
        print(f"Predicted species: {target_names[pred]}")
        print("Prediction probabilities:")
        for j, species in enumerate(target_names):
            print(f"  {species}: {proba[j]:.4f}")
    
    return predictions

# Main function
def main():
    print("Iris Flower Classification Project")
    print("=" * 50)
    
    # Load data
    X, y, target_names = load_iris_data()
    
    # Perform EDA
    df = perform_eda(X, y, target_names)
    
    # Train and evaluate model
    model, scaler, X_test, y_test, y_pred = train_and_evaluate_model(X, y)
    
    # Evaluate model performance
    accuracy = evaluate_model(y_test, y_pred, target_names)
    
    # Analyze feature importance
    analyze_feature_importance(model, X.columns.tolist())
    
    # Make predictions on new samples
    predictions = predict_new_samples(model, scaler, target_names)
    
    print("\n" + "=" * 50)
    print("Project completed successfully!")
    print(f"Final model accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

if __name__ == "__main__":
    main()