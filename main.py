import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from argparse import ArgumentParser

def load_data():
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['target'] = iris.target
    return df

def split_data(df):
    X = df.drop('target', axis=1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test

def plot_histogram(X_train, X_test, y_train, y_test):
    plt.figure(figsize=(10, 6))
    plt.subplot(2, 2, 1)
    plt.hist(X_train.iloc[:, 0], bins=10, alpha=0.5, label='Train')
    plt.hist(X_test.iloc[:, 0], bins=10, alpha=0.5, label='Test')
    plt.legend()
    plt.title('Sepal Length')

    plt.subplot(2, 2, 2)
    plt.hist(X_train.iloc[:, 1], bins=10, alpha=0.5, label='Train')
    plt.hist(X_test.iloc[:, 1], bins=10, alpha=0.5, label='Test')
    plt.legend()
    plt.title('Sepal Width')

    plt.subplot(2, 2, 3)
    plt.hist(X_train.iloc[:, 2], bins=10, alpha=0.5, label='Train')
    plt.hist(X_test.iloc[:, 2], bins=10, alpha=0.5, label='Test')
    plt.legend()
    plt.title('Petal Length')

    plt.subplot(2, 2, 4)
    plt.hist(X_train.iloc[:, 3], bins=10, alpha=0.5, label='Train')
    plt.hist(X_test.iloc[:, 3], bins=10, alpha=0.5, label='Test')
    plt.legend()
    plt.title('Petal Width')

    plt.tight_layout()
    plt.show()

def plot_scatter(X_train, X_test, y_train, y_test):
    plt.figure(figsize=(10, 6))
    plt.subplot(2, 2, 1)
    plt.scatter(X_train.iloc[:, 0], X_train.iloc[:, 1], c=y_train)
    plt.title('Sepal Length vs Sepal Width')

    plt.subplot(2, 2, 2)
    plt.scatter(X_train.iloc[:, 2], X_train.iloc[:, 3], c=y_train)
    plt.title('Petal Length vs Petal Width')

    plt.subplot(2, 2, 3)
    plt.scatter(X_test.iloc[:, 0], X_test.iloc[:, 1], c=y_test)
    plt.title('Sepal Length vs Sepal Width')

    plt.subplot(2, 2, 4)
    plt.scatter(X_test.iloc[:, 2], X_test.iloc[:, 3], c=y_test)
    plt.title('Petal Length vs Petal Width')

    plt.tight_layout()
    plt.show()

def main():
    parser = ArgumentParser()
    parser.add_argument('--mode', type=str, default='histogram')
    args = parser.parse_args()

    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    if args.mode == 'histogram':
        plot_histogram(X_train, X_test, y_train, y_test)
    elif args.mode == 'scatter':
        plot_scatter(X_train, X_test, y_train, y_test)

if __name__ == '__main__':
    main()