"""
Visualization module for market basket analysis results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from typing import Optional

def plot_rule_metrics(rules: pd.DataFrame, figsize: tuple = (12, 6)) -> None:
    """
    Create scatter plot of lift vs support for rules.
    
    Args:
        rules: DataFrame containing association rules
        figsize: Figure size tuple (width, height)
    """
    plt.figure(figsize=figsize)
    sns.scatterplot(data=rules, x='support', y='lift', size='confidence', 
                    sizes=(50, 400), alpha=0.6)
    plt.title('Association Rules: Lift vs Support')
    plt.xlabel('Support (frequency of occurrence)')
    plt.ylabel('Lift (strength of association)')
    plt.tight_layout()
    plt.show()

def plot_top_items(transaction_matrix: pd.DataFrame, top_n: int = 10, figsize: tuple = (10, 6)) -> None:
    """
    Plot bar chart of most frequent items.
    
    Args:
        transaction_matrix: One-hot encoded transaction matrix
        top_n: Number of items to display
        figsize: Figure size tuple (width, height)
    """
    item_freq = transaction_matrix.sum().sort_values(ascending=False)
    plt.figure(figsize=figsize)
    sns.barplot(x=item_freq.head(top_n).values, y=item_freq.head(top_n).index)
    plt.title(f'Top {top_n} Most Frequent Items')
    plt.xlabel('Frequency')
    plt.tight_layout()
    plt.show()

def plot_rule_distribution(rules: pd.DataFrame, metric: str = 'lift', bins: int = 30, 
                         figsize: tuple = (10, 6)) -> None:
    """
    Plot distribution of rule metrics.
    
    Args:
        rules: DataFrame containing association rules
        metric: Metric to plot ('lift', 'confidence', or 'support')
        bins: Number of bins for histogram
        figsize: Figure size tuple (width, height)
    """
    plt.figure(figsize=figsize)
    sns.histplot(data=rules, x=metric, bins=bins)
    plt.title(f'Distribution of {metric.capitalize()} Values')
    plt.xlabel(metric.capitalize())
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()

def plot_item_associations(rules: pd.DataFrame, min_lift: float = 1.0, 
                         figsize: tuple = (12, 8)) -> None:
    """
    Create a heatmap of item associations.
    
    Args:
        rules: DataFrame containing association rules
        min_lift: Minimum lift value to include
        figsize: Figure size tuple (width, height)
    """
    # Filter rules by lift
    strong_rules = rules[rules['lift'] >= min_lift]
    
    # Get unique items
    items = set()
    for idx, row in strong_rules.iterrows():
        items.update(row['antecedents'])
        items.update(row['consequents'])
    items = list(items)
    
    # Create association matrix
    matrix = pd.DataFrame(0.0, index=items, columns=items, dtype=float)
    
    # Fill matrix with lift values
    for idx, row in strong_rules.iterrows():
        for ant in row['antecedents']:
            for cons in row['consequents']:
                matrix.loc[ant, cons] = float(row['lift'])
    
    # Plot heatmap
    plt.figure(figsize=figsize)
    sns.heatmap(matrix, annot=True, cmap='YlOrRd', fmt='.2f')
    plt.title('Item Association Strength (Lift)')
    plt.tight_layout()
    plt.show()