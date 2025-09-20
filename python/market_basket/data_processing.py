"""
Data preprocessing module for Market Basket Analysis.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load and preprocess the transaction data from CSV file.
    
    Args:
        filepath: Path to the CSV file containing transaction data
        
    Returns:
        DataFrame with processed transaction data
    """
    df = pd.read_csv(filepath)
    return df

def prepare_transactions(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Convert transaction data into one-hot encoded format for market basket analysis.
    
    Args:
        df: DataFrame containing transaction data with Member_number, Date, and itemDescription
        
    Returns:
        Tuple containing:
        - One-hot encoded transaction matrix
        - List of unique items
    """
    # Group transactions by Member_number and Date
    transactions = df.groupby(['Member_number', 'Date'])['itemDescription'].agg(lambda x: list(set(x))).reset_index()
    
    # Get unique items
    unique_items = sorted(df['itemDescription'].unique().tolist())
    
    # Create one-hot encoded matrix
    transaction_matrix = pd.DataFrame(False, 
                                    index=range(len(transactions)), 
                                    columns=unique_items,
                                    dtype=bool)
    
    # Fill the matrix
    for idx, row in transactions.iterrows():
        for item in row['itemDescription']:
            transaction_matrix.iloc[idx, unique_items.index(item)] = True
    
    return transaction_matrix, unique_items

def get_transaction_stats(df: pd.DataFrame) -> dict:
    """
    Calculate basic transaction statistics.
    
    Args:
        df: Original transaction DataFrame
        
    Returns:
        Dictionary containing transaction statistics
    """
    stats = {
        'total_transactions': len(df['Member_number'].unique()),
        'total_items': len(df['itemDescription'].unique()),
        'avg_items_per_transaction': df.groupby(['Member_number', 'Date']).size().mean(),
        'time_period': {
            'start': df['Date'].min(),
            'end': df['Date'].max()
        }
    }
    
    return stats