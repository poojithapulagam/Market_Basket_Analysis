"""
Market basket analysis module using Apriori algorithm.
"""

from mlxtend.frequent_patterns import apriori
from mlxtend.frequent_patterns import association_rules
import pandas as pd
from typing import Tuple, Dict

class MarketBasketAnalyzer:
    """Class for performing market basket analysis."""
    
    def __init__(self, min_support: float = 0.003, min_confidence: float = 0.1, min_lift: float = 0.5):
        """
        Initialize the analyzer with threshold parameters.
        
        Args:
            min_support: Minimum support threshold (default: 0.003)
            min_confidence: Minimum confidence threshold (default: 0.1)
            min_lift: Minimum lift threshold (default: 0.5)
        """
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.min_lift = min_lift
        self.frequent_itemsets = None
        self.rules = None
    
    def generate_frequent_itemsets(self, transaction_matrix: pd.DataFrame) -> pd.DataFrame:
        """
        Generate frequent itemsets using Apriori algorithm.
        
        Args:
            transaction_matrix: One-hot encoded transaction matrix
            
        Returns:
            DataFrame containing frequent itemsets
        """
        self.frequent_itemsets = apriori(
            transaction_matrix,
            min_support=self.min_support,
            use_colnames=True
        )
        return self.frequent_itemsets
    
    def generate_association_rules(self) -> pd.DataFrame:
        """
        Generate association rules from frequent itemsets.
        
        Returns:
            DataFrame containing association rules
        """
        if self.frequent_itemsets is None:
            raise ValueError("Generate frequent itemsets first using generate_frequent_itemsets()")
            
        self.rules = association_rules(
            self.frequent_itemsets,
            metric="confidence",
            min_threshold=self.min_confidence
        )
        
        # Filter by lift
        self.rules = self.rules[self.rules['lift'] >= self.min_lift]
        return self.rules
    
    def get_top_rules(self, n: int = 10, metric: str = 'lift') -> pd.DataFrame:
        """
        Get top N rules sorted by specified metric.
        
        Args:
            n: Number of rules to return
            metric: Metric to sort by ('lift', 'confidence', or 'support')
            
        Returns:
            DataFrame containing top N rules
        """
        if self.rules is None:
            raise ValueError("Generate rules first using generate_association_rules()")
            
        return self.rules.nlargest(n, metric)
    
    def get_rules_for_item(self, item: str, as_antecedent: bool = True) -> pd.DataFrame:
        """
        Get all rules involving a specific item.
        
        Args:
            item: Item to search for
            as_antecedent: If True, search in antecedents, else in consequents
            
        Returns:
            DataFrame containing filtered rules
        """
        if self.rules is None:
            raise ValueError("Generate rules first using generate_association_rules()")
            
        if as_antecedent:
            mask = self.rules['antecedents'].apply(lambda x: item in x)
        else:
            mask = self.rules['consequents'].apply(lambda x: item in x)
            
        return self.rules[mask]
    
    def get_rule_statistics(self) -> Dict:
        """
        Get summary statistics of generated rules.
        
        Returns:
            Dictionary containing rule statistics
        """
        if self.rules is None:
            raise ValueError("Generate rules first using generate_association_rules()")
            
        stats = {
            'total_rules': len(self.rules),
            'avg_support': self.rules['support'].mean(),
            'avg_confidence': self.rules['confidence'].mean(),
            'avg_lift': self.rules['lift'].mean(),
            'max_lift': self.rules['lift'].max(),
            'min_lift': self.rules['lift'].min()
        }
        
        return stats