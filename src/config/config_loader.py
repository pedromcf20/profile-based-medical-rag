"""
Configuration Loader for Medical RAG System

Centralizes configuration management for scoring weights, profile settings,
and system parameters.
"""

import os
import yaml
import logging
from typing import Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

class ConfigLoader:
    """Loads and manages system configuration from YAML file"""
    
    _instance = None
    _config = None
    
    def __new__(cls):
        """Singleton pattern to ensure single configuration instance"""
        if cls._instance is None:
            cls._instance = super(ConfigLoader, cls).__new__(cls)
        return cls._instance
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration loader.
        
        Args:
            config_path: Path to configuration file. If None, uses default location.
        """
        if self._config is None:  # Only load once
            self.config_path = config_path or self._get_default_config_path()
            self._config = self._load_config()
            logger.info(f"Configuration loaded from: {self.config_path}")
    
    def _get_default_config_path(self) -> str:
        """Get default configuration file path"""
        # Try multiple potential locations
        current_dir = Path(__file__).parent
        possible_paths = [
            current_dir / "rag_config.yaml",
            current_dir.parent / "config" / "rag_config.yaml",
            Path.cwd() / "config" / "rag_config.yaml",
            Path.cwd() / "rag_config.yaml"
        ]
        
        for path in possible_paths:
            if path.exists():
                return str(path)
        
        # Default to expected location
        return str(current_dir / "rag_config.yaml")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
                logger.info("Configuration loaded successfully")
                return config
        except FileNotFoundError:
            logger.warning(f"Configuration file not found at {self.config_path}, using defaults")
            return self._get_default_config()
        except yaml.YAMLError as e:
            logger.error(f"Error parsing configuration file: {e}, using defaults")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Return default configuration if file not found"""
        return {
            "reranking": {
                "weights": {
                    "relevance": 0.70,
                    "source": 0.30
                },
                "relevance_composition": {
                    "keyword_weight": 0.4,
                    "semantic_weight": 0.6
                },
                "length_penalty": {
                    "threshold": 2000,
                    "max_penalty": 0.3
                },
                "diversity_multipliers": [1.0, 0.8, 0.6, 0.4]
            },
            "profiles": {
                "academic_researcher": {
                    "profile_type": "academic_researcher",
                    "source_weights": {
                        "pubmed": 1.5,
                        "arxiv": 1.5,
                        "clinicaltrials.gov": 1.3,
                        "medlineplus": 0.8,
                        "wikipedia": 0.8
                    }
                },
                "health_professional": {
                    "profile_type": "health_professional",
                    "source_weights": {
                        "pubmed": 1.5,
                        "clinicaltrials.gov": 1.3,
                        "medlineplus": 1.2,
                        "arxiv": 1.0,
                        "wikipedia": 0.9
                    }
                },
                "general_user": {
                    "profile_type": "general_user",
                    "source_weights": {
                        "medlineplus": 1.7,
                        "wikipedia": 1.5,
                        "pubmed": 0.8,
                        "arxiv": 0.5,
                        "clinicaltrials.gov": 0.6
                    },
                    "apply_length_penalty": True
                }
            },
            "social_media": {
                "whisper_model": "base",
                "enable_timestamps": True,
                "default_profile": "academic_researcher"
            },
            "defaults": {
                "max_documents": 5,
                "default_profile": "general_user",
                "enable_social_media": True
            }
        }
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key_path: Dot-separated path to configuration value (e.g., "reranking.weights.relevance")
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        keys = key_path.split('.')
        value = self._config
        
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        
        return value
    
    def get_profile(self, profile_name: str) -> Dict[str, Any]:
        """
        Get profile configuration.
        
        Args:
            profile_name: Name of the profile
            
        Returns:
            Profile configuration dictionary
        """
        return self.get(f"profiles.{profile_name}", {})
    
    def get_reranking_weights(self) -> Dict[str, float]:
        """Get reranking weight configuration"""
        return self.get("reranking.weights", {})
    
    def reload(self):
        """Reload configuration from file"""
        self._config = self._load_config()
        logger.info("Configuration reloaded")

# Global configuration instance
config = ConfigLoader()