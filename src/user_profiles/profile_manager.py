# src/user_profiles/profile_manager.py
import sys
import os
# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompts.templates import (
    ACADEMIC_RESEARCHER_PROMPT,
    HEALTHCARE_PROFESSIONAL_PROMPT,
    GENERAL_USER_PROMPT
)
from config.config_loader import config
import logging

logger = logging.getLogger(__name__)

class UserProfileManager:
    def __init__(self):
        # Load profiles from configuration
        self._load_profiles_from_config()
        self.user_profiles = {}
        logger.info(f"Loaded {len(self.profiles)} profiles from configuration")
    
    def _load_profiles_from_config(self):
        """Load profile configurations from config file"""
        # Map prompt templates
        prompt_mapping = {
            "academic_researcher": ACADEMIC_RESEARCHER_PROMPT,
            "health_professional": HEALTHCARE_PROFESSIONAL_PROMPT,
            "general_user": GENERAL_USER_PROMPT
        }
        
        # Load profiles from configuration
        config_profiles = config.get("profiles", {})
        
        # Build profiles dictionary
        self.profiles = {}
        for profile_name, profile_config in config_profiles.items():
            # Create profile with config values
            self.profiles[profile_name] = {
                **profile_config,  # Include all config values
                "prompt_template": prompt_mapping.get(profile_name, GENERAL_USER_PROMPT)
            }
        
        # Fallback to defaults if config loading failed
        if not self.profiles:
            logger.warning("No profiles loaded from config, using defaults")
            self.profiles = {
                "academic_researcher": {
                    "profile_type": "academic_researcher",
                    "source_weights": {
                        "pubmed": 1.5,              
                        "arxiv": 1.5,               
                        "clinicaltrials.gov": 1.3,
                        "wikipedia": 0.8
                    },
                    "content_preferences": ["research_papers", "clinical_studies", "meta_analyses", "systematic_reviews", "clinical_trial"],
                    "prompt_template": ACADEMIC_RESEARCHER_PROMPT
                },
                "health_professional": {
                    "profile_type": "health_professional",
                    "source_weights": {
                        "pubmed": 1.5,              
                        "clinicaltrials.gov": 1.3,
                        "medlineplus": 1.2,
                        "wikipedia": 0.9
                    },
                    "content_preferences": ["clinical_guidelines", "treatment_protocols", "health_bulletins", "clinical_reference", "systematic_review"],
                    "prompt_template": HEALTHCARE_PROFESSIONAL_PROMPT
                },
                "general_user": {
                    "profile_type": "general_user",
                    "source_weights": {
                        "medlineplus": 1.7,         
                        "wikipedia": 1.5,
                        "pubmed": 0.8,
                        "arxiv": 0.5
                    },
                    "content_preferences": ["explanations", "summaries", "guidelines", "patient_education"],
                    "prompt_template": GENERAL_USER_PROMPT
                }
            }
    
    
    def get_profile(self, user_id, default_profile="general_user"):
        # Retrieve user's profile or use default
        return self.user_profiles.get(user_id, self.profiles[default_profile])
    
    def update_profile(self, user_id, profile_type=None, custom_settings=None):
        # Update user profile with either a template or custom settings
        if profile_type and profile_type in self.profiles:
            self.user_profiles[user_id] = self.profiles[profile_type].copy()
        
        if custom_settings:
            if user_id not in self.user_profiles:
                self.user_profiles[user_id] = self.profiles["general_user"].copy()
            
            # Update with custom settings
            for category, settings in custom_settings.items():
                if category in self.user_profiles[user_id]:
                    if isinstance(settings, dict):
                        self.user_profiles[user_id][category].update(settings)
                    else:
                        self.user_profiles[user_id][category] = settings