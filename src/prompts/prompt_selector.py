
from src.prompts.templates import (
    ACADEMIC_RESEARCHER_PROMPT, 
    HEALTHCARE_PROFESSIONAL_PROMPT,
    GENERAL_USER_PROMPT
)

def get_prompt_for_profile(profile_type: str) -> str:
    """
    Return the appropriate prompt template for a given user profile type.
    
    This function selects a specialized prompt template based on the user's profile,
    optimizing the LLM response for different information needs and preferences.
    Each template is tailored to match the vocabulary, information depth, and 
    presentation style appropriate for different user types.
    
    Args:
        profile_type: String identifier for the user profile. Valid values are:
            - "academic_researcher": For users needing in-depth scientific analysis
            - "health_professional": For healthcare practitioners needing clinical guidance
            - "general_user": For patients and general public seeking health information
    
    Returns:
        str: The appropriate prompt template as a string with placeholders for
             {query} and {context} that need to be filled before sending to the LLM.
             If the profile_type is not recognized, defaults to the general_user template.
    
    Example:
        >>> template = get_prompt_for_profile("health_professional")
        >>> formatted_prompt = template.format(query="Diabetes treatment", context="...")
        >>> llm_response = llm.invoke(formatted_prompt)
    """
    prompts = {
        "academic_researcher": ACADEMIC_RESEARCHER_PROMPT,
        "health_professional": HEALTHCARE_PROFESSIONAL_PROMPT,
        "general_user": GENERAL_USER_PROMPT,
    }
    
    return prompts.get(profile_type, GENERAL_USER_PROMPT)